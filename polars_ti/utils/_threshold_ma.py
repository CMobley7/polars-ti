"""Private integer moving averages that also certify strict price thresholds."""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import ceil, floor, isfinite, isnan, nan
from typing import NamedTuple

import numpy as np
import polars as pl

from polars_ti.ma import _PL_MA_FUNCS, ma
from polars_ti.maps import Imports
from polars_ti.utils._derived_ma import (
    _EMA_GRID,
    _EMA_GRID_BITS,
    Terms,
    _first_observed,
    _integer_ema_seed,
    _integer_weighted_totals,
    _nearest_even,
)
from polars_ti.utils._price import c_block_extrema, c_period
from polars_ti.utils._validate import v_talib
from polars_ti.utils._volume import integer_magnitude, integral_dtype

_EXACT_MODES = {"ema", "sma", "midpoint", "wma", "swma", "trima"}
_WIDE_PRICES = {pl.Int64, pl.UInt64}
Factor = tuple[int, int]
Multiplier = float | Decimal | np.bool_
Flags = list[int | None]


def price_limits(dtype: pl.DataType) -> tuple[int, int]:
    """Return the endpoints of a supported original price domain."""
    magnitude = integer_magnitude(dtype)
    return (0, magnitude) if dtype.is_unsigned_integer() else (-magnitude, magnitude - 1)


def threshold_mode(mode: str) -> str:
    """Use the same default and fallback as the public MA dispatcher."""
    resolved = mode.lower() if isinstance(mode, str) else "ema"
    return resolved if resolved in _PL_MA_FUNCS else "ema"


def exact_threshold_mode(mode: str) -> bool:
    """Whether the selected average has a retained threshold reducer."""
    return mode in _EXACT_MODES


def retained_average(high: pl.DataType, low: pl.DataType, bound: int, mode: str, length: int) -> bool:
    """Check whether the declared observation domain can lose a strict comparison."""
    if not exact_threshold_mode(mode) or length is None or not all(map(integral_dtype, (high, low))):
        return False
    if high in _WIDE_PRICES or low in _WIDE_PRICES:
        return True
    if mode == "ema":
        return False

    # A NumPy count must not impose a fixed-width range on the work bound.
    if isinstance(length, np.integer):
        length = int(length)
    if mode == "midpoint":
        weights = 2
    elif mode == "wma":
        weights = length * (length + 1) // 2
    elif mode in {"swma", "trima"}:
        weights = ceil(length / 2) * (floor(length / 2) + 1)
    else:
        weights = length
    return bound * weights > 2**53


def _sign(value: int) -> int:
    return int(value > 0) - int(value < 0)


def _factor(value: Multiplier) -> Factor | None:
    if isinstance(value, (int, np.integer, np.bool_)) and not isinstance(value, np.timedelta64):
        return int(value), 1
    if isinstance(value, Decimal):
        return value.as_integer_ratio() if value.is_finite() else None
    if isinstance(value, (float, np.floating)) and isfinite(value):
        return value.as_integer_ratio()
    return None


class _EmaPoint(NamedTuple):
    rounded: int
    error: int
    observation: int
    local_sign: int


@dataclass
class _ThresholdEMA:
    length: int
    seed_total: int
    seed_count: int
    history: list[_EmaPoint]

    def compare(self, numerator: int, denominator: int) -> int:
        """Compare the actual retained state to a rational threshold."""
        for point in reversed(self.history):
            delta = point.rounded * denominator - numerator * _EMA_GRID
            error = point.error * denominator
            if abs(2 * delta) > error or not error:
                return _sign(delta)
            if point.observation * denominator == numerator:
                return point.local_sign
            if point is self.history[0]:
                return _sign(self.seed_total * denominator - self.seed_count * numerator)

            # Positive affine slope preserves order when we move the
            # comparison to the preceding update. Only ambiguous rows replay.
            boundary = Fraction(
                (self.length + 1) * numerator - 2 * point.observation * denominator,
                (self.length - 1) * denominator,
            )
            numerator, denominator = boundary.numerator, boundary.denominator
        raise AssertionError("EMA comparison requires a seed")

    def update(self, value: int) -> None:
        prior = self.history[-1]
        if self.length == 1:
            self.history.append(_EmaPoint(value << _EMA_GRID_BITS, 0, value, 0))
            return
        numerator = (self.length - 1) * prior.rounded + (value << (_EMA_GRID_BITS + 1))
        denominator = self.length + 1
        rounded = _nearest_even(numerator, denominator)
        # The contraction cannot enlarge preceding error. Quantizing the
        # current update adds at most half a grid unit when it rounds.
        error = prior.error + int(rounded * denominator != numerator)
        local_sign = prior.local_sign if value == prior.observation else self.compare(value, 1)
        self.history.append(_EmaPoint(rounded, error, value, local_sign))

    def threshold_sign(self, value: int, factor: Factor) -> int:
        numerator, denominator = factor
        if numerator > 0:
            return -self.compare(value * denominator, numerator)
        if numerator < 0:
            return self.compare(-value * denominator, -numerator)
        return _sign(value)


def _ema_thresholds(
    values: Terms, length: int, accelerated: bool, scale: int, factors: tuple[Factor | None, ...]
) -> tuple[list[float | None], list[Flags]]:
    unstable, first_price = 0, False
    if accelerated:
        import talib

        length = c_period(length, talib.EMA, 1)
        unstable = talib.get_unstable_period("EMA")
        first_price = bool(talib.get_compatibility())

    means: list[float | None] = [nan] * len(values)
    signs: list[Flags] = [[None] * len(values) for _ in factors]
    seed = _integer_ema_seed(values, length, accelerated, unstable, first_price)
    if seed is None:
        return means, signs
    observation = values[seed.row]
    assert observation is not None
    numerator = seed.total << _EMA_GRID_BITS
    rounded = _nearest_even(numerator, seed.count)
    initial = _EmaPoint(
        rounded, int(numerator != rounded * seed.count), observation, _sign(seed.total - seed.count * observation)
    )
    state = _ThresholdEMA(length, seed.total, seed.count, [initial])
    published = seed.total / (seed.count * scale)
    grid = _EMA_GRID * scale
    for row in range(seed.row, len(values)):
        value = values[row]
        if row != seed.row:
            if value is not None:
                state.update(value)
                published = state.history[-1].rounded / grid
            elif accelerated:
                break
        if row >= seed.publish:
            means[row] = published
            if value is not None:
                for factor, column in zip(factors, signs, strict=True):
                    if factor is not None:
                        column[row] = state.threshold_sign(value, factor)
    return means, signs


def _midpoint_totals(values: Terms, length: int, accelerated: bool) -> Terms:
    series = pl.Series("price", values, dtype=pl.Int128)
    if accelerated:
        start = _first_observed(values)
        frame = series.slice(start).to_frame().with_columns(pl.int_range(pl.len()).alias("row"))
        high, low = c_block_extrema(pl.col("price"), pl.col("price"), pl.col("row"), length)
        return [None] * start + frame.select(high + low).to_series().to_list()
    return (series.rolling_min(length, min_samples=length) + series.rolling_max(length, min_samples=length)).to_list()


def _window_thresholds(
    values: Terms,
    mode: str,
    length: int,
    accelerated: bool,
    scale: int,
    factors: tuple[Factor | None, ...],
    public_average: pl.Expr,
) -> tuple[list[float | None], list[Flags]]:
    # Use the actual selected MA's availability and period handling before
    # substituting the exact ready windows. Its mask depends only on presence.
    markers = pl.Series("price", [None if value is None else 0.0 for value in values], dtype=pl.Float64)
    means: list[float | None] = markers.to_frame().select(public_average).to_series().to_list()
    signs: list[Flags] = [[None] * len(values) for _ in factors]
    if not any(value is not None and not isnan(value) for value in means):
        return means, signs

    period = int(abs(length)) if mode == "swma" else int(length)
    if mode == "midpoint":
        totals, denominator = _midpoint_totals(values, period, accelerated), 2
    else:
        triangle = (ceil(length / 2), floor(length / 2) + 1) if mode == "trima" and not accelerated else None
        totals, denominator = _integer_weighted_totals(values, period, mode, triangle)
    for row, (value, total, published) in enumerate(zip(values, totals, means, strict=True)):
        if total is None or published is None or isnan(published):
            continue
        means[row] = total / (denominator * scale)
        if value is not None:
            for factor, column in zip(factors, signs, strict=True):
                if factor is not None:
                    numerator, divisor = factor
                    column[row] = _sign(value * denominator * divisor - total * numerator)
    return means, signs


def price_threshold_average(
    observation: pl.Expr,
    mode: str,
    length: int,
    talib: bool,
    factors: tuple[Multiplier, ...],
    *,
    scale: int = 1,
) -> pl.Expr:
    """Publish a scoped average and exact signs of observation minus threshold."""
    ratios = tuple(map(_factor, factors))
    # The public caller already constructed EMA with its ordinary option
    # validation. Normalize its accepted NumPy counts for Python arithmetic.
    period = int(length) if mode == "ema" else length
    accelerated = Imports["talib"] and v_talib(talib) and mode != "swma" and period is not None and period > 1
    average = None if mode == "ema" else ma(mode, "price", length, talib=talib)
    fields = {"mean": pl.Float64} | {f"sign_{index}": pl.Int8 for index in range(len(ratios))}

    def compute(series: pl.Series) -> pl.Series:
        values: Terms = series.to_list()
        if mode == "ema":
            means, signs = _ema_thresholds(values, period, accelerated, scale, ratios)
        else:
            assert average is not None
            means, signs = _window_thresholds(values, mode, period, accelerated, scale, ratios, average)
        columns = [pl.Series("mean", means, dtype=pl.Float64)]
        columns.extend(pl.Series(f"sign_{index}", values, dtype=pl.Int8) for index, values in enumerate(signs))
        return pl.DataFrame(columns).to_struct("thresholds")

    return observation.map_batches(compute, return_dtype=pl.Struct(fields), is_elementwise=False)


def publish_price_threshold(
    observations: pl.Expr, state: pl.Expr, projection: Callable[[pl.Expr, pl.Expr], pl.Expr]
) -> pl.Expr:
    """Read the complete retained state once before publishing its fields."""
    output = projection(pl.col("observation"), pl.col("state"))
    dtype = pl.dtype_of(projection(observations, state))

    def publish(bundle: pl.Series) -> pl.Series:
        return bundle.struct.unnest().select(output).to_series()

    # Without passing a single struct to a projection, Polars can execute the
    # same private window once per read of its mean and comparisons.
    return pl.struct(observations.alias("observation"), state.alias("state")).map_batches(
        publish, return_dtype=dtype, is_elementwise=False
    )
