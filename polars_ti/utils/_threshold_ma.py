"""Private integer moving averages that also certify strict price thresholds."""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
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
    _box_sums,
    _first_observed,
    _integer_ema_seed,
    _integer_weighted_totals,
    _nearest_even,
    _weight_sums,
)
from polars_ti.utils._price import c_block_extrema, c_period
from polars_ti.utils._talib_lookback import c_unstable_bars
from polars_ti.utils._validate import v_talib
from polars_ti.utils._volume import integer_magnitude, integral_dtype

_EXACT_MODES = {"ema", "sma", "midpoint", "wma", "swma", "trima"}
_WIDE_PRICES = {pl.Int64, pl.UInt64}
Factor = tuple[int, int]
Multiplier = float | Decimal | np.bool_
LinregMultiplier = Multiplier | np.longdouble | pl.Expr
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


def _factor(value: LinregMultiplier) -> Factor | None:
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
        unstable = c_unstable_bars("EMA", length)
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


_LINREG_NUMPY_INTS = (
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.longlong,
    np.ulonglong,
    np.int_,
    np.uint,
    np.intc,
    np.uintc,
    np.byte,
    np.ubyte,
    np.short,
    np.ushort,
    np.intp,
    np.uintp,
)
_LINREG_PERIOD_TYPES = (int, *_LINREG_NUMPY_INTS)
_LINREG_FACTOR_TYPES = (
    *_LINREG_PERIOD_TYPES,
    bool,
    float,
    Decimal,
    np.bool_,
    np.float16,
    np.float32,
    np.float64,
    np.longdouble,
)
_INT128_LIMIT = (1 << 127) - 1
_LINREG_GRID_BITS = 52
_LINREG_GRID = 1 << _LINREG_GRID_BITS


def linreg_literal_needs_original(factor: Multiplier) -> bool:
    """Whether a plain Decimal scale must be validated by the original graph."""
    if type(factor) is not Decimal:
        return False
    exponent = factor.as_tuple().exponent
    return isinstance(exponent, int) and exponent < -38


def linreg_options(factor: LinregMultiplier, *, polars_literal: bool = False) -> Factor | None:
    """Return the accepted literal's exact ratio without invoking caller methods."""
    if type(factor) is Decimal:
        _, digits, exponent = factor.as_tuple()
        if not isinstance(exponent, int) or exponent < -38 or len(digits) + max(exponent, 0) > 38:
            return None
    if type(factor) is np.longdouble:
        # SMC leaves the extended scalar's original NumPy dispatch in place.
        if not polars_literal and np.longdouble is not np.float64:
            return None
        value = float(factor)
        return value.as_integer_ratio() if isfinite(value) else None
    # Caller classes can customize class equality, so require identity.
    return _factor(factor) if any(type(factor) is allowed for allowed in _LINREG_FACTOR_TYPES) else None


def linreg_period(value: int) -> bool:
    """Whether a LINREG count is a concrete integer with a nondegenerate fit."""
    return any(type(value) is allowed for allowed in _LINREG_PERIOD_TYPES) and int(value) >= 2


def linreg_wide_pair(first: pl.DataType, second: pl.DataType) -> bool:
    """Whether both declared prices are supported and at least one is wide."""
    return integral_dtype(first) and integral_dtype(second) and (first in _WIDE_PRICES or second in _WIDE_PRICES)


def _int128(value: int) -> pl.Series:
    return pl.Series([value], dtype=pl.Int128)


def _maximum_absolute(values: pl.Series) -> int:
    minimum, maximum = values.min(), values.max()
    assert minimum is None or isinstance(minimum, int)
    assert maximum is None or isinstance(maximum, int)
    return max(abs(minimum or 0), abs(maximum or 0))


def _linear_endpoint(values: pl.Series, position: pl.Series, length: int) -> pl.Series:
    """Compute the endpoint numerator over length * (length + 1)."""
    total = values.cum_sum()
    indexed = (values * position).cum_sum()
    local = total - total.shift(length, fill_value=0)
    # Translate the one-based global weights to the window's local origin.
    weighted = indexed - indexed.shift(length, fill_value=0) - (position - _int128(length)) * local
    return _int128(6) * weighted - _int128(2 * (length + 1)) * local


@dataclass
class _LinregWindow:
    source: pl.Series
    position: pl.Series
    length: int
    denominator: int
    magnitude: int
    ready: pl.Series
    extra: pl.Series | None

    @cached_property
    def endpoint(self) -> pl.Series:
        """The fitted integer numerator without epsilon."""
        return _linear_endpoint(self.source, self.position, self.length)

    @cached_property
    def observed(self) -> pl.Series:
        """The last integer observation times the fit denominator."""
        return self.source * _int128(self.denominator)

    @cached_property
    def epsilon_endpoint(self) -> pl.Series:
        """The fitted numerator of the surviving epsilon indicators."""
        assert self.extra is not None
        return _linear_endpoint(self.extra, self.position, self.length)

    @property
    def grid(self) -> int:
        """Scale that represents the surviving epsilon as an integer."""
        return _LINREG_GRID if self.extra is not None else 1

    def observed_sign(self) -> pl.Series:
        """Return the observation's sign including its effective epsilon."""
        sign = self.source.sign().cast(pl.Int8)
        if self.extra is not None:
            sign = sign.zip_with(self.source != 0, self.extra.cast(pl.Int8))
        return sign

    def fitted_sign(self) -> pl.Series:
        """Return the fit's sign once its nonzero integer part dominates epsilon."""
        sign = self.endpoint.sign().cast(pl.Int8)
        if self.extra is not None:
            assert 5 * self.denominator < self.grid
            sign = sign.zip_with(self.endpoint != 0, self.epsilon_endpoint.sign().cast(pl.Int8))
        return sign


def _linreg_pivot_sign(window: _LinregWindow, p: int, q: int) -> pl.Series | None:
    # A nearby m/d gives a cheaper test when every nonzero integer pivot
    # dominates both the epsilon term and the residual (d*p - m*q) times the fit.
    if abs(p) > 8 * q:
        return None
    m, d = (4 * p + q) // (2 * q), 2
    if m % 2 == 0:
        m, d = m // 2, 1
    remainder = d * p - m * q
    bound = window.denominator * (d + 5 * abs(m))
    if not remainder or (abs(remainder) << 12) >= q or window.magnitude * bound > _INT128_LIMIT:
        return None

    extra, grid = window.extra, window.grid
    pivot = window.observed * _int128(d) - window.endpoint * _int128(m)
    epsilon_bound = bound if extra is not None else 0
    fit_bound = 5 * window.denominator * (window.magnitude * grid + int(extra is not None))
    cutoff = (epsilon_bound * q + fit_bound * abs(remainder)) // (grid * q)
    nonzero = pivot != 0
    ambiguous = nonzero & (pivot.abs() <= _int128(cutoff)) if cutoff <= _INT128_LIMIT else nonzero
    if (ambiguous & window.ready).any():
        return None

    fitted = window.endpoint.sign().cast(pl.Int8)
    if extra is not None:
        ties = (pivot == 0) & window.ready
        if ties.any():
            epsilon_pivot = extra * _int128(d * window.denominator) - window.epsilon_endpoint * _int128(m)
            if 5 * window.denominator >= grid or (ties & (epsilon_pivot != 0)).any():
                return None
            fitted = window.fitted_sign()
    return pivot.sign().cast(pl.Int8).zip_with(nonzero, -fitted if remainder > 0 else fitted)


def _linreg_radix_sign(window: _LinregWindow, p: int, q: int) -> pl.Series | None:
    # One digit contributes at most 6*A*D times its radix in each plane.
    # Reserve room for both planes and the incoming signed carry.
    work = 6 * window.magnitude * window.denominator
    safe_radix = _INT128_LIMIT // (8 * work)
    if safe_radix < 2:
        return None
    width = min(62, safe_radix.bit_length() - 1)
    extra = window.extra
    if extra is not None:
        # The epsilon scale must be an exact power of the radix.
        width = next(bits for bits in (52, 26, 13, 4, 2, 1) if bits <= width)
    radix = 1 << width
    shift = _LINREG_GRID_BITS // width if extra is not None else 0
    unit = _int128(radix)
    digits: list[tuple[pl.Series, pl.Series]] = []
    numerator, denominator = abs(p), q
    while numerator or denominator:
        numerator, p_digit = divmod(numerator, radix)
        denominator, q_digit = divmod(denominator, radix)
        digits.append((_int128(-p_digit if p < 0 else p_digit), _int128(q_digit)))

    carry = pl.repeat(0, len(window.source), dtype=pl.Int128, eager=True)
    tail = pl.repeat(False, len(window.source), dtype=pl.Boolean, eager=True)
    epsilon_observed = extra * _int128(window.denominator) if extra is not None else None
    value = carry
    for index in range(len(digits) + shift):
        value = carry
        if index >= shift:
            p_digit_series, q_digit_series = digits[index - shift]
            value = value + (window.observed * q_digit_series - window.endpoint * p_digit_series)
        if epsilon_observed is not None and index < len(digits):
            p_digit_series, q_digit_series = digits[index]
            value = value + (epsilon_observed * q_digit_series - window.epsilon_endpoint * p_digit_series)
        if index + 1 < len(digits) + shift:
            tail = tail | ((value % unit) != 0)
            carry = value // unit
    # The lower digits are Euclidean remainders. They only decide the sign
    # when the highest signed part is exactly zero.
    return value.sign().cast(pl.Int8).zip_with(value != 0, tail.cast(pl.Int8))


def _linreg_bounded_sign(window: _LinregWindow, ratio: Factor) -> pl.Series | None:
    p, q = ratio
    if p == 0:
        return window.observed_sign()
    denominator, grid, extra = window.denominator, window.grid, window.extra
    cross_bound = denominator * (q + 5 * abs(p))
    if window.magnitude * cross_bound <= _INT128_LIMIT and (extra is None or cross_bound < grid):
        delta = window.observed * _int128(q) - window.endpoint * _int128(p)
        sign = delta.sign().cast(pl.Int8)
        if extra is not None:
            # A nonzero integer difference dominates the maximum epsilon term.
            remainder = extra * _int128(denominator * q) - window.epsilon_endpoint * _int128(p)
            sign = sign.zip_with(delta != 0, remainder.sign().cast(pl.Int8))
        return sign

    observation_bound = window.magnitude * grid + int(extra is not None)
    tiny = q > 5 * observation_bound * abs(p)
    huge = abs(p) > observation_bound * denominator * q
    if (tiny or huge) and (extra is None or 5 * denominator < grid):
        observed = window.observed_sign()
        fitted = window.fitted_sign()
        threshold = -fitted if p > 0 else fitted
        return observed.zip_with(observed != 0, threshold) if tiny else threshold.zip_with(fitted != 0, observed)

    if len(window.source) >= 256:
        if extra is not None and q.bit_length() - abs(p).bit_length() > 64:
            # With effective epsilon every scaled observation is nonzero.
            # The measured fit bound can certify a wider range of tiny factors.
            fit_bound = (grid * _maximum_absolute(window.endpoint)) + 5 * denominator
            if denominator * q > abs(p) * fit_bound:
                return window.observed_sign()
        pivot = _linreg_pivot_sign(window, p, q)
        if pivot is not None:
            return pivot
    return _linreg_radix_sign(window, p, q)


def _bounded_linreg(
    series: pl.Series, length: int, ratios: tuple[Factor | None, ...], effective_epsilon: bool
) -> pl.Series | None:
    rows = len(series)
    nulls = pl.repeat(None, rows, dtype=pl.Int8, eager=True)
    if rows < length:
        return pl.DataFrame([nulls.alias(f"sign_{index}") for index in range(len(ratios))]).to_struct("signs")
    magnitude = max(_maximum_absolute(series), 1)
    denominator = length * (length + 1)
    # Both prefix accumulation/subtraction and the weighted endpoint must fit.
    if 2 * magnitude * rows * (rows + 1) > _INT128_LIMIT or 6 * magnitude * denominator > _INT128_LIMIT // 8:
        return None
    source = series.cast(pl.Int128).fill_null(0)
    extra = None
    if effective_epsilon:
        indicator = series.is_between(-2, 1)
        if indicator.any():
            extra = indicator.fill_null(False).cast(pl.Int128)
    position = pl.int_range(1, rows + 1, dtype=pl.Int64, eager=True).cast(pl.Int128)
    ready = position >= length
    if series.null_count():
        missing = series.is_null().cast(pl.Int64).cum_sum()
        ready = ready & (missing == missing.shift(length, fill_value=0))
    window = _LinregWindow(source, position, length, denominator, magnitude, ready, extra)

    result = []
    for index, ratio in enumerate(ratios):
        sign = nulls
        if ratio is not None:
            bounded = _linreg_bounded_sign(window, ratio)
            if bounded is None:
                return None
            sign = bounded.zip_with(ready, nulls)
        result.append(sign.alias(f"sign_{index}"))
    return pl.DataFrame(result).to_struct("signs")


def linreg_signs(
    source: pl.Expr, period: int, ratios: tuple[Factor | None, ...], *, effective_epsilon: bool = False
) -> pl.Expr:
    """Return exact signs on complete integer windows, before backend masking."""
    length = int(period)
    denominator = length * (length + 1)
    schema = {f"sign_{index}": pl.Int8 for index in range(len(ratios))}

    def compute(series: pl.Series) -> pl.Series:
        bounded = _bounded_linreg(series, length, ratios, effective_epsilon)
        if bounded is not None:
            return bounded
        values: Terms = series.to_list()
        if effective_epsilon:
            values = [None if value is None else value * _LINREG_GRID + int(-2 <= value <= 1) for value in values]
        sums = _box_sums(values, length)
        weights = _weight_sums(values, length)
        flags: list[Flags] = [[None] * len(values) for _ in ratios]
        for row, (value, total, weight) in enumerate(zip(values, sums, weights, strict=True)):
            if total is None or weight is None or value is None:
                continue
            endpoint = 6 * weight - 2 * (length + 1) * total
            for ratio, result in zip(ratios, flags, strict=True):
                if ratio is not None:
                    numerator, divisor = ratio
                    result[row] = _sign(value * denominator * divisor - endpoint * numerator)
        return pl.DataFrame(dict(zip(schema, flags, strict=True)), schema=schema).to_struct("signs")

    return source.map_batches(compute, return_dtype=pl.Struct(schema), is_elementwise=False)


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
    observations: pl.Expr,
    state: pl.Expr,
    projection: Callable[[pl.Expr, pl.Expr], pl.Expr],
    *,
    dtype: pl.DataTypeExpr | None = None,
) -> pl.Expr:
    """Read the complete retained state once before publishing its fields."""
    output = projection(pl.col("observation"), pl.col("state"))
    if dtype is None:
        dtype = pl.dtype_of(projection(observations, state))

    def publish(bundle: pl.Series) -> pl.Series:
        return bundle.struct.unnest().select(output).to_series()

    # Without passing a single struct to a projection, Polars can execute the
    # same private window once per read of its mean and comparisons.
    return pl.struct(observations.alias("observation"), state.alias("state")).map_batches(
        publish, return_dtype=dtype, is_elementwise=False
    )
