"""Exact reductions for supported QStick and ZLMA integer observations."""

from math import nan
from numbers import Integral
from sys import maxsize
from typing import Literal, NamedTuple

import numpy as np
import polars as pl

from polars_ti.maps import Imports
from polars_ti.utils._movement import movement_integer, movement_result
from polars_ti.utils._price import c_period, c_rolling_midpoint, integral_prices, needs_wide_prices
from polars_ti.utils._talib_lookback import c_unstable_bars
from polars_ti.utils._validate import v_talib

_EXACT_WIDE_MODES = {"sma", "midpoint", "ema", "wma", "swma", "trima"}
_EXCLUDED = (pl.Int128, pl.UInt128)
_EMA_GRID_BITS = 1152
_EMA_GRID = 1 << _EMA_GRID_BITS

Terms = list[int | None]


def _derived(left: pl.Expr, right: pl.Expr, multiplier: Literal[1, 2]) -> pl.Expr:
    return left - right if multiplier == 1 else 2 * left - right


def _box_sums(values: Terms, length: int) -> Terms:
    outputs: Terms = [None] * len(values)
    total = missing = 0
    for row, value in enumerate(values):
        total += value or 0
        missing += value is None
        if row >= length:
            leaving = values[row - length]
            total -= leaving or 0
            missing -= leaving is None
        if row >= length - 1 and not missing:
            outputs[row] = total
    return outputs


def _weight_sums(values: Terms, length: int) -> Terms:
    outputs: Terms = [None] * len(values)
    total = weighted = missing = 0
    for row, value in enumerate(values):
        incoming = value or 0
        missing += value is None
        if row < length:
            total += incoming
            weighted += (row + 1) * incoming
        else:
            leaving = values[row - length]
            weighted += length * incoming - total
            total += incoming - (leaving or 0)
            missing -= leaving is None
        if row >= length - 1 and not missing:
            outputs[row] = weighted
    return outputs


def _nearest_even(numerator: int, denominator: int) -> int:
    integer, remainder = divmod(numerator, denominator)
    doubled = 2 * remainder
    return integer + int(doubled > denominator or (doubled == denominator and integer % 2 == 1))


def _first_observed(values: Terms, start: int = 0) -> int:
    return next((row for row in range(start, len(values)) if values[row] is not None), len(values))


class _IntegerEMASeed(NamedTuple):
    row: int
    total: int
    count: int
    publish: int


def _integer_ema_seed(
    values: Terms, length: int, accelerated: bool, unstable: int, first_price: bool
) -> _IntegerEMASeed | None:
    start = _first_observed(values)
    available = len(values) - start
    # TA-Lib's first-price mode still publishes nothing before a complete window.
    if available < (length + unstable if accelerated else length):
        return None

    publish = start + length - 1 + unstable if accelerated else start
    if not first_price:
        seed = values[start : start + length]
        if all(value is not None for value in seed):
            seed_count = length
            seed_total = sum(value for value in seed if value is not None)
            start += length - 1
        elif accelerated:
            return None
        else:
            start = _first_observed(values, start + length)
            if start == len(values):
                return None
            seed_count = 1
            seed_total = values[start] or 0
    else:
        seed_count = 1
        seed_total = values[start] or 0
    return _IntegerEMASeed(start, seed_total, seed_count, publish)


def _integer_ema(values: Terms, length: int, accelerated: bool, unstable: int, first_price: bool) -> pl.Series:
    outputs = [nan] * len(values)
    seed = _integer_ema_seed(values, length, accelerated, unstable, first_price)
    if seed is None:
        return pl.Series(outputs, dtype=pl.Float64)
    start, seed_total, seed_count, publish = seed

    # The register, unlike its published value, retains the seed residual.
    state = _nearest_even(seed_total << _EMA_GRID_BITS, seed_count)
    published = seed_total / seed_count
    negative = seed_total < 0
    if start >= publish:
        outputs[start] = published

    for row in range(start + 1, len(values)):
        value = values[row]
        if value is None:
            if accelerated:
                break
        else:
            numerator = (length - 1) * state + (value << (_EMA_GRID_BITS + 1))
            if numerator or state or value:
                negative = numerator < 0
            state = _nearest_even(numerator, length + 1)
            published = state / _EMA_GRID if state else (-0.0 if negative else 0.0)
        if row >= publish:
            outputs[row] = published

    return pl.Series(outputs, dtype=pl.Float64)


def _wide_average(values: Terms, length: int, mode: str, accelerated: bool) -> pl.Series:
    if accelerated:
        import talib

        c_kernel = getattr(talib, mode.upper())
        length = c_period(length, c_kernel, 1)
    if mode == "ema":
        unstable = c_unstable_bars("EMA", length) if accelerated else 0
        first_price = bool(talib.get_compatibility()) if accelerated else False
        return _integer_ema(values, length, accelerated, unstable, first_price)
    if mode == "midpoint":
        prices = pl.Series("term", values, dtype=pl.Int128).to_frame()
        return c_rolling_midpoint(prices, "term", "term", length, exact_derived=True)

    unavailable = None if not accelerated and mode in ("sma", "swma") else nan
    masked: list[bool] | None = None
    if accelerated:
        start = _first_observed(values)
        if len(values) - start < length:
            return pl.Series([nan] * len(values), dtype=pl.Float64)
        if None in values[start:]:
            # Actual C routines can recover differently after a gap. A bounded
            # marker input retains their availability without rounding prices.
            markers = np.array([nan if value is None else 0.0 for value in values], dtype=np.float64)
            masked = np.isnan(c_kernel(markers, timeperiod=length)).tolist()

    return integer_weighted_average(values, length, mode, unavailable, masked)


def integer_weighted_average(
    values: Terms,
    length: int,
    mode: str,
    unavailable: float | None,
    masked: list[bool] | None,
    *,
    triangle: tuple[int, int] | None = None,
) -> pl.Series:
    """Reduce already exact terms using the selected integer weight shape."""
    numerators, denominator = _integer_weighted_totals(values, length, mode, triangle)
    result = [
        unavailable if value is None or (masked is not None and masked[row]) else value / denominator
        for row, value in enumerate(numerators)
    ]
    return pl.Series(result, dtype=pl.Float64)


def _integer_weighted_totals(
    values: Terms, length: int, mode: str, triangle: tuple[int, int] | None = None
) -> tuple[Terms, int]:
    if mode == "wma":
        numerators = _weight_sums(values, length)
        denominator = length * (length + 1) // 2
    elif mode in ("trima", "swma"):
        first, second = triangle or ((length + 1) // 2, length // 2 + 1)
        # Keep the first box as a sum, so the triangle divides only once.
        numerators = _box_sums(_box_sums(values, first), second)
        denominator = first * second
    else:
        numerators = _box_sums(values, length)
        denominator = length
    return numerators, denominator


def derived_moving_average(
    left: pl.Expr, right: pl.Expr, multiplier: Literal[1, 2], mode: str, length: int, talib: bool
) -> pl.Expr:
    """Select the exact local reduction from the original declared price types."""
    from polars_ti.ma import _PL_MA_FUNCS, ma

    resolved = mode.lower() if isinstance(mode, str) else "ema"
    if resolved not in _PL_MA_FUNCS:
        resolved = "ema"
    legacy_term = _derived(left, right, multiplier)
    legacy = ma(resolved, legacy_term, length, talib=talib)
    if not isinstance(length, Integral) or isinstance(length, np.timedelta64) or length <= 0:
        return legacy

    period = int(length)
    accelerated = Imports["talib"] and v_talib(talib) and period > 1 and resolved != "swma"
    if resolved == "midpoint" and not accelerated and period < maxsize:
        # Legacy Decimal expressions can plan and materialize as different dtypes.
        eligible = integral_prices(left, right)
        terms = _derived(movement_integer(left, eligible), movement_integer(right, eligible), multiplier)
        minimum = terms.rolling_min(period, min_samples=period)
        maximum = terms.rolling_max(period, min_samples=period)
        return movement_result(eligible, (minimum + maximum) / 2, legacy)

    legacy_batch = ma(resolved, pl.col("legacy_term"), length, talib=talib)
    narrow_batch = ma(resolved, pl.col("term"), length, talib=talib)

    def compute(batch: pl.Series) -> pl.Series:
        frame = batch.struct.unnest()
        left_values, right_values = frame["left"], frame["right"]
        integer = all(
            series.dtype.is_integer() and series.dtype not in _EXCLUDED for series in (left_values, right_values)
        )
        wide = needs_wide_prices(left_values, right_values)
        if not integer or wide and (resolved not in _EXACT_WIDE_MODES or not accelerated and period >= maxsize):
            return frame.select(legacy_batch).to_series()

        left_prices: Terms = left_values.to_list()
        right_prices: Terms = right_values.to_list()
        terms = [
            multiplier * price - prior if price is not None and prior is not None else None
            for price, prior in zip(left_prices, right_prices, strict=True)
        ]
        if wide:
            return _wide_average(terms, period, resolved, accelerated)
        narrow = pl.Series("term", terms, dtype=pl.Float64, strict=False).to_frame()
        return narrow.select(narrow_batch).to_series()

    # Polars resolves weak literals against their counterpart in this expression.
    return pl.struct(left.alias("left"), right.alias("right"), legacy_term.alias("legacy_term")).map_batches(
        compute, return_dtype=pl.dtype_of(legacy), is_elementwise=False
    )
