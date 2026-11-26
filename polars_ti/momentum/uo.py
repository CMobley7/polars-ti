# -*- coding: utf-8 -*-
# =============================================================================
# Polars UO (Ultimate Oscillator) Implementation
# =============================================================================
from collections.abc import Iterable
from math import nan
from numbers import Integral

import numpy as np
import polars as pl
import polars.selectors as cs

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._movement import movement_integer, movement_result
from polars_ti.utils._polars import POLARS_2
from polars_ti.utils._price import (
    as_c_prices,
    c_first_row,
    c_price_array,
    declared_decimal_prices,
    integral_prices,
    legacy_float_array,
    wide_price_route,
)
from polars_ti.utils._validate import v_expr

_OHLC_COLUMNS = ("high", "low", "close")
_C_DEFAULT_PERIOD = -(2**31)
_C_PERIOD_DEFAULTS = (7, 14, 28)
_C_WEIGHTS = (4.0, 2.0, 1.0)
type Periods = tuple[int, int, int]
type Weights = tuple[float, float, float]
type OscillatorTerm = int | float


def _uses_previous(
    previous: pl.Expr, wide_previous: pl.Expr, exact: pl.Expr, legacy: pl.Expr, eligible: pl.Expr
) -> pl.Expr:
    # An equal horizontal extreme selects its second operand. Comparing
    # against the historical extrema also retains the installed NaN ordering.
    selected = previous.cast(pl.dtype_of(legacy), strict=False) == legacy
    return pl.when(eligible).then(wide_previous == exact).otherwise(selected).fill_null(False)


def _unsigned_window_total(batch: pl.Series, length: int) -> pl.Series:
    """Roll the unsigned terms and negative exact replacements separately."""
    if batch.is_empty() or not batch.struct.field("selected")[0]:
        return pl.Series([None], dtype=pl.Float64).new_from_index(0, len(batch))

    frame = batch.struct.unnest()
    exact = pl.col("exact")
    known = exact.is_not_null()
    negative = (exact < 0).fill_null(False)

    def total(term: pl.Expr) -> pl.Expr:
        return term.rolling_sum(window_size=length, min_samples=length)

    # Nonnegative replacements participate in the original modular addition.
    unsigned = pl.coalesce(exact.cast(pl.UInt128, strict=False), pl.col("term"))
    adjusted = total(pl.when(negative).then(pl.lit(0, dtype=pl.UInt128)).otherwise(unsigned))
    # When this leg has no replacement, use its original modular rolling total.
    unsigned_sum = pl.when(total(known.cast(pl.UInt8)) > 0).then(adjusted).otherwise(pl.col("original"))
    negative_sum = total(pl.when(negative).then(exact).otherwise(0))
    combined = unsigned_sum + negative_sum.cast(pl.UInt128, wrap_numerical=True)

    # A modular borrow represents a genuine negative replacement result. The
    # other totals retain the original signed or real conversion at division.
    borrowed = (negative_sum < 0) & (combined > unsigned_sum)
    signed = combined.cast(pl.Int128, wrap_numerical=True)
    legacy = combined.cast(pl.Int128, strict=False) if frame["signed_boundary"][0] else combined
    return frame.select(pl.when(borrowed).then(signed.cast(pl.Float64)).otherwise(legacy.cast(pl.Float64))).to_series()


def _native_window_ratio(
    buying: pl.Expr,
    price_range: pl.Expr,
    exact_buying: pl.Expr,
    exact_range: pl.Expr,
    eligible: pl.Expr,
    length: int,
) -> pl.Expr:
    def total(term: pl.Expr) -> pl.Expr:
        return term.rolling_sum(window_size=length, min_samples=length)

    original_buying = total(buying)
    original_range = total(price_range)
    legacy = original_buying / original_range
    target = pl.dtype_of(legacy)
    signed_boundary = pl.dtype_of(original_buying + original_range).matches(cs.by_dtype(pl.Int128))
    observed = (exact_buying.is_not_null() | exact_range.is_not_null()).cast(pl.UInt8)
    use_exact = eligible & (total(observed) > 0)

    def mixed_total(term: pl.Expr, original: pl.Expr, exact: pl.Expr) -> pl.Expr:
        known = exact.is_not_null()
        mixed = movement_result(known, exact, term)
        exact_sum = total(exact)
        # Keep a wholly integral window exact through the sum even when
        # the other leg or neighboring windows contain real terms.
        ordinary = pl.when(exact_sum.is_not_null()).then(exact_sum.cast(target, strict=False)).otherwise(total(mixed))

        # Keep the extra rolling work out of other declared dtype paths.
        unsigned_lane = eligible & pl.dtype_of(original).matches(cs.by_dtype(pl.UInt128))
        unsigned_value = pl.struct(
            term=pl.when(unsigned_lane).then(term).cast(pl.UInt128, strict=False),
            original=pl.when(unsigned_lane).then(original).cast(pl.UInt128, strict=False),
            exact=exact,
            selected=unsigned_lane,
            signed_boundary=signed_boundary,
        ).map_batches(
            lambda batch: _unsigned_window_total(batch, length), return_dtype=pl.Float64, is_elementwise=False
        )
        return movement_result(unsigned_lane, unsigned_value, ordinary)

    # Polars evaluates both arms of a selection. Mask before division so
    # a speculative Decimal total cannot replace a legacy result or error.
    numerator = pl.when(use_exact).then(mixed_total(buying, original_buying, exact_buying))
    denominator = pl.when(use_exact).then(mixed_total(price_range, original_range, exact_range))
    return movement_result(use_exact, numerator / denominator, legacy)


def _native_uo(high: pl.Expr, low: pl.Expr, close: pl.Expr, periods: Periods, weights: Weights, drift: int) -> pl.Expr:
    previous = close.shift(drift)
    lowest, highest = pl.min_horizontal(low, previous), pl.max_horizontal(high, previous)
    permitted = ~declared_decimal_prices(high, low, close)
    eligible = permitted & (integral_prices(close) | integral_prices(high, low))
    wide_high, wide_low, wide_close = (
        movement_integer(price, permitted & integral_prices(price)) for price in (high, low, close)
    )
    wide_previous = wide_close.shift(drift)
    # Do not coerce a declared Decimal through the speculative comparison.
    compare_high, compare_low, compare_close = (pl.when(permitted).then(price) for price in (high, low, close))
    compare_previous = compare_close.shift(drift)
    compare_lowest = pl.min_horizontal(compare_low, compare_previous)
    compare_highest = pl.max_horizontal(compare_high, compare_previous)
    prior_is_low = _uses_previous(
        compare_previous,
        wide_previous,
        pl.min_horizontal(wide_low, wide_previous),
        compare_lowest,
        integral_prices(low, close),
    )
    prior_is_high = _uses_previous(
        compare_previous,
        wide_previous,
        pl.max_horizontal(wide_high, wide_previous),
        compare_highest,
        integral_prices(high, close),
    )

    exact_buying = pl.when(prior_is_low).then(wide_close - wide_previous).otherwise(wide_close - wide_low)
    exact_high = pl.when(prior_is_high).then(wide_previous).otherwise(wide_high)
    exact_low = pl.when(prior_is_low).then(wide_previous).otherwise(wide_low)
    exact_range = exact_high - exact_low
    ratios = (
        _native_window_ratio(close - lowest, highest - lowest, exact_buying, exact_range, eligible, period)
        for period in periods
    )
    return _weighted_uo(ratios, weights)


def _weighted_uo(ratios: Iterable[pl.Expr], weights: Weights) -> pl.Expr:
    fast_weight, medium_weight, slow_weight = weights
    fast, medium, slow = ratios
    weighted = (fast_weight * fast) + (medium_weight * medium) + (slow_weight * slow)
    total_weight = fast_weight + medium_weight + slow_weight
    if not POLARS_2:
        return 100 * weighted / total_weight

    def normalize(values: pl.Series) -> pl.Series:
        # Dividing a one-row streaming partition uses a different floating
        # kernel from the eager vector. Normalize each complete projection.
        return values / total_weight

    scaled = 100 * weighted
    return scaled.map_batches(normalize, return_dtype=pl.dtype_of(scaled / total_weight))


def _c_less(left: OscillatorTerm, right: OscillatorTerm) -> bool:
    if isinstance(left, int) and isinstance(right, int):
        return left < right
    return float(left) < float(right)


def _c_difference(left: OscillatorTerm, right: OscillatorTerm) -> OscillatorTerm:
    if isinstance(left, int) and isinstance(right, int):
        return left - right
    return float(left) - float(right)


def _c_terms(
    high: OscillatorTerm, low: OscillatorTerm, close: OscillatorTerm, previous: OscillatorTerm
) -> tuple[OscillatorTerm, OscillatorTerm]:
    buying_from_low = _c_difference(close, low)
    buying_from_previous = _c_difference(close, previous)
    buying = buying_from_low if _c_less(low, previous) else buying_from_previous
    price_range = _c_difference(high, low)
    for candidate in (abs(_c_difference(previous, high)), abs(_c_difference(previous, low))):
        if _c_less(price_range, candidate):
            price_range = candidate
    return buying, price_range


def _c_periods(periods: Periods) -> list[int]:
    from talib import ULTOSC

    if not all(
        isinstance(period, Integral)
        and not isinstance(period, np.timedelta64)
        and (period == _C_DEFAULT_PERIOD or 1 <= period <= 100_000)
        for period in periods
    ):
        # Validate as a group so conversion errors keep the binding's precedence.
        probe = np.zeros(1, dtype=np.float64)
        ULTOSC(probe, probe, probe, *periods)
    return sorted(
        default if int(period) == _C_DEFAULT_PERIOD else int(period)
        for period, default in zip(periods, _C_PERIOD_DEFAULTS, strict=True)
    )


def _c_uo(frame: pl.DataFrame, requested: Periods) -> pl.Series:
    from talib import ULTOSC

    high, low, close = (frame[name] for name in _OHLC_COLUMNS)
    if frame.is_empty() or not frame["exact"][0]:
        arrays = tuple(legacy_float_array(price) for price in (high, low, close))
        return pl.Series(c_price_array(ULTOSC, arrays, *requested))

    source = as_c_prices(frame, _OHLC_COLUMNS, legacy_excluded_conversion=True)
    periods = _c_periods(requested)
    longest = periods[-1]
    start = c_first_row(source, *_OHLC_COLUMNS)
    first_output = start + longest
    output = [nan] * len(source)
    if first_output >= len(source):
        return pl.Series(output, dtype=pl.Float64)

    highs, lows, closes = (
        [nan if value is None else value for value in source[name].to_list()] for name in _OHLC_COLUMNS
    )
    buying_totals: list[OscillatorTerm] = [0, 0, 0]
    range_totals: list[OscillatorTerm] = [0, 0, 0]
    reset_through = [start, start, start]
    terms: list[tuple[OscillatorTerm, OscillatorTerm]] = [(0, 0)] * longest
    zero_run = 0
    for row in range(start + 1, len(source)):
        slot = (row - start - 1) % longest
        buying, price_range = _c_terms(highs[row], lows[row], closes[row], closes[row - 1])
        terms[slot] = buying, price_range
        zero_run = zero_run + 1 if buying == 0 and price_range == 0 else 0
        weighted = 0.0
        for index, (period, weight) in enumerate(zip(periods, _C_WEIGHTS, strict=True)):
            if row <= first_output - period:
                continue
            buying_totals[index] += buying
            range_totals[index] += price_range
            if row < first_output:
                continue
            # Once promoted by a real update, a lane retains its floating
            # state until C would reset this whole window to zero.
            if zero_run >= period:
                buying_totals[index] = range_totals[index] = 0
                reset_through[index] = row
                continue
            if range_totals[index] > 0:
                weighted += weight * (buying_totals[index] / range_totals[index])
            # Terms still in the ring from a reset are already known zeros.
            if row - period + 1 > reset_through[index]:
                leaving_buying, leaving_range = terms[(slot - period + 1) % longest]
                buying_totals[index] -= leaving_buying
                range_totals[index] -= leaving_range
        if row >= first_output:
            output[row] = 100.0 * (weighted / 7.0)
    return pl.Series(output, dtype=pl.Float64)


def uo(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    fast: int = 7,
    medium: int = 14,
    slow: int = 28,
    fast_w: float = 4.0,
    medium_w: float = 2.0,
    slow_w: float = 1.0,
    talib: bool = True,
    drift: int = 1,
    offset: int = 0,
) -> PlExpr:
    """Polars: Ultimate Oscillator (UO)

    The Ultimate Oscillator is a momentum indicator over three different
    periods. It attempts to correct false divergence trading signals.

    Sources:
        https://www.investopedia.com/terms/u/ultimateoscillator.asp
        https://school.stockcharts.com/doku.php?id=technical_indicators:ultimate_oscillator

    Calculation:
        BP = Close - min(Low, PreviousClose)
        TR = max(High, PreviousClose) - min(Low, PreviousClose)
        Fast_avg = sum(BP, fast) / sum(TR, fast)
        Medium_avg = sum(BP, medium) / sum(TR, medium)
        Slow_avg = sum(BP, slow) / sum(TR, slow)
        UO = 100 * (fast_w * Fast + medium_w * Medium + slow_w * Slow) / total_weight

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        fast: Fast period. Default: 7
        medium: Medium period. Default: 14
        slow: Slow period. Default: 28
        fast_w: Fast weight. Default: 4.0
        medium_w: Medium weight. Default: 2.0
        slow_w: Slow weight. Default: 1.0
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        drift: Periods for previous close. Default: 1
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: Ultimate Oscillator values
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib as validate_talib

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if high_expr is None or low_expr is None or close_expr is None:
        return None

    _props = f"_{fast}_{medium}_{slow}"
    # TA-Lib ULTOSC is fixed at weights 4/2/1 and drift=1; the weighted blend is
    # not recoverable from its single scalar output, so honor non-default weights
    # or drift by falling through to the native path (which applies both).
    _use_talib = (
        Imports["talib"]
        and validate_talib(talib)
        and fast_w == 4.0
        and medium_w == 2.0
        and slow_w == 1.0
        and drift == 1
    )

    if _use_talib:
        exact = ~declared_decimal_prices(high_expr, low_expr, close_expr) & (
            wide_price_route(close_expr)
            | wide_price_route(high_expr, low_expr)
            | wide_price_route(high_expr, close_expr)
            | wide_price_route(low_expr, close_expr)
        )
        # Build struct and compute
        uo_expr = pl.struct(
            [
                high_expr.alias("high"),
                low_expr.alias("low"),
                close_expr.alias("close"),
                exact.alias("exact"),
            ]
        ).map_batches(lambda s: _c_uo(s.struct.unnest(), (fast, medium, slow)), return_dtype=pl.Float64)
    else:
        uo_expr = _native_uo(high_expr, low_expr, close_expr, (fast, medium, slow), (fast_w, medium_w, slow_w), drift)

    if offset != 0:
        uo_expr = uo_expr.shift(offset)

    return uo_expr.alias(f"UO{_props}")
