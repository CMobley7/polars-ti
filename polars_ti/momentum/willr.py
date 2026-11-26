# -*- coding: utf-8 -*-
# =============================================================================
# Polars WILLR (Williams %R) Implementation
# =============================================================================
from math import nan

import numpy as np
import polars as pl
import polars.selectors as cs

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._movement import movement_integer, movement_result
from polars_ti.utils._price import (
    as_c_prices,
    c_block_extrema,
    c_first_row,
    c_period,
    c_price_array,
    c_price_result,
    declared_decimal_prices,
    finite_observation,
    integral_prices,
    legacy_float_array,
    price_difference,
    wide_price_route,
)
from polars_ti.utils._validate import v_expr


def _native_willr(high: pl.Expr, low: pl.Expr, close: pl.Expr, length: int) -> pl.Expr:
    highest = high.rolling_max(window_size=length, min_samples=length)
    lowest = low.rolling_min(window_size=length, min_samples=length)
    original_width = highest - lowest
    legacy = (close - lowest) / original_width - 1
    target = pl.dtype_of(legacy)
    permitted = ~declared_decimal_prices(high, low, close)
    range_pair = permitted & integral_prices(high, low)
    lower_pair = permitted & integral_prices(close, low)
    # The upper formula also depends on the low participating in ordinary
    # real division or supported integer arithmetic.
    supported_low = integral_prices(low) | pl.dtype_of(low).matches(cs.float())
    upper_pair = permitted & integral_prices(high, close) & supported_low
    eligible = range_pair | lower_pair | upper_pair

    def difference(left: pl.Expr, right: pl.Expr, eligible: pl.Expr) -> pl.Expr:
        exact = movement_integer(left, eligible) - movement_integer(right, eligible)
        real = pl.when(permitted).then(left - right).cast(target, strict=False)
        return movement_result(eligible, exact, real)

    width = difference(highest, lowest, range_pair)
    lower = difference(close, lowest, lower_pair) / width - 1
    from_high = movement_integer(close, upper_pair) - movement_integer(highest, upper_pair)
    upper = from_high.cast(target, strict=False) / width
    prices = (high, low, close)
    all_named = all(
        price.meta.undo_aliases().meta.is_column() and not price.meta.has_multiple_outputs() for price in prices
    )
    compact = (
        not all_named
        and sum(price.meta.is_column() for price in prices) >= 2
        and not any(price.meta.has_multiple_outputs() for price in prices)
    )
    upper = pl.when((from_high == 0) & (width != 0)).then(0).otherwise(upper)
    use_upper = upper_pair & finite_observation(lowest) & finite_observation(width)
    result = pl.when(use_upper).then(upper).otherwise(lower)
    # Keep the final scaling outside type selection so an uncorrected
    # Decimal expression retains its historically materialized dtype.

    high_type, low_type, close_type, width_type = map(pl.dtype_of, prices + (original_width,))
    may_wrap = width_type.matches(cs.unsigned_integer()) | (width_type == high_type) | (width_type == low_type)
    active = close_type.matches(cs.decimal()) & integral_prices(high, low, original_width) & may_wrap

    widened = pl.when(active).then(highest).cast(pl.Int128, strict=False) - pl.when(active).then(lowest).cast(
        pl.Int128, strict=False
    )
    if compact:
        wrapped = active & widened.cast(width_type, strict=False).is_null()
        # A one-item list binds the rolling width once per row, including when
        # the caller slices or reduces WILLR within a group.
        bound = pl.struct(
            pl.when(permitted).then(pl.lit(None).cast(target)).alias("declaration"),
            widened.alias("wide"),
        )
        wide = pl.element().struct.field("wide")
        corrected_width = pl.concat_list(bound).list.agg(
            pl.when(wide.cast(width_type, strict=False).is_null()).then(wide).first()
        )
    else:
        wrapped = active & (widened != pl.when(active).then(original_width).cast(pl.Int128, strict=False))
        corrected_width = pl.when(wrapped).then(widened)
    numerator = close - lowest
    ratio_type = pl.dtype_of(numerator / original_width)
    repaired = (numerator / corrected_width).cast(ratio_type, strict=False) - 1
    # Mask the subtraction on wrapped rows. This leaves the numerator and
    # original denominator intact for native validation of all other dtypes.
    retained = numerator / original_width - pl.when(~wrapped).then(pl.lit(1))
    fallback = pl.when(active).then(repaired).cast(target, strict=False).fill_null(retained)
    exact = pl.when(eligible).then(result).cast(target, strict=False)
    return 100 * pl.when(eligible).then(exact).otherwise(fallback)


def _c_willr(frame: pl.DataFrame, length: int) -> pl.Series:
    from talib import WILLR

    names = ("high", "low", "close")
    high, low, close = (frame[name] for name in names)
    if frame.is_empty() or not frame["exact"][0]:
        arrays = tuple(legacy_float_array(price) for price in (high, low, close))
        return pl.Series(c_price_array(WILLR, arrays, length))

    source = as_c_prices(frame, names, legacy_excluded_conversion=True)
    if isinstance(length, np.timedelta64):
        # Duration equality can bypass the binding's unit-dependent coercion.
        probe = np.zeros(1, dtype=np.float64)
        WILLR(probe, probe, probe, length)
        length = int(length)
    period = c_period(length, WILLR, 3, default=14)
    start = c_first_row(source, *names)
    if len(source) - start < period:
        return pl.Series([nan] * len(source), dtype=pl.Float64)
    active = source.slice(start).with_columns(pl.int_range(pl.len()).alias("_position"))
    highest, lowest = c_block_extrema(
        pl.col("high").fill_nan(None), pl.col("low").fill_nan(None), pl.col("_position"), period
    )
    width = price_difference(highest, lowest)
    threshold = 1e-14 * (highest.cast(pl.Float64).abs() + lowest.cast(pl.Float64).abs())
    ratio = price_difference(highest, pl.col("close")) / width * -100.0
    flat = ~width.is_nan() & (width.abs() <= threshold)
    value = (
        pl.when(flat)
        .then(0.0)
        .when(ratio.is_nan())
        .then(ratio)
        .when(ratio > 0.0)
        .then(0.0)
        .when(ratio < -100.0)
        .then(-100.0)
        .otherwise(ratio)
    )
    return pl.Series([nan] * start, dtype=pl.Float64).append(c_price_result(active, value))


def willr(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    length: int = 14,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Williams %R (WILLR)

    Momentum oscillator for overbought/oversold conditions.
    Ranges from -100 to 0, where -80 to -100 is oversold and -20 to 0 is overbought.

    Sources:
        https://www.investopedia.com/terms/w/williamsr.asp
        https://school.stockcharts.com/doku.php?id=technical_indicators:williams_r

    Calculation:
        Highest High = rolling_max(high, length)
        Lowest Low = rolling_min(low, length)
        WILLR = 100 * ((close - Lowest Low) / (Highest High - Lowest Low) - 1)
             = -100 * (Highest High - close) / (Highest High - Lowest Low)

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        length: Lookback period. Default: 14
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: WILLR expression (-100 to 0 range)
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib as validate_talib

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if high_expr is None or low_expr is None or close_expr is None:
        return None

    _use_talib = Imports["talib"] and validate_talib(talib)

    if _use_talib:
        exact = ~declared_decimal_prices(high_expr, low_expr, close_expr) & (
            wide_price_route(high_expr, low_expr) | wide_price_route(high_expr, close_expr)
        )
        willr_expr = pl.struct(
            [
                high_expr.alias("high"),
                low_expr.alias("low"),
                close_expr.alias("close"),
                exact.alias("exact"),
            ]
        ).map_batches(lambda s: _c_willr(s.struct.unnest(), length), return_dtype=pl.Float64)
    else:
        willr_expr = _native_willr(high_expr, low_expr, close_expr, length)

    if offset != 0:
        willr_expr = willr_expr.shift(offset)

    return willr_expr.alias(f"WILLR_{length}")
