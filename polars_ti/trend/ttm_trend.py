# -*- coding: utf-8 -*-
# =============================================================================
# Polars TTM Trend Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import finite_observation, integral_prices, wide_price
from polars_ti.utils._validate import v_expr


def ttm_trend(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    length: int = 6,
    offset: int = 0,
) -> PlExpr:
    """Polars: TTM Trend

    Checks if close is above/below the rolling average of HL2 over length bars.
    The current close and the full high/low window must be finite.
    Equality counts as downtrend.

    Formula:
        trend_avg = rolling_mean(HL2, length)
        TTM_TRND = 1 if close > trend_avg else -1

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        length: Period. Default: 6
        offset: Shift result. Default: 0

    Returns:
        pl.Expr: Int32 scalar trend, +1 above trend, -1 at or below trend,
            and null when the observation is unavailable.
    """
    from polars_ti.overlap.hl2 import hl2

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if high_expr is None or low_expr is None or close_expr is None:
        return None

    pairs = finite_observation(high_expr) & finite_observation(low_expr)
    complete = pairs.fill_null(False).cast(pl.UInt32).rolling_sum(length) == length
    available = finite_observation(close_expr) & complete
    midpoints = hl2(high_expr, low_expr)
    trend_avg = midpoints.rolling_mean(window_size=length)

    high_wide, low_wide, close_wide = (wide_price(price) for price in (high_expr, low_expr, close_expr))
    sum_of_pairs = (high_wide + low_wide).rolling_sum(length)
    exact = 2 * length * close_wide > sum_of_pairs
    above = pl.when(integral_prices(high_expr, low_expr, close_expr)).then(exact).otherwise(close_expr > trend_avg)
    ttm = pl.when(available).then(pl.when(above).then(1).otherwise(-1))

    if offset != 0:
        ttm = ttm.shift(offset)

    return ttm.alias(f"TTM_TRND_{length}")
