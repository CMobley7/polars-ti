# -*- coding: utf-8 -*-
# =============================================================================
# Polars PDIST Implementation (Pure Expressions)
# =============================================================================
from sys import float_info

import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.utils._math import non_zero_range
from polars_ti.utils._price import integral_prices, price_difference, wide_price
from polars_ti.utils._validate import v_expr


def pdist(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    drift: int = 1,
    offset: int = 0,
) -> pl.Expr:
    """Polars: Price Distance (PDIST)

    Pure Polars expressions - measures the "distance" covered by price movements.

    Sources:
        https://www.prorealcode.com/prorealtime-indicators/pricedistance/

    Args:
        open_: Column name or pl.Expr for 'open'
        high: Column name or pl.Expr for 'high'
        low: Column name or pl.Expr for 'low'
        close: Column name or pl.Expr for 'close'
        drift: The difference period. Default: 1
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: PDIST expression
    """
    open_expr = v_expr(open_)
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if open_expr is None or high_expr is None or low_expr is None or close_expr is None:
        return None

    # PDIST = 2 * (high - low) + |open - close.shift| - |close - open|
    # Using non_zero protection like Pandas
    hl_range = non_zero_range(high_expr, low_expr)
    previous = close_expr.shift(drift)
    previous_gap = 2.0 * hl_range + (open_expr - previous).abs()
    legacy = previous_gap - (close_expr - open_expr).abs()
    gap = price_difference(open_expr, previous, absolute=True, dtype_from=previous_gap)
    body = price_difference(close_expr, open_expr, absolute=True, dtype_from=legacy)
    fallback = 2.0 * hl_range + gap - body

    wide_open, wide_high, wide_low, wide_close, wide_previous = (
        wide_price(price) for price in (open_expr, high_expr, low_expr, close_expr, previous)
    )
    exact_range = wide_high - wide_low
    exact = (2 * exact_range + (wide_open - wide_previous).abs() - (wide_close - wide_open).abs()).cast(pl.Float64)
    exact = exact + pl.when(exact_range == 0).then(2.0 * float_info.epsilon).otherwise(0.0)
    target = pl.dtype_of(fallback)
    result = (
        pl.when(integral_prices(open_expr, high_expr, low_expr, close_expr))
        .then(exact.cast(target))
        .otherwise(fallback)
    )

    # Apply offset
    if offset != 0:
        result = result.shift(offset)

    return result.alias("PDIST")
