# -*- coding: utf-8 -*-
# =============================================================================
# Polars WCP Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import c_price_average, price_average
from polars_ti.utils._validate import v_expr
from polars_ti.maps import Imports


def wcp(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Weighted Closing Price (WCP)

    The accelerated route returns Float64 and pads offsets with NaN.
    Native offsets pad with null.

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: WCP expression
    """
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if Imports["talib"] and talib:

        def compute_wcp(struct: pl.Series) -> pl.Series:
            from talib import WCLPRICE

            result = c_price_average(struct, ("h", "l", "c"), WCLPRICE, weights=(1, 1, 2))
            return result.shift(offset, fill_value=float("nan")) if offset != 0 else result

        result = pl.struct(high_expr.alias("h"), low_expr.alias("l"), close_expr.alias("c")).map_batches(
            compute_wcp, return_dtype=pl.Float64
        )
    else:
        result = price_average(high_expr, low_expr, close_expr, weights=(1, 1, 2))
        if offset != 0:
            result = result.shift(offset)

    return result.alias("WCP")
