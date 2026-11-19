# -*- coding: utf-8 -*-
# =============================================================================
# Polars HLC3 Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import c_price_average, price_average
from polars_ti.utils._validate import v_expr


def hlc3(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: HLC3 - Typical Price (Average of High, Low, Close)

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        talib: If True and TA-Lib available, uses TA-Lib TYPPRICE. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: HLC3 expression
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)
    if any(x is None for x in [high_expr, low_expr, close_expr]):
        return None

    if Imports["talib"] and v_talib(talib):

        def compute(prices: pl.Series) -> pl.Series:
            from talib import TYPPRICE

            return c_price_average(prices, ("_high", "_low", "_close"), TYPPRICE)

        hlc3_expr = pl.struct(high_expr.alias("_high"), low_expr.alias("_low"), close_expr.alias("_close")).map_batches(
            compute, return_dtype=pl.Float64
        )
    else:
        hlc3_expr = price_average(high_expr, low_expr, close_expr, floating_divisor=True)

    if offset != 0:
        hlc3_expr = hlc3_expr.shift(offset)

    return hlc3_expr.alias("HLC3")
