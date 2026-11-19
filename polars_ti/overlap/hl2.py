# -*- coding: utf-8 -*-
# =============================================================================
# Polars HL2 Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils import v_talib
from polars_ti.utils._price import c_price_average, price_average
from polars_ti.utils._validate import v_expr


def hl2(high: IntoExpr, low: IntoExpr, talib: bool = True, offset: int = 0) -> PlExpr:
    """Polars: HL2 - Midpoint of High and Low

    Uses the same midpoint formula as TA-Lib MEDPRICE. Eligible wide
    integer prices are summed exactly before division even when TA-Lib
    is requested. The accelerated route returns Float64.

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        talib: If True and TA-Lib is installed, route via talib.MEDPRICE.
            Default: True
        offset: Shift the result by N periods. Default: 0

    Returns:
        pl.Expr: HL2 expression
    """
    return _hl2(high, low, talib, offset, name="HL2", floating_divisor=False)


def _hl2(high: IntoExpr, low: IntoExpr, talib: bool, offset: int, *, name: str, floating_divisor: bool) -> PlExpr:
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    if high_expr is None or low_expr is None:
        return None

    if Imports["talib"] and v_talib(talib):

        def compute(prices: pl.Series) -> pl.Series:
            from talib import MEDPRICE

            return c_price_average(prices, ("_high", "_low"), MEDPRICE)

        hl2_expr = pl.struct(high_expr.alias("_high"), low_expr.alias("_low")).map_batches(
            compute, return_dtype=pl.Float64
        )
    else:
        hl2_expr = price_average(high_expr, low_expr, floating_divisor=floating_divisor)

    if offset != 0:
        hl2_expr = hl2_expr.shift(offset)

    return hl2_expr.alias(name)
