# -*- coding: utf-8 -*-
# =============================================================================
# Polars OHLC4 Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils import v_talib
from polars_ti.utils._price import c_price_average, price_average
from polars_ti.utils._validate import v_expr


def ohlc4(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: OHLC4 - Average of Open, High, Low, Close

    Uses the same average formula as TA-Lib AVGPRICE. Eligible wide
    integer prices are summed exactly before division even when TA-Lib
    is requested. The accelerated route returns Float64.

    Args:
        open_: Column name or pl.Expr for 'open' prices
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        talib: If True and TA-Lib is installed, route via talib.AVGPRICE.
            Default: True
        offset: Shift the result by N periods. Default: 0

    Returns:
        pl.Expr: OHLC4 expression
    """
    return _ohlc4(open_, high, low, close, talib, offset, name="OHLC4", floating_divisor=False)


def _ohlc4(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    talib: bool,
    offset: int,
    *,
    name: str,
    floating_divisor: bool,
) -> PlExpr:
    open_expr = v_expr(open_)
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    # Consistency with hl2: a None input expr yields None rather than raising.
    if any(e is None for e in [open_expr, high_expr, low_expr, close_expr]):
        return None

    if Imports["talib"] and v_talib(talib):

        def compute(prices: pl.Series) -> pl.Series:
            from talib import AVGPRICE

            return c_price_average(prices, ("_open", "_high", "_low", "_close"), AVGPRICE)

        ohlc4_expr = pl.struct(
            open_expr.alias("_open"), high_expr.alias("_high"), low_expr.alias("_low"), close_expr.alias("_close")
        ).map_batches(compute, return_dtype=pl.Float64)
    else:
        ohlc4_expr = price_average(open_expr, high_expr, low_expr, close_expr, floating_divisor=floating_divisor)

    if offset != 0:
        ohlc4_expr = ohlc4_expr.shift(offset)

    return ohlc4_expr.alias(name)
