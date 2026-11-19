# -*- coding: utf-8 -*-
# =============================================================================
# Polars AVGPRICE Implementation
# =============================================================================
from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.overlap.ohlc4 import _ohlc4


def avgprice(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Average Price (AVGPRICE)

    Per-bar (Open + High + Low + Close) / 4.  Equivalent to ta.ohlc4.
    TA-Lib name: AVGPRICE.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        talib: If True and TA-Lib installed, use TA-Lib AVGPRICE. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: AVGPRICE expression.
    """
    return _ohlc4(open_, high, low, close, talib, offset, name="AVGPRICE", floating_divisor=True)
