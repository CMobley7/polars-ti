# -*- coding: utf-8 -*-
# =============================================================================
# Polars TYPPRICE Implementation
# =============================================================================
from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.overlap.hlc3 import hlc3


def typprice(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Typical Price (TYPPRICE)

    Per-bar (High + Low + Close) / 3.  Equivalent to ta.hlc3.
    TA-Lib name: TYPPRICE.

    Args:
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        talib: If True and TA-Lib installed, use TA-Lib TYPPRICE. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: TYPPRICE expression.
    """
    result = hlc3(high, low, close, talib=talib, offset=offset)
    return None if result is None else result.alias("TYPPRICE")
