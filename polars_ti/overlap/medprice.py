# -*- coding: utf-8 -*-
# =============================================================================
# Polars MEDPRICE Implementation
# =============================================================================
from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.overlap.hl2 import _hl2


def medprice(
    high: IntoExpr,
    low: IntoExpr,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Median Price (MEDPRICE)

    Per-bar (High + Low) / 2.  Equivalent to ta.hl2.
    TA-Lib name: MEDPRICE.

    Note: distinct from ta.midprice which is a rolling max/min indicator.

    Args:
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        talib: If True and TA-Lib installed, use TA-Lib MEDPRICE. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: MEDPRICE expression.
    """
    return _hl2(high, low, talib, offset, name="MEDPRICE", floating_divisor=True)
