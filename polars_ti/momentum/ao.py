# -*- coding: utf-8 -*-
# =============================================================================
# Polars AO (Awesome Oscillator) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._validate import v_expr


def ao(
    high: IntoExpr,
    low: IntoExpr,
    fast: int = 5,
    slow: int = 34,
    offset: int = 0,
    *,
    talib: bool = True,
) -> PlExpr:
    """Polars: Awesome Oscillator (AO)

    Measures momentum using the difference between fast and slow SMAs
    of the median price (HL2).

    Formula: AO = SMA(HL2, fast) - SMA(HL2, slow)

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        fast: Short period. Default: 5
        slow: Long period. Default: 34
        offset: Shift result. Default: 0
        talib: If True and TA-Lib installed, uses TA-Lib for HL2 median price. Default: True

    Returns:
        pl.Expr: AO expression
    """
    from polars_ti.overlap.hl2 import hl2
    from polars_ti.overlap.sma import sma

    if slow < fast:
        fast, slow = slow, fast

    high_expr = v_expr(high)
    low_expr = v_expr(low)

    # Use pl_hl2 for median price
    hl2_expr = hl2(high_expr, low_expr, talib=talib)

    # Use pl_sma for fast and slow SMAs
    fast_sma = sma(hl2_expr, length=fast, talib=False, offset=0)
    slow_sma = sma(hl2_expr, length=slow, talib=False, offset=0)

    # AO = fast SMA - slow SMA
    ao_expr = fast_sma - slow_sma

    if offset != 0:
        ao_expr = ao_expr.shift(offset)

    return ao_expr.alias(f"AO_{fast}_{slow}")
