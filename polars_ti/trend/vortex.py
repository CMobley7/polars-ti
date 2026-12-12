# -*- coding: utf-8 -*-
# =============================================================================
# Polars Vortex Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import price_difference
from polars_ti.utils._rolling import rolling_window_sum
from polars_ti.utils._validate import v_expr


def vortex(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    length: int = 14,
    drift: int = 1,
    offset: int = 0,
    *,
    talib: bool = True,
) -> PlExpr:
    """Polars: Vortex Indicator

    Two oscillators capturing positive and negative trend movement.
    Floating window sums use the represented terms in their active windows.

    Formula:
        VMP = abs(high - low.shift(1))
        VMM = abs(low - high.shift(1))
        VIP = sum(VMP, length) / sum(TR, length)
        VIM = sum(VMM, length) / sum(TR, length)

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        length: Period. Default: 14
        drift: Difference period. Default: 1
        offset: Shift result. Default: 0
        talib: Use TA-Lib for true range when available. Default: True

    Returns:
        pl.Expr: Struct with VTXP and VTXM columns
    """
    from polars_ti.volatility.true_range import true_range

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    tr = true_range(high_expr, low_expr, close_expr, talib=talib)
    tr_sum = rolling_window_sum(tr, length, scalar_inputs=(high_expr, low_expr, close_expr))

    vmp = price_difference(high_expr, low_expr.shift(drift), absolute=True)
    vmm = price_difference(low_expr, high_expr.shift(drift), absolute=True)

    vip = rolling_window_sum(vmp, length, scalar_inputs=(high_expr, low_expr)) / tr_sum
    vim = rolling_window_sum(vmm, length, scalar_inputs=(high_expr, low_expr)) / tr_sum

    if offset != 0:
        vip = vip.shift(offset)
        vim = vim.shift(offset)

    return pl.struct(
        vip.alias(f"VTXP_{length}"),
        vim.alias(f"VTXM_{length}"),
    ).alias(f"VTX_{length}")
