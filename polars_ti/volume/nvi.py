# -*- coding: utf-8 -*-
# =============================================================================
# Polars NVI (Negative Volume Index) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._validate import v_expr


def nvi(
    close: IntoExpr,
    volume: IntoExpr,
    length: int = 1,
    initial: float = 1000.0,
    offset: int = 0,
) -> PlExpr:
    """Polars: Negative Volume Index (NVI)

    The Negative Volume Index is a cumulative indicator that uses volume
    change in an attempt to identify where smart money is active.

    Args:
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        length: ROC period. Default: 1
        initial: Initial NVI value. Default: 1000
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: NVI expression
    """
    from polars_ti.momentum.roc import roc

    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    roc_expr = roc(close_expr, length=length, scalar=1.0, talib=False, offset=0)
    vol_decreased = volume_expr.diff() < 0
    multiplier = pl.when(vol_decreased).then(1.0 + roc_expr).otherwise(1.0).fill_null(1.0)
    nvi_expr = initial * multiplier.cum_prod()

    if offset != 0:
        nvi_expr = nvi_expr.shift(offset)

    return nvi_expr.alias(f"NVI_{length}")
