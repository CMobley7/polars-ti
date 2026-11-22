# -*- coding: utf-8 -*-
# =============================================================================
# Polars NVI (Negative Volume Index) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import integral_prices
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

    integral_volume = integral_prices(volume_expr)
    legacy_volume = pl.when(~integral_volume).then(volume_expr)
    vol_decreased = pl.when(integral_volume).then(volume_expr < volume_expr.shift()).otherwise(legacy_volume.diff() < 0)
    lagged_close = close_expr.shift(length)
    legacy_factor = 1.0 + roc(close_expr, length=length, scalar=1.0, talib=False, offset=0)
    # Form the price ratio directly so a small positive factor survives a deep decline.
    # A zero numerator on a nonzero integer denominator had positive zero via 1 + ROC.
    integer_factor = (
        pl.when((close_expr == 0) & (lagged_close != 0))
        .then(0.0)
        .otherwise(close_expr.cast(pl.Float64) / lagged_close.cast(pl.Float64))
    )
    factor = (
        pl.when(integral_prices(close_expr))
        .then(integer_factor.cast(pl.dtype_of(legacy_factor), strict=False))
        .otherwise(legacy_factor)
    )
    multiplier = pl.when(vol_decreased).then(factor).otherwise(1.0).fill_null(1.0)
    nvi_expr = initial * multiplier.cum_prod()

    if offset != 0:
        nvi_expr = nvi_expr.shift(offset)

    return nvi_expr.alias(f"NVI_{length}")
