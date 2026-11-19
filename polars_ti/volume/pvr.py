# -*- coding: utf-8 -*-
# =============================================================================
# Polars PVR (Price Volume Rank) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._movement import movement_integer
from polars_ti.utils._price import integral_prices
from polars_ti.utils._validate import v_expr


def _rank_bits(source: pl.Expr, drift: int) -> tuple[pl.Expr, pl.Expr]:
    eligible = integral_prices(source)
    wide = movement_integer(source, eligible)
    lagged = wide.shift(drift)
    legacy = source.diff(drift).fill_null(0)
    up = pl.when(eligible).then((wide >= lagged).fill_null(True)).otherwise(legacy >= 0)
    down = pl.when(eligible).then((wide < lagged).fill_null(False)).otherwise(legacy < 0)
    return up, down


def pvr(
    close: IntoExpr,
    volume: IntoExpr,
    drift: int = 1,
) -> PlExpr:
    """Polars: Price Volume Rank (PVR)

    Returns categorical rank 1-4 based on price and volume change directions.

    Args:
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        drift: Difference period. Default: 1

    Returns:
        pl.Expr: PVR expression (values 1-4)
    """
    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    # fill_null(0) on the leading diff so row 0 is a deterministic category 1
    # (both diffs 0 -> up/flat), matching the pandas baseline's .diff().fillna(0).
    close_up, close_down = _rank_bits(close_expr, drift)
    volume_up, volume_down = _rank_bits(volume_expr, drift)

    # PVR categories:
    # 1: close up, volume up
    # 2: close up, volume down
    # 3: close down, volume up
    # 4: close down, volume down
    pvr_expr = (
        pl.when(close_up & volume_up)
        .then(1)
        .when(close_up & volume_down)
        .then(2)
        .when(close_down & volume_up)
        .then(3)
        .when(close_down & volume_down)
        .then(4)
        .otherwise(None)
    )

    return pvr_expr.alias("PVR")
