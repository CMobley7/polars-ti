# -*- coding: utf-8 -*-
# =============================================================================
# Polars VFI (Volume Flow Indicator) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._validate import v_expr


def vfi(
    close: IntoExpr,
    volume: IntoExpr,
    length: int = 130,
    coef: float = 0.2,
    vcoef: float = 2.5,
    mamode: str = "ema",
    offset: int = 0,
    *,
    high: IntoExpr | None = None,
    low: IntoExpr | None = None,
) -> PlExpr:
    """Polars: Volume Flow Indicator (VFI)

    Combines price movement with volume to show money flow.

    Args:
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        length: Period. Default: 130
        coef: Volatility threshold coefficient. Default: 0.2
        vcoef: Volume coefficient. Default: 2.5
        mamode: MA type for smoothing. Default: 'ema'
        offset: Shift result by N periods. Default: 0
        high: Optional high prices; supply together with low for HLC3.
        low: Optional low prices. Without both, close is the typical-price proxy.

    Raises:
        ValueError: If only one of high and low is supplied.

    Returns:
        pl.Expr: VFI expression
    """
    from polars_ti.ma import ma
    from polars_ti.overlap.ema import ema
    from polars_ti.overlap.hlc3 import hlc3

    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    if (high is None) != (low is None):
        raise ValueError("VFI requires both high and low, or neither")
    typical = close_expr
    if high is not None:
        high_expr, low_expr = v_expr(high), v_expr(low)
        if high_expr is None or low_expr is None:
            raise ValueError("VFI high and low must be column names or expressions")
        typical = hlc3(high_expr, low_expr, close_expr, talib=False)
    typical = pl.when(typical.is_finite() & (typical > 0)).then(typical).otherwise(None)
    logarithm = typical.log().diff()
    cutoff = coef * logarithm.rolling_std(window_size=30, ddof=0) * close_expr
    average = volume_expr.fill_nan(None).rolling_mean(window_size=length).shift(1)
    capped = pl.min_horizontal(volume_expr, vcoef * average)
    movement = typical.diff()
    valid = movement.is_finite() & cutoff.is_finite() & average.is_finite() & volume_expr.is_finite()
    flow = (
        pl.when(valid)
        .then(pl.when(movement > cutoff).then(capped).when(movement < -cutoff).then(-capped).otherwise(0.0))
        .otherwise(None)
    )
    denominator = pl.when(average != 0).then(average).otherwise(None)
    vfi_expr = flow.rolling_sum(window_size=length) / denominator

    raw_valid = vfi_expr.is_finite().fill_null(False)
    first_average = vfi_expr.rolling_mean(window_size=3)
    ready = first_average.is_finite().fill_null(False).cum_max()
    if isinstance(mamode, str) and mamode.lower() == "ema":
        # Seed once from the first complete raw window, even if a gap
        # interrupted the first few raw observations.
        first = ready & ~ready.shift(1).fill_null(False)
        seeded = pl.when(first).then(first_average).when(ready).then(vfi_expr).otherwise(None)
        smooth = ema(seeded, length=3, talib=False, presma=False)
    else:
        smooth = ma(name=mamode, source=vfi_expr, length=3, talib=False)
    vfi_expr = pl.when(ready & raw_valid).then(smooth).otherwise(None)

    if offset != 0:
        vfi_expr = vfi_expr.shift(offset)

    return vfi_expr.alias(f"VFI_{length}")
