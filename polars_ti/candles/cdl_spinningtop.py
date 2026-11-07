# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_SPINNINGTOP Implementation
# =============================================================================
"""Candle Pattern: Spinning Top."""

from typing import Any

import numpy as np

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.candles._cdl_math import (
    CandleArrays,
    CandleSetting,
    candle_average,
    candle_avg_period,
    candle_total,
    run_pattern,
)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    body_short_period = candle_avg_period(CandleSetting.BodyShort)
    lookback = body_short_period
    start_idx = lookback
    if start_idx >= len(out):
        return

    arr_bs = ca._ranges[CandleSetting.BodyShort]

    body_short_trail = start_idx - body_short_period
    body_short_total = candle_total(arr_bs[body_short_trail:start_idx])
    for i in range(start_idx, len(out)):
        if (
            ca.real_body[i] < candle_average(CandleSetting.BodyShort, body_short_total)
            and ca.upper_shadow[i] > ca.real_body[i]
            and ca.lower_shadow[i] > ca.real_body[i]
        ):
            out[i] = ca.color[i] * 100

        # Update trailing windows
        body_short_total += arr_bs[i] - arr_bs[body_short_trail]
        body_short_trail += 1


def cdl_spinningtop(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 100.0,
    offset: int = 0,
    talib: bool = True,
) -> PlExpr:
    """Polars: Candle Pattern - Spinning Top.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        scalar: Result multiplier. Default: 100.0
        offset: Shift result by N periods. Default: 0
        talib: Use TA-Lib when installed. Default: True

    Returns:
        pl.Expr: CDL_SPINNINGTOP expression (+scalar / -scalar / 0).
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_SPINNINGTOP",
        "SPINNINGTOP",
        scalar=scalar,
        offset=offset,
        talib=talib,
    )
