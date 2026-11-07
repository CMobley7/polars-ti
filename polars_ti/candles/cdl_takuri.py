# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_TAKURI Implementation
# =============================================================================
"""Candle Pattern: Takuri (Dragonfly Doji with very long lower shadow)."""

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
    body_doji_period = candle_avg_period(CandleSetting.BodyDoji)
    shadow_vs_period = candle_avg_period(CandleSetting.ShadowVeryShort)
    shadow_vl_period = candle_avg_period(CandleSetting.ShadowVeryLong)
    lookback = max(body_doji_period, shadow_vs_period, shadow_vl_period)
    start_idx = lookback
    if start_idx >= len(out):
        return

    arr_bd = ca._ranges[CandleSetting.BodyDoji]
    arr_svl = ca._ranges[CandleSetting.ShadowVeryLong]
    arr_svs = ca._ranges[CandleSetting.ShadowVeryShort]

    body_doji_trail = start_idx - body_doji_period
    shadow_vs_trail = start_idx - shadow_vs_period
    shadow_vl_trail = start_idx - shadow_vl_period
    body_doji_total = candle_total(arr_bd[body_doji_trail:start_idx])
    shadow_vs_total = candle_total(arr_svs[shadow_vs_trail:start_idx])
    shadow_vl_total = candle_total(arr_svl[shadow_vl_trail:start_idx])
    for i in range(start_idx, len(out)):
        if (
            ca.real_body[i] <= candle_average(CandleSetting.BodyDoji, body_doji_total)
            and ca.upper_shadow[i] < candle_average(CandleSetting.ShadowVeryShort, shadow_vs_total)
            and ca.lower_shadow[i] > candle_average(CandleSetting.ShadowVeryLong, arr_svl[i])
        ):
            out[i] = 100

        # Update trailing windows
        body_doji_total += arr_bd[i] - arr_bd[body_doji_trail]
        shadow_vs_total += arr_svs[i] - arr_svs[shadow_vs_trail]
        shadow_vl_total += arr_svl[i] - arr_svl[shadow_vl_trail]
        body_doji_trail += 1
        shadow_vs_trail += 1
        shadow_vl_trail += 1


def cdl_takuri(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 100.0,
    offset: int = 0,
    talib: bool = True,
) -> PlExpr:
    """Polars: Candle Pattern - Takuri.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        scalar: Result multiplier. Default: 100.0
        offset: Shift result by N periods. Default: 0
        talib: Use TA-Lib when installed. Default: True

    Returns:
        pl.Expr: CDL_TAKURI expression (+scalar / 0).
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_TAKURI",
        "TAKURI",
        scalar=scalar,
        offset=offset,
        talib=talib,
    )
