# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_HANGINGMAN Implementation
# =============================================================================
"""Candle Pattern: Hanging Man."""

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
    shadow_long_period = candle_avg_period(CandleSetting.ShadowLong)
    shadow_vs_period = candle_avg_period(CandleSetting.ShadowVeryShort)
    near_period = candle_avg_period(CandleSetting.Near)
    lookback = max(body_short_period, shadow_long_period, shadow_vs_period, near_period)
    lookback += 1
    start_idx = lookback
    if start_idx >= len(out):
        return

    arr_bs = ca._ranges[CandleSetting.BodyShort]
    arr_nr = ca._ranges[CandleSetting.Near]
    arr_sl = ca._ranges[CandleSetting.ShadowLong]
    arr_svs = ca._ranges[CandleSetting.ShadowVeryShort]
    body_lo = ca.body_low

    body_short_trail = start_idx - body_short_period
    shadow_long_trail = start_idx - shadow_long_period
    shadow_vs_trail = start_idx - shadow_vs_period
    near_trail = start_idx + (-1) - near_period
    body_short_total = candle_total(arr_bs[body_short_trail:start_idx])
    shadow_long_total = candle_total(arr_sl[shadow_long_trail:start_idx])
    shadow_vs_total = candle_total(arr_svs[shadow_vs_trail:start_idx])
    near_total = candle_total(arr_nr[near_trail : start_idx + (-1)])
    for i in range(start_idx, len(out)):
        if (
            ca.real_body[i] < candle_average(CandleSetting.BodyShort, body_short_total)
            and ca.lower_shadow[i] > candle_average(CandleSetting.ShadowLong, arr_sl[i])
            and ca.upper_shadow[i] < candle_average(CandleSetting.ShadowVeryShort, shadow_vs_total)
            and body_lo[i] >= ca.high[i - 1] - candle_average(CandleSetting.Near, near_total)
        ):
            out[i] = -100

        # Update trailing windows
        body_short_total += arr_bs[i] - arr_bs[body_short_trail]
        shadow_long_total += arr_sl[i] - arr_sl[shadow_long_trail]
        shadow_vs_total += arr_svs[i] - arr_svs[shadow_vs_trail]
        near_total += arr_nr[i + (-1)] - arr_nr[near_trail]
        body_short_trail += 1
        shadow_long_trail += 1
        shadow_vs_trail += 1
        near_trail += 1


def cdl_hangingman(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 100.0,
    offset: int = 0,
    talib: bool = True,
) -> PlExpr:
    """Polars: Candle Pattern - Hanging Man.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        scalar: Result multiplier. Default: 100.0
        offset: Shift result by N periods. Default: 0
        talib: Use TA-Lib when installed. Default: True

    Returns:
        pl.Expr: CDL_HANGINGMAN expression (-scalar / 0).
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_HANGINGMAN",
        "HANGINGMAN",
        scalar=scalar,
        offset=offset,
        talib=talib,
    )
