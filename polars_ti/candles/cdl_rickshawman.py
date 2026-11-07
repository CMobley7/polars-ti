# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_RICKSHAWMAN Implementation
# =============================================================================
"""Candle Pattern: Rickshaw Man."""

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
    shadow_long_period = candle_avg_period(CandleSetting.ShadowLong)
    near_period = candle_avg_period(CandleSetting.Near)
    lookback = max(body_doji_period, shadow_long_period, near_period)
    start_idx = lookback
    if start_idx >= len(out):
        return

    arr_bd = ca._ranges[CandleSetting.BodyDoji]
    arr_nr = ca._ranges[CandleSetting.Near]
    arr_sl = ca._ranges[CandleSetting.ShadowLong]
    body_hi = ca.body_high
    body_lo = ca.body_low

    body_doji_trail = start_idx - body_doji_period
    shadow_long_trail = start_idx - shadow_long_period
    near_trail = start_idx - near_period
    body_doji_total = candle_total(arr_bd[body_doji_trail:start_idx])
    shadow_long_total = candle_total(arr_sl[shadow_long_trail:start_idx])
    near_total = candle_total(arr_nr[near_trail:start_idx])
    for i in range(start_idx, len(out)):
        if (
            ca.real_body[i] <= candle_average(CandleSetting.BodyDoji, body_doji_total)
            and ca.lower_shadow[i] > candle_average(CandleSetting.ShadowLong, arr_sl[i])
            and ca.upper_shadow[i] > candle_average(CandleSetting.ShadowLong, arr_sl[i])
            and (body_lo[i] <= ca.low[i] + ca.hl_range[i] / 2.0 + candle_average(CandleSetting.Near, near_total))
            and (body_hi[i] >= ca.low[i] + ca.hl_range[i] / 2.0 - candle_average(CandleSetting.Near, near_total))
        ):
            out[i] = 100

        # Update trailing windows
        body_doji_total += arr_bd[i] - arr_bd[body_doji_trail]
        shadow_long_total += arr_sl[i] - arr_sl[shadow_long_trail]
        near_total += arr_nr[i] - arr_nr[near_trail]
        body_doji_trail += 1
        shadow_long_trail += 1
        near_trail += 1


def cdl_rickshawman(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 100.0,
    offset: int = 0,
    talib: bool = True,
) -> PlExpr:
    """Polars: Candle Pattern - Rickshaw Man.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        scalar: Result multiplier. Default: 100.0
        offset: Shift result by N periods. Default: 0
        talib: Use TA-Lib when installed. Default: True

    Returns:
        pl.Expr: CDL_RICKSHAWMAN expression (+scalar / 0).
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_RICKSHAWMAN",
        "RICKSHAWMAN",
        scalar=scalar,
        offset=offset,
        talib=talib,
    )
