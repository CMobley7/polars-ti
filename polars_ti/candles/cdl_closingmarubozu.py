# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_CLOSINGMARUBOZU Implementation
# =============================================================================
"""Candle Pattern: Closing Marubozu."""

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
    body_long_period = candle_avg_period(CandleSetting.BodyLong)
    shadow_vs_period = candle_avg_period(CandleSetting.ShadowVeryShort)
    lookback = max(body_long_period, shadow_vs_period)
    start_idx = lookback
    if start_idx >= len(out):
        return

    arr_bl = ca._ranges[CandleSetting.BodyLong]
    arr_svs = ca._ranges[CandleSetting.ShadowVeryShort]

    body_long_trail = start_idx - body_long_period
    shadow_vs_trail = start_idx - shadow_vs_period
    body_long_total = candle_total(arr_bl[body_long_trail:start_idx])
    shadow_vs_total = candle_total(arr_svs[shadow_vs_trail:start_idx])
    for i in range(start_idx, len(out)):
        if ca.real_body[i] > candle_average(CandleSetting.BodyLong, body_long_total) and (
            (ca.color[i] == 1 and ca.upper_shadow[i] < candle_average(CandleSetting.ShadowVeryShort, shadow_vs_total))
            or (
                ca.color[i] == -1
                and ca.lower_shadow[i] < candle_average(CandleSetting.ShadowVeryShort, shadow_vs_total)
            )
        ):
            out[i] = ca.color[i] * 100

        # Update trailing windows
        body_long_total += arr_bl[i] - arr_bl[body_long_trail]
        shadow_vs_total += arr_svs[i] - arr_svs[shadow_vs_trail]
        body_long_trail += 1
        shadow_vs_trail += 1


def cdl_closingmarubozu(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 100.0,
    offset: int = 0,
    talib: bool = True,
) -> PlExpr:
    """Polars: Candle Pattern - Closing Marubozu.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        scalar: Result multiplier. Default: 100.0
        offset: Shift result by N periods. Default: 0
        talib: Use TA-Lib when installed. Default: True

    Returns:
        pl.Expr: CDL_CLOSINGMARUBOZU expression (+scalar / -scalar / 0).
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_CLOSINGMARUBOZU",
        "CLOSINGMARUBOZU",
        scalar=scalar,
        offset=offset,
        talib=talib,
    )
