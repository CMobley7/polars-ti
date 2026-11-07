# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_DOJISTAR Implementation
# =============================================================================
"""Candle Pattern: Doji Star."""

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
    body_doji_period = candle_avg_period(CandleSetting.BodyDoji)
    lookback = max(body_long_period, body_doji_period)
    lookback += 1
    start_idx = lookback
    if start_idx >= len(out):
        return

    arr_bd = ca._ranges[CandleSetting.BodyDoji]
    arr_bl = ca._ranges[CandleSetting.BodyLong]
    body_hi = ca.body_high
    body_lo = ca.body_low

    body_long_trail = start_idx + (-1) - body_long_period
    body_doji_trail = start_idx - body_doji_period
    body_long_total = candle_total(arr_bl[body_long_trail : start_idx + (-1)])
    body_doji_total = candle_total(arr_bd[body_doji_trail:start_idx])
    for i in range(start_idx, len(out)):
        if (
            ca.real_body[i - 1] > candle_average(CandleSetting.BodyLong, body_long_total)
            and ca.real_body[i] <= candle_average(CandleSetting.BodyDoji, body_doji_total)
            and (
                (ca.color[i - 1] == 1 and body_lo[i] > body_hi[i - 1])
                or (ca.color[i - 1] == -1 and body_hi[i] < body_lo[i - 1])
            )
        ):
            out[i] = -ca.color[i - 1] * 100

        # Update trailing windows
        body_long_total += arr_bl[i + (-1)] - arr_bl[body_long_trail]
        body_doji_total += arr_bd[i] - arr_bd[body_doji_trail]
        body_long_trail += 1
        body_doji_trail += 1


def cdl_dojistar(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 100.0,
    offset: int = 0,
    talib: bool = True,
) -> PlExpr:
    """Polars: Candle Pattern - Doji Star.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        scalar: Result multiplier. Default: 100.0
        offset: Shift result by N periods. Default: 0
        talib: Use TA-Lib when installed. Default: True

    Returns:
        pl.Expr: CDL_DOJISTAR expression (+scalar / -scalar / 0).
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_DOJISTAR",
        "DOJISTAR",
        scalar=scalar,
        offset=offset,
        talib=talib,
    )
