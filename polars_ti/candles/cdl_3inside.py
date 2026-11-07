# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_3INSIDE Implementation
# =============================================================================
"""Candle Pattern: Three Inside Up/Down."""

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
    body_short_period = candle_avg_period(CandleSetting.BodyShort)
    lookback = max(body_long_period, body_short_period) + 2
    start_idx = lookback
    if start_idx >= len(out):
        return

    arr_bl = ca._ranges[CandleSetting.BodyLong]
    arr_bs = ca._ranges[CandleSetting.BodyShort]
    body_hi = ca.body_high
    body_lo = ca.body_low

    body_long_trail = start_idx - 2 - body_long_period
    body_short_trail = start_idx - 1 - body_short_period
    body_long_total = candle_total(arr_bl[body_long_trail : start_idx - 2])
    body_short_total = candle_total(arr_bs[body_short_trail : start_idx - 1])
    for i in range(start_idx, len(out)):
        if (
            ca.real_body[i - 2] > candle_average(CandleSetting.BodyLong, body_long_total)
            and ca.real_body[i - 1] <= candle_average(CandleSetting.BodyShort, body_short_total)
            and body_hi[i - 1] < body_hi[i - 2]
            and body_lo[i - 1] > body_lo[i - 2]
            and (
                (ca.color[i - 2] == 1 and ca.color[i] == -1 and ca.close[i] < ca.open[i - 2])
                or (ca.color[i - 2] == -1 and ca.color[i] == 1 and ca.close[i] > ca.open[i - 2])
            )
        ):
            out[i] = -ca.color[i - 2] * 100

        body_long_total += arr_bl[i - 2] - arr_bl[body_long_trail]
        body_short_total += arr_bs[i - 1] - arr_bs[body_short_trail]
        body_long_trail += 1
        body_short_trail += 1


def cdl_3inside(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 100.0,
    offset: int = 0,
    talib: bool = True,
) -> PlExpr:
    """Polars: Candle Pattern - Three Inside Up/Down.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        scalar: Result multiplier. Default: 100.0
        offset: Shift result by N periods. Default: 0
        talib: Use TA-Lib when installed. Default: True

    Returns:
        pl.Expr: CDL_3INSIDE expression (+scalar / -scalar / 0).
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_3INSIDE",
        "3INSIDE",
        scalar=scalar,
        offset=offset,
        talib=talib,
    )
