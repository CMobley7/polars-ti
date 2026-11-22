from numba import njit

# -*- coding: utf-8 -*-
from numpy import empty, float64, isnan

from polars_ti.utils._rolling import rolling_extreme


@njit(cache=True)
def nb_trama(close, tc):
    """Numba-optimized TRAMA calculation loop.

    Args:
        close: Array of closing prices
        tc: Array of trend coefficient values (squared SMA of trend signal)

    Returns:
        Array of TRAMA values
    """
    n = len(close)
    result = empty(n, dtype=float64)
    result[0] = close[0]

    for i in range(1, n):
        curr_tc = tc[i] if not isnan(tc[i]) else 0.0
        result[i] = result[i - 1] + curr_tc * (close[i] - result[i - 1])

    return result


# =============================================================================
# Polars TRAMA Implementation (reuses nb_trama kernel)
# =============================================================================
import numpy as np
import polars as pl
from numba import njit as _njit_trama

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr


@_njit_trama(cache=True)
def _nb_rolling_max(arr, window):
    """Return full-window extrema with uniform NaN propagation."""
    return rolling_extreme(arr, window, True)[0]


@_njit_trama(cache=True)
def _nb_rolling_min(arr, window):
    """Return full-window extrema with uniform NaN propagation."""
    return rolling_extreme(arr, window, False)[0]


def trama(
    close: IntoExpr,
    length: int = 10,
    mamode: str = "sma",
    offset: int = 0,
) -> PlExpr:
    """Polars: Trend Regulated Adaptive Moving Average (TRAMA)

    Adaptive MA that adjusts smoothing based on trend detection.

    Args:
        close: Column name or pl.Expr for input values
        length: Period. Default: 10
        mamode: MA type used to smooth the trend signal. Default: 'sma'
        offset: Shift result. Default: 0

    Returns:
        pl.Expr: TRAMA expression
    """
    from polars_ti.ma import ma

    close_expr = v_expr(close)
    _mamode = (mamode or "sma").lower()

    def _compute(s: pl.Series) -> pl.Series:
        arr = legacy_float_array(s)
        n = len(arr)

        # Rolling highest/lowest using Numba
        highest = _nb_rolling_max(arr, length)
        lowest = _nb_rolling_min(arr, length)

        # Detect new highs (diff > 0) and new lows (diff < 0)
        hh = np.zeros(n)
        ll = np.zeros(n)
        for i in range(1, n):
            if not np.isnan(highest[i]) and not np.isnan(highest[i - 1]):
                hh[i] = 1.0 if (highest[i] - highest[i - 1]) > 0 else 0.0
            if not np.isnan(lowest[i]) and not np.isnan(lowest[i - 1]):
                ll[i] = 1.0 if (lowest[i] - lowest[i - 1]) < 0 else 0.0

        # Trend signal: 1 if either new high or new low
        trend_signal = np.where((hh > 0) | (ll > 0), 1.0, 0.0)

        # Trend coefficient: squared moving average of the trend signal.
        # Route through the shared ``ma`` dispatcher so ``mamode`` is honoured;
        # with the default "sma" this is byte-identical to the prior rolling mean.
        smoothed = (
            pl.DataFrame({"_ts": trend_signal})
            .select(ma(_mamode, pl.col("_ts"), length=length, talib=False))
            .to_series()
            .to_numpy()
        )
        tc = smoothed**2

        trama_arr = nb_trama(arr, tc)
        return pl.Series(values=trama_arr, name=s.name)

    result = close_expr.map_batches(_compute, return_dtype=pl.Float64)

    if offset != 0:
        result = result.shift(offset)

    return result.alias(f"TRAMA_{length}")
