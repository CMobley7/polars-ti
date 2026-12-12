import numpy as np

# -*- coding: utf-8 -*-
# =============================================================================
# Polars Implementation
# =============================================================================
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils import v_pos_int
from polars_ti.utils._prefix import FloatArray
from polars_ti.utils._rolling import rolling_extreme
from polars_ti.utils._validate import v_expr


@njit(cache=True)
def nb_schaff_tc(xmacd: FloatArray, tclength: int, factor: float) -> tuple[FloatArray, FloatArray]:
    """Numba-accelerated Schaff Trend Cycle calculation.

    Args:
        xmacd: MACD values
        tclength: Lookback period for stochastic
        factor: Smoothing factor

    Returns:
        tuple: (pff, pf) arrays
    """
    first = _stochastic_smooth(xmacd, tclength, factor)
    return _stochastic_smooth(first, tclength, factor), first


@njit(cache=True)
def _stochastic_smooth(source: FloatArray, length: int, factor: float) -> FloatArray:
    """Smooth complete-window stochastic fractions, holding through flat ranges."""
    result = np.full(len(source), np.nan)
    lowest = rolling_extreme(source, length, False, length)[0]
    highest = rolling_extreme(source, length, True, length)[0]
    fraction = 0.0
    previous = np.nan
    for index in range(len(source)):
        span = highest[index] - lowest[index]
        if not np.isfinite(span) or not np.isfinite(source[index]):
            continue
        if span > 0.0:
            fraction = 100.0 * (source[index] - lowest[index]) / span
        previous = fraction if np.isnan(previous) else previous + factor * (fraction - previous)
        result[index] = previous
    return result


def stc(
    close: IntoExpr = "close",
    tclength: int = 10,
    fast: int = 12,
    slow: int = 26,
    factor: float = 0.5,
    offset: int = 0,
    *,
    talib: bool = True,
) -> PlExpr:
    """Polars: Schaff Trend Cycle (STC)

    The Schaff Trend Cycle is an evolution of MACD incorporating
    two cascaded stochastic calculations with additional smoothing.

    Sources:
        https://www.prorealcode.com/prorealtime-indicators/schaff-trend-cycle2/

    Args:
        close (IntoExpr): Column name or expression for 'close'. Default: "close"
        tclength (int): SchaffTC Signal-Line length. Default: 10
        fast (int): The short EMA period. Default: 12
        slow (int): The long EMA period. Default: 26
        factor (float): Smoothing factor. Default: 0.5
        offset (int): How many periods to offset the result. Default: 0
        talib (bool): If True and TA-Lib installed, uses TA-Lib for fast and
            slow EMAs. Default: True

    Returns:
        pl.Expr: Struct expression with STC, STCmacd, STCstoch columns
    """
    from polars_ti.overlap.ema import ema

    close_expr = v_expr(close)
    if close_expr is None:
        return None
    tclength = v_pos_int(tclength, "tclength")
    fast = v_pos_int(fast, "fast")
    slow = v_pos_int(slow, "slow")

    if slow < fast:
        fast, slow = slow, fast

    _props = f"_{tclength}_{fast}_{slow}_{factor}"

    # Calculate MACD (fast EMA - slow EMA)
    fast_ema = ema(close_expr, length=fast, talib=talib)
    slow_ema = ema(close_expr, length=slow, talib=talib)
    ready = close_expr.is_finite().fill_null(False).cast(pl.Int64).cum_sum() >= slow
    xmacd = pl.when(ready).then(fast_ema - slow_ema).otherwise(None)

    def compute_stc(s: pl.Series) -> pl.Series:
        """Compute STC using Numba kernel."""
        macd_arr = s.to_numpy().astype(np.float64)
        pff, pf = nb_schaff_tc(macd_arr, tclength, factor)

        if offset != 0:
            pff = np.roll(pff, offset)
            pf = np.roll(pf, offset)
            macd_arr = np.roll(macd_arr, offset)
            if offset > 0:
                pff[:offset] = np.nan
                pf[:offset] = np.nan
                macd_arr[:offset] = np.nan
            else:
                pff[offset:] = np.nan
                pf[offset:] = np.nan
                macd_arr[offset:] = np.nan

        return pl.DataFrame(
            {
                f"STC{_props}": pff,
                f"STCmacd{_props}": macd_arr,
                f"STCstoch{_props}": pf,
            }
        ).to_struct(f"STC{_props}")

    return_dtype = pl.Struct(
        [
            pl.Field(f"STC{_props}", pl.Float64),
            pl.Field(f"STCmacd{_props}", pl.Float64),
            pl.Field(f"STCstoch{_props}", pl.Float64),
        ]
    )

    return xmacd.map_batches(compute_stc, return_dtype=return_dtype).alias(f"STC{_props}")
