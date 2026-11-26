# -*- coding: utf-8 -*-
# =============================================================================
# Polars KAMA Implementation
# =============================================================================
import numpy as np
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils._gap_restart import (
    GapPolicy,
    restart_length,
    restart_length_token,
    restart_requested,
    run_finite_spans,
)
from polars_ti.utils._prefix import FloatArray, run_after_prefix
from polars_ti.utils._price import c_period, legacy_float_array
from polars_ti.utils._rolling import rolling_sum
from polars_ti.utils._talib_lookback import c_unstable_bars
from polars_ti.utils._validate import v_expr


@njit(cache=True)
def _kama_numba(close_arr: FloatArray, length: int, fast: int, slow: int) -> FloatArray:
    """Numba-optimized KAMA calculation."""
    m = len(close_arr)
    result = np.full(m, np.nan, dtype=np.float64)

    # Guard short input before writing the seed at index length-1
    # (an unchecked @njit OOB write here corrupts the heap -> SIGABRT).
    if m < length:
        return result

    fr = 2.0 / (fast + 1)
    sr = 2.0 / (slow + 1)

    # Initial value - SMA of first `length` values
    result[length - 1] = np.mean(close_arr[:length])

    differences = np.empty(m)
    differences[0] = np.nan
    differences[1:] = np.abs(close_arr[1:] - close_arr[:-1])
    volatility_sum = rolling_sum(differences, length)
    for i in range(length, m):
        # Change in price
        change = abs(close_arr[i] - close_arr[i - length])

        # Volatility (sum of absolute differences)
        volatility = volatility_sum[i]

        # Efficiency Ratio
        if volatility > 1e-10:
            er = change / volatility
        else:
            er = 0.0

        # Smoothing Constant
        sc = (er * (fr - sr) + sr) ** 2

        # KAMA value
        result[i] = sc * close_arr[i] + (1 - sc) * result[i - 1]

    return result


def _shifted_kama(result: FloatArray, offset: int) -> pl.Series:
    if offset != 0:
        result = np.roll(result, offset)
        if offset > 0:
            result[:offset] = np.nan
        else:
            result[offset:] = np.nan
    return pl.Series(result)


def _restart_kama(close: pl.Expr, length: int, fast: int, slow: int, use_talib: bool, offset: int) -> pl.Expr:
    def compute(batch: pl.Series) -> pl.Series:
        values = batch.to_numpy().astype(np.float64)
        if use_talib:
            from talib import KAMA

            minimum = (1 if length == 1 else length + 1) + c_unstable_bars("KAMA", length)
            result = run_finite_spans(values, minimum, lambda span: KAMA(span, timeperiod=length))
        else:
            result = run_finite_spans(values, length, lambda span: _kama_numba(span, length, fast, slow))
        return _shifted_kama(result, offset)

    return close.map_batches(compute, return_dtype=pl.Float64, is_elementwise=False)


def kama(
    close: IntoExpr,
    length: int = 10,
    fast: int = 2,
    slow: int = 30,
    talib: bool = True,
    offset: int = 0,
    *,
    gap_policy: GapPolicy = "legacy",
) -> PlExpr:
    """Polars: Kaufman's Adaptive Moving Average (KAMA)

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Er period. Default: 10
        fast: Fast MA period. Default: 2
        slow: Slow MA period. Default: 30
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0
        gap_policy: Use historical behavior with "legacy" or start a new
            finite run after each null, NaN or infinity with "restart".
            Default: "legacy"

    Returns:
        pl.Expr: Float64 KAMA expression. Restart names end in _gaprestart.

    Raises:
        TypeError: If gap_policy is not a string.
        ValueError: If gap_policy is unsupported or the restart length is invalid.
    """
    restart = restart_requested(gap_policy)
    close_expr = v_expr(close)

    # TA-Lib's KAMA hardwires fast=2/slow=30 and ignores the fast/slow args.
    use_talib = Imports["talib"] and talib and fast == 2 and slow == 30
    if restart:
        period = restart_length(length)
        # KAMA also accepts period one, which has zero nominal lookback.
        if use_talib and period != 1:
            from talib import KAMA

            period = c_period(period, KAMA, 1)
        period_token = restart_length_token(period)
        return _restart_kama(close_expr, period, fast, slow, use_talib, offset).alias(
            f"KAMA_{period_token}_{fast}_{slow}_gaprestart"
        )

    if use_talib:

        def compute_kama(s: pl.Series) -> pl.Series:
            from talib import KAMA

            arr = legacy_float_array(s)
            return _shifted_kama(KAMA(arr, timeperiod=length), offset)

    else:

        def compute_kama(s: pl.Series) -> pl.Series:
            arr = legacy_float_array(s)
            result = run_after_prefix((arr,), lambda arrays: (_kama_numba(arrays[0], length, fast, slow),))[0]
            return _shifted_kama(result, offset)

    return close_expr.map_batches(compute_kama, return_dtype=pl.Float64).alias(f"KAMA_{length}_{fast}_{slow}")
