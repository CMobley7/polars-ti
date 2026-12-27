# -*- coding: utf-8 -*-
# =============================================================================
# Polars SMMA Implementation
# =============================================================================
import numpy as np
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.ma import ma
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr, v_talib


@njit(cache=True)
def _smma_numba(close: np.ndarray, length: int, initial: float) -> np.ndarray:
    """Numba-optimized SMMA calculation."""
    m = len(close)
    result = np.empty(m, dtype=np.float64)
    result[: length - 1] = np.nan
    result[length - 1] = initial

    for i in range(length, m):
        result[i] = ((length - 1) * result[i - 1] + close[i]) / length

    return result


def smma(
    close: IntoExpr,
    length: int = 7,
    mamode: str = "sma",
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: SMoothed Moving Average (SMMA)

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Rolling window period. Default: 7
        mamode: MA type for initial value. Default: "sma"
        talib: If True and TA-Lib installed, use TA-Lib. The start value of
            "vidya" is always native. A native "dema" starts with the mean of
            the first ``length`` prices. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: SMMA expression
    """
    from polars_ti.maps import Imports

    close_expr = v_expr(close)
    start_mode, start_talib = mamode, talib
    mode_name = mamode.lower() if isinstance(mamode, str) else None
    if mode_name == "vidya":
        # TA-Lib's VIDYA prints its first value one row after the start value needed here.
        start_talib = False
    elif mode_name == "dema" and not (Imports["talib"] and v_talib(talib)):
        # A native DEMA needs more prices than the start window has. The seed of its
        # averages, the mean, is the start value that the native EMA gives.
        start_mode, start_talib = "ema", False

    def compute_smma(s: pl.Series) -> pl.Series:
        arr = legacy_float_array(s)
        # Guard: indexing row length-1 of a length-n slice raises when n < length.
        if len(arr) < length:
            return pl.Series(np.full(len(arr), np.nan))
        # Get initial value from MA
        temp_df = pl.DataFrame({"c": arr[:length]})
        initial = temp_df.select(ma(start_mode, "c", length=length, talib=start_talib)).item(length - 1, 0)

        result = _smma_numba(arr, length, initial)
        if offset != 0:
            result = np.roll(result, offset)
            if offset > 0:
                result[:offset] = np.nan
            else:
                result[offset:] = np.nan
        return pl.Series(result)

    return close_expr.map_batches(compute_smma, return_dtype=pl.Float64).alias(f"SMMA_{length}")
