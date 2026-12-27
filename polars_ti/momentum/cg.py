import numpy as np

# -*- coding: utf-8 -*-
# =============================================================================
# Polars CG (Center of Gravity) Implementation
# =============================================================================
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils import v_pos_int
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._rolling import _rolling_linear, scaled_window_linear
from polars_ti.utils._validate import v_expr


@njit(cache=True)
def nb_cg(close: np.ndarray, length: int) -> np.ndarray:
    """Compute center of gravity from compensated linear weighted sums.

    The newest value has weight 1 and the oldest has weight length. The weighted
    sum is added up with these weights, because deriving it from the reversed one
    loses the last digits when the terms nearly cancel.
    """
    total, weighted, _ = _rolling_linear(close, length, False, False)
    result = np.full(len(close), np.nan)
    for i in range(length - 1, len(close)):
        if not np.isfinite(total[i]) or not np.isfinite(weighted[i]):
            normalized_total, normalized_weighted, scale = scaled_window_linear(close, i - length + 1, i + 1, False)
            if abs(normalized_total) > 1e-10 / scale:
                result[i] = -normalized_weighted / normalized_total
        elif abs(total[i]) > 1e-10:
            result[i] = -weighted[i] / total[i]
    return result


def cg(
    close: IntoExpr,
    length: int = 10,
    offset: int = 0,
) -> PlExpr:
    """Polars: Center of Gravity (CG)

    The Center of Gravity Indicator by John Ehlers attempts to identify
    turning points while exhibiting zero lag and smoothing.

    Formula: CG = -sum(close * weight) / sum(close), where the weight counts the
    candles back from the newest one: 1 for the newest, length for the oldest.

    Sources:
        John F. Ehlers, "The CG Oscillator"

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Period. Default: 10
        offset: Shift result. Default: 0

    Returns:
        pl.Expr: CG expression
    """
    close_expr = v_expr(close)
    _length = v_pos_int(length, "length")
    _offset = offset

    def compute_cg(s: pl.Series) -> pl.Series:
        arr = legacy_float_array(s)
        result = nb_cg(arr, _length)

        if _offset != 0:
            result = np.roll(result, _offset)
            if _offset > 0:
                result[:_offset] = np.nan
            else:
                result[_offset:] = np.nan

        return pl.Series(result)

    return close_expr.map_batches(compute_cg, return_dtype=pl.Float64).alias(f"CG_{length}")
