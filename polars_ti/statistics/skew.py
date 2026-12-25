import numpy as np

# -*- coding: utf-8 -*-
# =============================================================================
# Polars SKEW Implementation (Numba @njit kernel)
# =============================================================================
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr
from polars_ti.utils._gap_restart import c_span_result
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._rolling import needs_scaling, rolling_extreme, rolling_moments, scaled_window_moments
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib_route


@njit(cache=True)
def nb_skew(close: np.ndarray, length: int) -> np.ndarray:
    """Compute bias-corrected Fisher-Pearson sample skewness; constant windows remain undefined."""
    _, second, third, fourth = rolling_moments(close, length, 3)
    result = np.full(len(close), np.nan)
    magnitude = rolling_extreme(np.abs(close), length, True)[0]
    for i in range(length - 1, len(close)):
        if needs_scaling(magnitude[i]):
            _, normalized2, normalized3, normalized4, _, last = scaled_window_moments(close, i - length + 1, i + 1)
            if length > 2 and normalized2 > 0:
                result[i] = np.sqrt(length * (length - 1.0)) / (length - 2.0) * normalized3 / normalized2**1.5
            continue
        if length > 2 and second[i] > 0:
            result[i] = np.sqrt(length * (length - 1.0)) / (length - 2.0) * third[i] / second[i] ** 1.5
    return result


def skew(
    close: IntoExpr,
    length: int = 30,
    offset: int = 0,
    *,
    talib: bool | None = None,
) -> pl.Expr:
    """Polars: Rolling Skew

    Calculates Fisher's skewness over a rolling period.
    The native route is a Numba kernel.

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Rolling window period. Default: 30
        offset: Shift result by N periods. Default: 0
        talib: None uses TA-Lib, if installed, for lengths from 3 to 100,000 and
            the native route otherwise. True raises an error for other lengths,
            False is always native. Constant prices give 0 with TA-Lib and NaN
            natively. Default: None

    Returns:
        pl.Expr: Skew expression
    """
    length = v_pos_int(length, "length")
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    _length = length
    use_talib = v_talib_route(talib, 3 <= length <= 100_000, f"3 <= length <= 100000, got {length}")

    def compute_skew(s: pl.Series) -> pl.Series:
        """Compute skew with TA-Lib or the Numba kernel."""
        if use_talib:
            from talib import SKEW

            return c_span_result(SKEW, s, _length)
        arr = legacy_float_array(s)
        result = nb_skew(arr, _length)
        return pl.Series(result)

    result = close_expr.map_batches(compute_skew, return_dtype=pl.Float64)

    if offset != 0:
        result = result.shift(offset)

    return result.alias(f"SKEW_{length}")
