# -*- coding: utf-8 -*-
# =============================================================================
# Polars KDJ Implementation
# =============================================================================
import numpy as np
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr
from polars_ti.utils._core import nb_non_zero_range
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._rolling import rolling_extreme
from polars_ti.utils._validate import v_expr


@njit(cache=True)
def _nb_rma(x: np.ndarray, n: int) -> np.ndarray:
    """RMA matching OLD pandas-ta ``rma_pandas``.

    OLD: ``series.ewm(alpha=1/length, min_periods=length).mean()`` — i.e. an
    *adjusted* EWM (``adjust=True``, the pandas default), NOT the recursive
    ``adjust=False`` form. Output is null until ``length`` valid observations
    have been seen. We reproduce it with a running weighted numerator/denominator
    (``ignore_na=False`` ages the weights across internal NaNs).
    """
    m = len(x)
    result = np.full(m, np.nan, dtype=np.float64)
    alpha = 1.0 / n
    decay = 1.0 - alpha

    num = 0.0
    den = 0.0
    count = 0
    for i in range(m):
        if np.isnan(x[i]):
            # ignore_na=False: weights still age through a missing observation.
            num *= decay
            den *= decay
            continue
        num = num * decay + x[i]
        den = den * decay + 1.0
        count += 1
        if count >= n:
            result[i] = num / den
    return result


def kdj(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    length: int = 9,
    signal: int = 3,
    offset: int = 0,
) -> list[pl.Expr]:
    """Polars: KDJ

    The KDJ indicator is a derived form of the Slow Stochastic with an
    extra J line (divergence of %D from %K). J can go beyond [0, 100].
    An exactly zero trailing high–low range uses Float64 machine epsilon,
    yielding fast %K of zero when the close equals the flat price. Every
    nonzero range keeps its original value, including sub-epsilon ranges.

    Sources:
        https://www.prorealcode.com/prorealtime-indicators/kdj/
        https://docs.anychart.com/Stock_Charts/Technical_Indicators/Mathematical_Description#kdj

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        length: Stochastic lookback. Default: 9
        signal: Smoothing period. Default: 3
        offset: Shift result. Default: 0

    Returns:
        list[pl.Expr]: [K, D, J] expressions
    """
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    _length = length
    _signal = signal

    def compute(s: pl.Series) -> pl.Series:
        df = s.struct.unnest()
        h_arr = legacy_float_array(df["high"])
        l_arr = legacy_float_array(df["low"])
        c_arr = legacy_float_array(df["close"])
        n = len(h_arr)

        # Rolling max/min with window = _length
        highest_high = rolling_extreme(h_arr, _length, True)[0]
        lowest_low = rolling_extreme(l_arr, _length, False)[0]

        # A later flat window must leave earlier fast %K values unchanged.
        denom = nb_non_zero_range(highest_high, lowest_low)
        fastk = 100.0 * (c_arr - lowest_low) / denom

        # Smooth with RMA
        k_arr = _nb_rma(fastk, _signal)
        d_arr = _nb_rma(k_arr, _signal)
        j_arr = 3.0 * k_arr - 2.0 * d_arr

        return pl.Series([{"K": float(kv), "D": float(dv), "J": float(jv)} for kv, dv, jv in zip(k_arr, d_arr, j_arr)])

    struct_expr = pl.struct(high=high_expr, low=low_expr, close=close_expr)
    result = struct_expr.map_batches(
        compute,
        return_dtype=pl.Struct({"K": pl.Float64, "D": pl.Float64, "J": pl.Float64}),
    )

    _props = f"_{length}_{signal}"
    k_expr = result.struct.field("K")
    d_expr = result.struct.field("D")
    j_expr = result.struct.field("J")

    if offset != 0:
        k_expr = k_expr.shift(offset)
        d_expr = d_expr.shift(offset)
        j_expr = j_expr.shift(offset)

    return [
        k_expr.alias(f"K{_props}"),
        d_expr.alias(f"D{_props}"),
        j_expr.alias(f"J{_props}"),
    ]
