from functools import partial

import numpy as np

# -*- coding: utf-8 -*-
# =============================================================================
# Polars ALMA Implementation (Shared FIR kernel)
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._fir import fir_series
from polars_ti.utils._price import c_window_result
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib_route


def alma(
    close: IntoExpr,
    length: int = 9,
    sigma: float = 6.0,
    dist_offset: float = 0.85,
    offset: int = 0,
    *,
    talib: bool | None = None,
) -> PlExpr:
    """Polars: Arnaud Legoux Moving Average (ALMA)

    Uses Gaussian distribution weighting for smoothing.
    Uses the shared FIR kernel with an accuracy-checked convolution path.

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Rolling window period. Default: 9
        sigma: Smoothing value. Default: 6.0
        dist_offset: Distribution offset (0=smooth, 1=responsive). Default: 0.85
        offset: Shift result by N periods. Default: 0
        talib: None uses TA-Lib, if installed, for lengths up to 100,000 with a
            sigma of at least 0.01 and a dist_offset from 0 to 1, and the native
            route otherwise. True raises an error for other settings, False is
            always native. Default: None

    Returns:
        pl.Expr: ALMA expression
    """
    length = v_pos_int(length, "length")
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    use_talib = v_talib_route(
        talib,
        length <= 100_000 and sigma >= 0.01 and 0 <= dist_offset <= 1,
        "length <= 100000, sigma >= 0.01 and 0 <= dist_offset <= 1, "
        f"got length={length}, sigma={sigma}, dist_offset={dist_offset}",
    )

    def compute(series: pl.Series) -> pl.Series:
        """Apply the filter once per batch, preserving missing-window semantics."""
        # Reject undersized batches before allocating length-sized weights;
        # an oversized requested window must not allocate proportional memory.
        if len(series) < length:
            return pl.Series([None] * len(series), dtype=pl.Float64)
        if use_talib:
            from talib import ALMA

            return c_window_result(partial(ALMA, sigma=sigma, offset=dist_offset), (series,), length)
        x = np.arange(length, dtype=np.float64)
        k = np.floor(dist_offset * (length - 1))
        weights = np.exp(-0.5 * ((sigma / length) * (x - k)) ** 2)
        weights /= weights.sum()
        return fir_series(series, weights)

    alma_expr = close_expr.map_batches(compute, return_dtype=pl.Float64)

    # Apply offset
    if offset != 0:
        alma_expr = alma_expr.shift(offset)

    return alma_expr.alias(f"ALMA_{length}_{sigma}_{dist_offset}")
