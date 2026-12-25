# -*- coding: utf-8 -*-
# =============================================================================
# Polars CTI (Correlation Trend Indicator) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._gap_restart import c_span_result
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib_route


def cti(
    close: IntoExpr,
    length: int = 12,
    offset: int = 0,
    *,
    talib: bool | None = None,
) -> PlExpr:
    """Polars: Correlation Trend Indicator (CTI)

    Oscillator by John Ehler. Measures how closely prices follow a trend line.
    Values range from -1 to 1 (+1 = perfect uptrend, -1 = perfect downtrend).
    Constant prices give 0; windows with a missing price are missing.
    The native route is linreg(close, r=True).

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Period. Default: 12
        offset: Shift result. Default: 0
        talib: None uses TA-Lib, if installed, for lengths up to 100,000 and
            the native route otherwise. True raises an error for longer ones,
            False is always native. Default: None

    Returns:
        pl.Expr: CTI expression
    """
    from polars_ti.overlap.linreg import linreg

    length = v_pos_int(length, "length", minimum=2)
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    if v_talib_route(talib, length <= 100_000, f"length <= 100000, got {length}"):

        def compute_cti_talib(series: pl.Series) -> pl.Series:
            from talib import CTI

            return c_span_result(CTI, series, length)

        cti_expr = close_expr.map_batches(compute_cti_talib, return_dtype=pl.Float64)
    else:
        # CTI = linreg correlation coefficient (r=True)
        cti_expr = linreg(close_expr, length=length, r=True)

    if offset != 0:
        cti_expr = cti_expr.shift(offset)

    return cti_expr.alias(f"CTI_{length}")
