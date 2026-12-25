# -*- coding: utf-8 -*-
# =============================================================================
# Polars HMA Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.overlap.wma import nb_wma
from polars_ti.utils._gap_restart import c_span_result
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib_route


def hma(
    close: IntoExpr,
    length: int = 10,
    offset: int = 0,
    *,
    talib: bool | None = None,
) -> PlExpr:
    """Polars: Hull Moving Average (HMA)

    HMA = WMA(2*WMA(half) - WMA(full), sqrt(length))

    Sources:
        https://alanhull.com/hull-moving-average

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Rolling window period. Default: 10
        offset: Shift result by N periods. Default: 0
        talib: None uses TA-Lib, if installed, for lengths up to 100,000 and
            the native route otherwise. True raises an error for longer ones,
            False is always native. TA-Lib's running sums keep the rounding
            error of an extreme earlier price. Averages inside other indicators
            are always native. Default: None

    Returns:
        pl.Expr: HMA expression
    """
    length = v_pos_int(length, "length", minimum=2)
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    half_length = int(length / 2)
    sqrt_length = int(length**0.5)
    _length = length
    use_talib = v_talib_route(talib, length <= 100_000, f"length <= 100000, got {length}")

    def compute_hma(s: pl.Series) -> pl.Series:
        if use_talib:
            from talib import HMA

            return c_span_result(HMA, s, _length)
        arr = legacy_float_array(s)
        # Reuse nb_wma from wma.py (no duplicate kernels!)
        wmaf = nb_wma(arr, half_length, True, True)
        wmas = nb_wma(arr, _length, True, True)
        intermediate = 2.0 * wmaf - wmas
        result = nb_wma(intermediate, sqrt_length, True, True)
        return pl.Series(result)

    result = close_expr.map_batches(compute_hma, return_dtype=pl.Float64)

    if offset != 0:
        result = result.shift(offset)

    return result.alias(f"HMA_{length}")
