# -*- coding: utf-8 -*-
# =============================================================================
# Polars Donchian Channels Implementation (Native Polars + TA-Lib option)
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import c_window_result
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib_route


def donchian(
    high: IntoExpr,
    low: IntoExpr,
    lower_length: int = 20,
    upper_length: int = 20,
    offset: int = 0,
    *,
    talib: bool | None = None,
) -> pl.Expr:
    """Polars: Donchian Channels (DC)

    The TA-Lib route takes each band from MIN and MAX. The C DONCHIAN function
    has a single period and one shared start, so it cannot serve both lengths.

    Sources:
        https://www.tradingview.com/wiki/Donchian_Channels_(DC)

    Args:
        high: Column name or pl.Expr for 'high'
        low: Column name or pl.Expr for 'low'
        lower_length: Lower band rolling period. Default: 20
        upper_length: Upper band rolling period. Default: 20
        offset: Shift result by N periods. Default: 0
        talib: None uses TA-Lib, if installed, when both lengths are from 2 to
            100,000, and the native route otherwise. True raises an error for
            other lengths, False is always native. Default: None

    Returns:
        pl.Expr: Struct with DCL, DCM, DCU columns
    """
    lower_length = v_pos_int(lower_length, "lower_length")
    upper_length = v_pos_int(upper_length, "upper_length")
    high_expr = v_expr(high)
    low_expr = v_expr(low)

    if high_expr is None or low_expr is None:
        return None

    _props = f"_{lower_length}_{upper_length}"
    names = (f"DCL{_props}", f"DCM{_props}", f"DCU{_props}")

    if v_talib_route(
        talib,
        all(2 <= length <= 100_000 for length in (lower_length, upper_length)),
        f"lengths from 2 to 100000, got lower_length={lower_length}, upper_length={upper_length}",
    ):

        def compute_donchian_talib(struct: pl.Series) -> pl.Series:
            from talib import MAX, MIN

            frame = struct.struct.unnest()
            lower = c_window_result(MIN, (frame["low"],), lower_length)
            upper = c_window_result(MAX, (frame["high"],), upper_length)
            bands = (lower, (lower + upper) * 0.5, upper)
            return pl.DataFrame({name: band.shift(offset) for name, band in zip(names, bands)}).to_struct()

        return (
            pl.struct(high=high_expr, low=low_expr)
            .map_batches(compute_donchian_talib, return_dtype=pl.Struct(dict.fromkeys(names, pl.Float64)))
            .alias(f"DC{_props}")
        )

    # Calculate
    lower = low_expr.rolling_min(window_size=lower_length, min_samples=lower_length)
    upper = high_expr.rolling_max(window_size=upper_length, min_samples=upper_length)
    mid = (lower + upper) * 0.5

    if offset != 0:
        lower = lower.shift(offset)
        mid = mid.shift(offset)
        upper = upper.shift(offset)

    return pl.struct(
        [
            lower.alias(names[0]),
            mid.alias(names[1]),
            upper.alias(names[2]),
        ]
    ).alias(f"DC{_props}")
