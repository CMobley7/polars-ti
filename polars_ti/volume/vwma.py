# -*- coding: utf-8 -*-
# =============================================================================
# Polars VWMA Implementation (Composition: pl_sma)
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.utils._price import c_price_array, legacy_float_array
from polars_ti.utils._validate import v_expr, v_talib


def vwma(
    close: IntoExpr,
    volume: IntoExpr,
    length: int = 10,
    offset: int = 0,
    *,
    talib: bool = True,
) -> pl.Expr:
    """Polars: Volume Weighted Moving Average (VWMA)

    Formula: VWMA = SMA(Close * Volume, n) / SMA(Volume, n)

    Note: Since SMA = SUM/n, the n's cancel out giving VWMA = SUM(pv)/SUM(v)

    A window without any volume has no weighted average, so its row is missing.

    Sources:
        https://www.motivewave.com/studies/volume_weighted_moving_average.htm

    Args:
        close: Column name or pl.Expr for 'close'
        volume: Column name or pl.Expr for 'volume'
        length: Rolling window period. Default: 10
        offset: Shift result by N periods. Default: 0
        talib: If True and TA-Lib installed, uses TA-Lib's VWMA for windows
            longer than one row. Default: True

    Returns:
        pl.Expr: VWMA expression
    """
    from polars_ti.maps import Imports
    from polars_ti.overlap.sma import sma

    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    # For one row C returns the price even when nothing was traded.
    if Imports["talib"] and v_talib(talib) and length > 1:

        def compute_vwma(batch: pl.Series) -> pl.Series:
            from talib import VWMA

            prices, volumes = (legacy_float_array(batch.struct.field(name)) for name in ("close", "volume"))
            return pl.Series(c_price_array(VWMA, (prices, volumes), timeperiod=length))

        result = pl.struct(close=close_expr, volume=volume_expr).map_batches(compute_vwma, return_dtype=pl.Float64)
    else:
        # VWMA = SMA(close * volume) / SMA(volume) - matches Pandas exactly
        pv = close_expr * volume_expr
        result = sma(pv, length=length, talib=False) / sma(volume_expr, length=length, talib=False)

    if offset != 0:
        result = result.shift(offset)

    return result.alias(f"VWMA_{length}")
