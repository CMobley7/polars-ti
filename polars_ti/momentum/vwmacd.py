# -*- coding: utf-8 -*-
# =============================================================================
# Polars VWMACD Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._gap_restart import run_complete_spans
from polars_ti.utils._price import c_period, legacy_float_array
from polars_ti.utils._validate import v_expr, v_talib


def vwmacd(
    close: IntoExpr,
    volume: IntoExpr,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    offset: int = 0,
    *,
    talib: bool = True,
) -> list[PlExpr]:
    """Polars: Volume Weighted MACD (VWMACD)

    Volume Weighted MACD is a variation of the traditional MACD that
    incorporates volume into the calculation using Volume Weighted Moving
    Averages (VWMA) instead of EMAs.

    Sources:
        https://www.tradingview.com/script/NUs1Y5V7-Volume-Weighted-MACD/

    Calculation:
        FastVWMA = VWMA(close, volume, fast)
        SlowVWMA = VWMA(close, volume, slow)
        VWMACD = FastVWMA - SlowVWMA
        Signal = VWMA(VWMACD, volume, signal)
        Histogram = VWMACD - Signal

    A window without any volume has no weighted average, so its rows are missing.

    Args:
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        fast: Fast VWMA period. Default: 12
        slow: Slow VWMA period. Default: 26
        signal: Signal VWMA period. Default: 9
        offset: Shift result by N periods. Default: 0
        talib: If True and TA-Lib installed, uses TA-Lib's VWMA for both
            averages and the signal. Default: True

    Returns:
        list[pl.Expr]: [VWMACD, Histogram, Signal]
    """
    from polars_ti.maps import Imports
    from polars_ti.volume.vwma import vwma

    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    if slow < fast:
        fast, slow = slow, fast

    _props = f"_{fast}_{slow}_{signal}"

    fast_vwma = vwma(close_expr, volume_expr, length=fast, offset=0, talib=talib)
    slow_vwma = vwma(close_expr, volume_expr, length=slow, offset=0, talib=talib)

    # VWMACD = FastVWMA - SlowVWMA
    vwmacd_expr = fast_vwma - slow_vwma

    # Signal = VWMA(VWMACD, volume, signal)
    if Imports["talib"] and v_talib(talib) and signal > 1:

        def compute_signal(batch: pl.Series) -> pl.Series:
            from talib import VWMA

            period = c_period(signal, VWMA, 2)
            # The line is missing where nothing was traded. C would then stay
            # silent for good, so each complete stretch is averaged separately.
            return pl.Series(
                run_complete_spans(
                    (legacy_float_array(batch.struct.field("line")), legacy_float_array(batch.struct.field("volume"))),
                    period,
                    lambda arrays: (VWMA(*arrays, timeperiod=period),),
                )[0]
            )

        signal_expr = pl.struct(line=vwmacd_expr, volume=volume_expr).map_batches(
            compute_signal, return_dtype=pl.Float64
        )
    else:
        signal_expr = vwma(vwmacd_expr, volume_expr, length=signal, talib=False)

    # Histogram = VWMACD - Signal
    histogram_expr = vwmacd_expr - signal_expr

    if offset != 0:
        vwmacd_expr = vwmacd_expr.shift(offset)
        signal_expr = signal_expr.shift(offset)
        histogram_expr = histogram_expr.shift(offset)

    return [
        vwmacd_expr.alias(f"VWMACD{_props}"),
        histogram_expr.alias(f"VWMACDh{_props}"),
        signal_expr.alias(f"VWMACDs{_props}"),
    ]
