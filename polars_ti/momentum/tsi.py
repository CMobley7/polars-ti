# -*- coding: utf-8 -*-
# =============================================================================
# Polars TSI (True Strength Index) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._integer_momentum import movement_average, price_changes, scaled_share
from polars_ti.utils._validate import v_expr


def tsi(
    close: IntoExpr,
    fast: int = 13,
    slow: int = 25,
    signal: int = 13,
    scalar: float = 100.0,
    mamode: str = "ema",
    drift: int = 1,
    talib: bool = True,
    offset: int = 0,
) -> list[PlExpr]:
    """Polars: True Strength Index (TSI)

    The True Strength Index is a momentum indicator used to identify
    short-term swings while in the direction of the trend.

    Args:
        close: Column name or pl.Expr for 'close' prices
        fast: Fast EMA period. Default: 13
        slow: Slow EMA period. Default: 25
        signal: Signal MA period. Default: 13
        scalar: Multiplication factor. Default: 100
        mamode: MA type for signal line. Default: 'ema'
        drift: Periods for diff. Default: 1
        talib: If True and TA-Lib installed, use TA-Lib for the EMAs. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        list[pl.Expr]: [TSI, TSI_signal]
    """
    from polars_ti.overlap.ema import ema
    from polars_ti.ma import ma

    close_expr = v_expr(close)
    if close_expr is None:
        return None

    if slow < fast:
        fast, slow = slow, fast

    _props = f"_{fast}_{slow}_{signal}"

    # TSI = scalar * double_smooth(diff) / double_smooth(abs(diff))
    integral, legacy, exact = price_changes(close_expr, drift)

    # Double smooth the diff (honor talib mode so native uses the native EMA seed)
    diff_slow = movement_average(legacy, exact, integral, "ema", slow, talib=talib)
    diff_fast_slow = ema(diff_slow, length=fast, talib=talib)

    # Double smooth the abs(diff)
    magnitude = pl.when(exact < 0).then(0 - exact).otherwise(exact)
    abs_slow = movement_average(legacy.abs(), magnitude, integral, "ema", slow, talib=talib)
    abs_fast_slow = ema(abs_slow, length=fast, talib=talib)

    # TSI = scalar * double_smooth(diff) / double_smooth(|diff|)
    tsi_expr = scaled_share(diff_fast_slow, abs_fast_slow, scalar, integral)

    # Signal = MA(TSI, signal)
    tsi_signal_expr = ma(name=mamode, source=tsi_expr, length=signal, talib=talib)

    if offset != 0:
        tsi_expr = tsi_expr.shift(offset)
        tsi_signal_expr = tsi_signal_expr.shift(offset)

    return [
        tsi_expr.alias(f"TSI{_props}"),
        tsi_signal_expr.alias(f"TSIs{_props}"),
    ]
