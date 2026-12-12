# -*- coding: utf-8 -*-
# =============================================================================
# Polars KVO (Klinger Volume Oscillator) Implementation
# =============================================================================
import numpy as np
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._validate import v_expr, v_pos_int


def kvo(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    volume: IntoExpr,
    fast: int = 34,
    slow: int = 55,
    signal: int = 13,
    mamode: str = "ema",
    talib: bool = True,
    offset: int = 0,
) -> list[PlExpr]:
    """Polars: Klinger Volume Oscillator (KVO)

    This indicator attempts to predict price reversals by comparing volume to price.

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        fast: Fast MA period. Default: 34
        slow: Slow MA period. Default: 55
        signal: Signal MA period. Default: 13
        mamode: MA type. Default: 'ema'
        talib: If True and TA-Lib installed, uses TA-Lib for HLC3 and MAs. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        list[pl.Expr]: List of expressions [KVO, KVO_signal]
    """
    from polars_ti.ma import ma
    from polars_ti.overlap.hlc3 import hlc3

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if any(e is None for e in [high_expr, low_expr, close_expr, volume_expr]):
        return None

    fast = v_pos_int(fast, "fast")
    slow = v_pos_int(slow, "slow")
    signal = v_pos_int(signal, "signal")

    _props = f"_{fast}_{slow}_{signal}"

    # Use pl_hlc3 for code reuse
    hlc3_expr = hlc3(high_expr, low_expr, close_expr, talib=talib)

    # signed_volume = volume * sign(hlc3.diff()). A flat bar (diff == 0) must map
    # to 0.0, NOT null: a null here flows into the TA-Lib EMA (default path) and
    # propagates NaN forward forever, truncating the whole series after the first
    # flat bar. Only the leading row (null diff) stays null (dropped at warmup),
    # matching pandas-ta's signed_series + first_valid_index slice.
    hlc3_diff = hlc3_expr.diff()
    sign = (
        pl.when(hlc3_diff > 0)
        .then(1.0)
        .when(hlc3_diff < 0)
        .then(-1.0)
        .when(hlc3_diff == 0)
        .then(0.0)
        .otherwise(pl.lit(None))
    )
    started = (
        (high_expr.is_finite() & low_expr.is_finite() & close_expr.is_finite() & volume_expr.is_finite())
        .fill_null(False)
        .cum_max()
    )
    signed_volume = pl.when(started.shift(1).fill_null(False)).then(volume_expr * sign).otherwise(None)

    # KVO = MA(signed_volume, fast) - MA(signed_volume, slow)
    kvo_fast = ma(name=mamode, source=signed_volume, length=fast, talib=talib)
    kvo_slow = ma(name=mamode, source=signed_volume, length=slow, talib=talib)
    kvo_expr = kvo_fast - kvo_slow

    # Signal = MA(KVO, signal)
    kvo_signal_expr = ma(name=mamode, source=kvo_expr, length=signal, talib=talib)

    if offset != 0:
        kvo_expr = kvo_expr.shift(offset)
        kvo_signal_expr = kvo_signal_expr.shift(offset)

    return [
        kvo_expr.alias(f"KVO{_props}"),
        kvo_signal_expr.alias(f"KVOs{_props}"),
    ]
