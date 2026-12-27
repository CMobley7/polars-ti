# -*- coding: utf-8 -*-
# =============================================================================
# Polars KVO (Klinger Volume Oscillator) Implementation
# =============================================================================
import numpy as np
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils._gap_restart import run_complete_spans
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib


def _talib_kvo(high: pl.Expr, low: pl.Expr, close: pl.Expr, volume: pl.Expr, *periods: int) -> tuple[pl.Expr, pl.Expr]:
    """Return the line and the signal of TA-Lib's KVO, started again after each incomplete candle."""
    names = ("high", "low", "close", "volume")

    def compute(candles: pl.Series) -> pl.Series:
        from talib import KVO

        # After a missing price C stays silent for good, and after a missing
        # close it even prints a value on the incomplete candle.
        line, signal = run_complete_spans(
            tuple(legacy_float_array(candles.struct.field(name)) for name in names),
            1,
            lambda arrays: KVO(*arrays, *periods),
            outputs=2,
        )
        return pl.DataFrame({"line": line, "signal": signal}).to_struct()

    fields = pl.struct(high=high, low=low, close=close, volume=volume).map_batches(
        compute, return_dtype=pl.Struct({"line": pl.Float64, "signal": pl.Float64})
    )
    return fields.struct.field("line"), fields.struct.field("signal")


def _signed_volume_kvo(
    high: pl.Expr,
    low: pl.Expr,
    close: pl.Expr,
    volume: pl.Expr,
    fast: int,
    slow: int,
    signal: int,
    mamode: str,
    talib: bool,
) -> tuple[pl.Expr, pl.Expr]:
    """Return line and signal from averages of the volume signed by the change of HLC3."""
    from polars_ti.ma import ma
    from polars_ti.overlap.hlc3 import hlc3

    # Use pl_hlc3 for code reuse
    hlc3_expr = hlc3(high, low, close, talib=talib)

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
    started = (high.is_finite() & low.is_finite() & close.is_finite() & volume.is_finite()).fill_null(False).cum_max()
    signed_volume = pl.when(started.shift(1).fill_null(False)).then(volume * sign).otherwise(None)

    # KVO = MA(signed_volume, fast) - MA(signed_volume, slow)
    kvo_fast = ma(name=mamode, source=signed_volume, length=fast, talib=talib)
    kvo_slow = ma(name=mamode, source=signed_volume, length=slow, talib=talib)
    kvo_expr = kvo_fast - kvo_slow

    # Signal = MA(KVO, signal)
    kvo_signal_expr = ma(name=mamode, source=kvo_expr, length=signal, talib=talib)
    return kvo_expr, kvo_signal_expr


def kvo(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    volume: IntoExpr,
    fast: int = 34,
    slow: int = 55,
    signal: int = 13,
    mamode: str | None = None,
    talib: bool = True,
    offset: int = 0,
) -> list[PlExpr]:
    """Polars: Klinger Volume Oscillator (KVO)

    This indicator attempts to predict price reversals by comparing volume to price.

    There are two formulas, and mamode chooses between them:

    - Left out (None), with talib=True and TA-Lib installed: TA-Lib's KVO, which
      follows Klinger's article. It weights the volume with the range of the
      candle and of the running trend. Line and signal start on the same row.
    - Given, or with talib=False, or without TA-Lib: the shorter formula of
      pandas-ta. It takes the whole volume, with the sign of the change of HLC3.

    So the default gives other numbers on a system without TA-Lib. Pass
    mamode="ema" for the same formula everywhere.

    TA-Lib's KVO starts again after a candle with a missing value, and the row of
    that candle stays missing. It has no periods of 1, so those use our formula.

    Sources:
        Stephen J. Klinger, "Identifying Trends With Volume Analysis",
        Technical Analysis of Stocks & Commodities 15:12 (December 1997)

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        fast: Fast MA period. Default: 34
        slow: Slow MA period. Default: 55
        signal: Signal MA period. Default: 13
        mamode: MA type of our formula. Default: None, which means TA-Lib's KVO,
            or 'ema' where our formula is used
        talib: If True and TA-Lib installed, uses TA-Lib's KVO, or with a given
            mamode TA-Lib for HLC3 and MAs. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        list[pl.Expr]: List of expressions [KVO, KVO_signal]
    """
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

    covered = all(2 <= period <= 100_000 for period in (fast, slow, signal))
    if mamode is None and covered and Imports["talib"] and v_talib(talib):
        kvo_expr, kvo_signal_expr = _talib_kvo(high_expr, low_expr, close_expr, volume_expr, fast, slow, signal)
    else:
        kvo_expr, kvo_signal_expr = _signed_volume_kvo(
            high_expr, low_expr, close_expr, volume_expr, fast, slow, signal, mamode or "ema", talib
        )

    if offset != 0:
        kvo_expr = kvo_expr.shift(offset)
        kvo_signal_expr = kvo_signal_expr.shift(offset)

    return [
        kvo_expr.alias(f"KVO{_props}"),
        kvo_signal_expr.alias(f"KVOs{_props}"),
    ]
