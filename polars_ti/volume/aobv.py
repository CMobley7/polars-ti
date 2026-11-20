# -*- coding: utf-8 -*-
# =============================================================================
# Polars AOBV (Archer On Balance Volume) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib
from polars_ti.utils._volume import (
    MAX_ROWS,
    integral_dtype,
    integer_magnitude,
    supported_dtype,
    volume_projection,
    volume_types,
)
from polars_ti.utils._volume_ma import exact_volume_mode, uses_native_midpoint, volume_average
from polars_ti.volume.obv import _c_obv, _native_obv, obv


def aobv(
    close: IntoExpr,
    volume: IntoExpr,
    fast: int = 4,
    slow: int = 12,
    max_lookback: int = 2,
    min_lookback: int = 2,
    mamode: str = "ema",
    run_length: int = 2,
    talib: bool = True,
    offset: int = 0,
) -> list[PlExpr]:
    """Polars: Archer On Balance Volume (AOBV)

    Archer On Balance Volume provides additional indicator analysis on OBV.
    It calculates moving averages of OBV as well as Long and Short Run Trends.

    Args:
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        fast: Fast MA period. Default: 4
        slow: Slow MA period. Default: 12
        max_lookback: Maximum OBV lookback. Default: 2
        min_lookback: Minimum OBV lookback. Default: 2
        mamode: MA type. Default: 'ema'
        run_length: Long/Short run length. Default: 2
        talib: If True and TA-Lib installed, use TA-Lib for OBV. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        list[pl.Expr]: List of expressions [OBV, OBV_min, OBV_max, OBV_fast, OBV_slow, LR, SR]
    """
    from polars_ti.ma import ma
    from polars_ti.trend.long_run import long_run
    from polars_ti.trend.short_run import short_run

    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    fast = v_pos_int(fast, "fast")
    slow = v_pos_int(slow, "slow")

    if slow < fast:
        fast, slow = slow, fast

    _mode = mamode.lower()[0] if len(mamode) else ""

    accelerated = Imports["talib"] and v_talib(talib)
    native_midpoint = not accelerated and uses_native_midpoint(mamode, slow, talib)
    if native_midpoint and MAX_ROWS <= 2**32 - 1:
        # Native levels are exact and the sum of two extrema fits Int128.
        # A single shared raw expression retains the original projection
        # relationships for grouping and streaming.
        obv_expr = _native_obv(close_expr, volume_expr, direct_cast=True).alias("OBV")
        obv_min = obv_expr.rolling_min(window_size=min_lookback, min_samples=min_lookback)
        obv_max = obv_expr.rolling_max(window_size=max_lookback, min_samples=max_lookback)
        obv_fast_ma = ma(mamode, obv_expr, fast, talib=talib)
        obv_slow_ma = ma(mamode, obv_expr, slow, talib=talib)
        obv_long = long_run(obv_fast_ma, obv_slow_ma, length=run_length)
        obv_short = short_run(obv_fast_ma, obv_slow_ma, length=run_length)
    else:
        obv_expr = obv(close_expr, volume_expr, talib=talib, offset=0)
        obv_min = obv_expr.rolling_min(window_size=min_lookback, min_samples=min_lookback)
        obv_max = obv_expr.rolling_max(window_size=max_lookback, min_samples=max_lookback)
        supported, _, integer_volume = volume_types(close_expr, volume_expr)
        integral = supported & integer_volume
        if accelerated:
            private = _c_obv(close_expr, volume_expr, private=True)
            legacy = _c_obv(close_expr, volume_expr, exact_volume=False)
            historical_raw = _c_obv(close_expr, volume_expr, exact_volume=False).alias("OBV")
        else:
            private = pl.when(integral).then(obv_expr).cast(pl.Int128, strict=False)
            legacy_close = pl.when(~integral).then(close_expr) if exact_volume_mode(mamode) else close_expr
            legacy = _native_obv(legacy_close, volume_expr, exact_volume=False)
            historical_raw = _native_obv(close_expr, volume_expr, exact_volume=False, exact_price=False).alias("OBV")

        def bound(_: pl.DataType, volume_type: pl.DataType) -> int:
            return MAX_ROWS * integer_magnitude(volume_type)

        def average(length: int) -> pl.Expr:
            return volume_average(
                close_expr,
                volume_expr,
                private,
                ma(mamode, legacy, length, talib=talib),
                mamode,
                length,
                talib,
                bound,
                levels=True,
            )

        obv_fast_ma, obv_slow_ma = average(fast), average(slow)

        # Stage the emitted averages once for each flag instead of expanding
        # the same exact recurrence into each rising and falling comparison.
        averages = pl.struct(obv_fast_ma.alias("fast"), obv_slow_ma.alias("slow"))

        def run_flag(flag: pl.Expr) -> pl.Expr:
            def compare(batch: pl.Series) -> pl.Series:
                return batch.struct.unnest().select(flag).to_series()

            return averages.map_batches(compare, return_dtype=pl.Int64, is_elementwise=False)

        def needs_correction(price_type: pl.DataType, volume_type: pl.DataType) -> bool:
            return (
                supported_dtype(price_type)
                and supported_dtype(volume_type)
                and (integral_dtype(price_type) or integral_dtype(volume_type))
            )

        select = volume_projection(
            close_expr,
            volume_expr,
            needs_correction,
            retain_historical_dtype=lambda _, amount_dtype: not supported_dtype(amount_dtype),
            scalar_markers=True,
        )
        historical_fast = ma(mamode, historical_raw, fast, talib=talib)
        historical_slow = ma(mamode, historical_raw, slow, talib=talib)
        obv_expr = select(obv_expr, historical_raw)
        obv_min = select(obv_min, historical_raw.rolling_min(window_size=min_lookback, min_samples=min_lookback))
        obv_max = select(obv_max, historical_raw.rolling_max(window_size=max_lookback, min_samples=max_lookback))
        obv_fast_ma = select(obv_fast_ma, historical_fast)
        obv_slow_ma = select(obv_slow_ma, historical_slow)
        obv_long = select(
            run_flag(long_run("fast", "slow", length=run_length)),
            long_run(historical_fast, historical_slow, length=run_length),
        )
        obv_short = select(
            run_flag(short_run("fast", "slow", length=run_length)),
            short_run(historical_fast, historical_slow, length=run_length),
        )

    # Apply offset
    if offset != 0:
        obv_expr = obv_expr.shift(offset)
        obv_min = obv_min.shift(offset)
        obv_max = obv_max.shift(offset)
        obv_fast_ma = obv_fast_ma.shift(offset)
        obv_slow_ma = obv_slow_ma.shift(offset)
        obv_long = obv_long.shift(offset)
        obv_short = obv_short.shift(offset)

    # Rename with proper aliases
    return [
        obv_expr.alias("OBV"),
        obv_min.alias(f"OBV_min_{min_lookback}"),
        obv_max.alias(f"OBV_max_{max_lookback}"),
        obv_fast_ma.alias(f"OBV{_mode}_{fast}"),
        obv_slow_ma.alias(f"OBV{_mode}_{slow}"),
        obv_long.alias(f"AOBV_LR_{run_length}"),
        obv_short.alias(f"AOBV_SR_{run_length}"),
    ]
