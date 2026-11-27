# -*- coding: utf-8 -*-
# =============================================================================
# Polars AOBV (Archer On Balance Volume) Implementation
# =============================================================================
from collections.abc import Callable
from operator import index

import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils._movement import direction
from polars_ti.utils._polars import POLARS_2, POLARS_21
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib
from polars_ti.utils._volume import (
    MAX_ROWS,
    integral_dtype,
    integer_magnitude,
    supported_dtype,
    volume_projection,
    volume_types,
)
from polars_ti.utils._volume_ma import _EXACT_MODES, _resolve_mode, uses_native_midpoint, volume_average
from polars_ti.volume.obv import _SIGNED_UINT128_PRODUCT, _c_obv, _native_obv, obv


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
    scalar_price = (
        POLARS_21
        and not accelerated
        and close_expr.meta.is_literal(allow_aliasing=True)
        and close_expr.meta.is_scalar()
    )

    def choose_scalar(
        operands: list[tuple[pl.Expr, pl.DataType]], repaired: Callable[[], pl.Expr], original: pl.Expr
    ) -> pl.Expr:
        (_, price_type), (volume, volume_type) = operands
        if volume_type != pl.Null or not integral_dtype(price_type):
            return original
        volume = volume.meta.undo_aliases()
        names = volume.meta.root_names()
        if len(names) != 1:
            return original
        column = pl.col(names[0])

        quotient = volume
        terms = volume.meta.pop()
        if len(terms) == 1 and volume.meta.eq(-terms[0]):
            quotient = terms[0]
            terms = quotient.meta.pop()
        if len(terms) != 2:
            return original
        divisor, numerator = terms
        if not quotient.meta.eq(numerator / divisor):
            return original
        # These four reductions select a scalar null from a declared-Null column.
        primitive = (column.first(), column.last(), column.min(), column.max())
        if not any(numerator.meta.eq(reduction) for reduction in primitive):
            return original
        if not divisor.meta.is_literal() or not divisor.meta.is_scalar():
            return original

        def choose_precision(inputs: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
            (_, column_type), (literal, dtype) = inputs
            if column_type != pl.Null or dtype not in (
                pl.Int32,
                pl.Int64,
                pl.Int128,
                pl.UInt64,
                pl.UInt128,
                pl.Float64,
            ):
                return original
            # Only adaptive numeric literals adopt Float32 in this schema-only test.
            marker = pl.lit(None, pl.Float32) + literal
            return marker.pipe_with_dtype(lambda _expr, carrier: repaired() if carrier == pl.Float32 else original)

        return pl.pipe_with_dtype([column, divisor], choose_precision)

    def historical_flag(fast_expr: pl.Expr, slow_expr: pl.Expr, *, rising: bool) -> pl.Expr:
        # MIDPOINT emits Float64, so its flags can use the original floating difference.
        def compare(expr: pl.Expr, rising: bool) -> pl.Expr:
            name = "INC" if rising else "DEC"
            return direction(expr, run_length, False, 1, None, rising=rising, guarded_diff=False).alias(
                f"{name}_{run_length}"
            )

        fast_value = compare(fast_expr, rising)
        first = compare(slow_expr, not rising)
        second = compare(slow_expr, rising)
        label = "LR" if rising else "SR"
        return ((fast_value & first) | (fast_value & second)).cast(pl.Int64).alias(f"{label}_{run_length}")

    def window_count(length: int) -> int:
        # Capture the first integer conversion already required by rolling.
        if scalar_price and getattr(type(length), "__index__", None) is not None:
            return index(length)
        return length

    if native_midpoint and MAX_ROWS <= 2**32 - 1:
        # Native levels are exact and the sum of two extrema fits Int128.
        # A single shared raw expression retains the original projection
        # relationships for grouping and streaming.
        if POLARS_21:
            # Reuse the signed steps across dtype planning calls.
            signed_volume = _native_obv(close_expr, volume_expr, direct_cast=True, steps_only=True)
            # Bare references can also resolve to Unknown and need the original close dtype validation.
            unsigned_volume = (
                _native_obv(close_expr, volume_expr, direct_cast=True, steps_only=True, unsigned_steps=True)
                if _SIGNED_UINT128_PRODUCT
                else None
            )

        def midpoint_levels(operands: list[tuple[pl.Expr, pl.DataType]], *, signed: bool = False) -> pl.Expr:
            (price, _), (volume, amount_type) = operands
            ready = (price.is_finite() & volume.is_finite()).fill_null(False).cum_max()
            steps = unsigned_volume if amount_type == pl.UInt128 and unsigned_volume is not None else signed_volume
            raw = pl.when(ready).then(steps).cum_sum().alias("OBV")
            if amount_type == pl.UInt128:
                raw = raw.cast(pl.UInt128)
                if signed:
                    return raw.cast(pl.Int128, strict=False)
            return raw

        if POLARS_21:
            obv_expr = pl.pipe_with_dtype([close_expr, volume_expr], midpoint_levels)
        else:
            obv_expr = _native_obv(close_expr, volume_expr, direct_cast=True).alias("OBV")
        obv_min = obv_expr.rolling_min(window_size=(min_count := window_count(min_lookback)), min_samples=min_lookback)
        obv_max = obv_expr.rolling_max(window_size=(max_count := window_count(max_lookback)), min_samples=max_lookback)
        midpoint_source = obv_expr
        if POLARS_21:

            def choose_midpoint(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
                raw = midpoint_levels(operands, signed=True)
                if scalar_price:
                    return choose_scalar(operands, lambda: raw.cast(pl.Float64), raw)
                return raw

            midpoint_source = pl.pipe_with_dtype([close_expr, volume_expr], choose_midpoint)
        obv_fast_ma = ma(mamode, midpoint_source, fast, talib=talib)
        obv_slow_ma = ma(mamode, midpoint_source, slow, talib=talib)
        if POLARS_21 and type(run_length) is int:
            fast_delta = obv_fast_ma.diff(run_length)
            slow_delta = obv_slow_ma.diff(run_length)
            slow_moves = slow_delta.abs().is_between(0.0, float("inf"), closed="right")
            fast_rises = fast_delta.is_between(0.0, float("inf"), closed="right")
            obv_long = (fast_rises & slow_moves).fill_null(False).cast(pl.Int64)
            obv_short = ((fast_delta < 0.0) & slow_moves).fill_null(False).cast(pl.Int64)
        elif POLARS_21 or not POLARS_2:
            obv_long = historical_flag(obv_fast_ma, obv_slow_ma, rising=True)
            obv_short = historical_flag(obv_fast_ma, obv_slow_ma, rising=False)
        else:
            obv_long = long_run(obv_fast_ma, obv_slow_ma, length=run_length)
            obv_short = short_run(obv_fast_ma, obv_slow_ma, length=run_length)

    else:
        if accelerated:
            obv_expr = obv(close_expr, volume_expr, talib=talib, offset=0)
        else:
            obv_expr = _native_obv(close_expr, volume_expr, stable_cumulative_dtype=True).alias("OBV")
        obv_min = obv_expr.rolling_min(window_size=(min_count := window_count(min_lookback)), min_samples=min_lookback)
        obv_max = obv_expr.rolling_max(window_size=(max_count := window_count(max_lookback)), min_samples=max_lookback)
        supported, _, integer_volume = volume_types(close_expr, volume_expr)
        integral = supported & integer_volume
        if accelerated:
            private = _c_obv(close_expr, volume_expr, private=True)
            legacy = _c_obv(close_expr, volume_expr, exact_volume=False)
            historical_raw = _c_obv(close_expr, volume_expr, exact_volume=False).alias("OBV")
        else:
            private = pl.when(integral).then(obv_expr).cast(pl.Int128, strict=False)
            resolved = _resolve_mode(mamode)
            # The resolved value can be a caller-provided str subclass.
            exact_mode = resolved in _EXACT_MODES
            legacy_close = pl.when(~integral).then(close_expr) if exact_mode else close_expr
            legacy = _native_obv(
                legacy_close,
                volume_expr,
                exact_volume=False,
                widen_direction=not exact_mode and resolved == "rma",
                # The compound UInt128 projection takes historical_raw. Keep
                # the masked exact-mode branch's original validation graph.
                restore_uint128=not exact_mode or (close_expr.meta.is_column() and volume_expr.meta.is_column()),
                stable_cumulative_dtype=True,
            )
            historical_raw = _native_obv(
                close_expr, volume_expr, exact_volume=False, exact_price=False, stable_cumulative_dtype=True
            ).alias("OBV")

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

    unshifted_raw = obv_expr
    # Apply offset
    shifted = bool(offset != 0)
    if shifted:
        obv_expr = obv_expr.shift(offset)
        obv_min = obv_min.shift(offset)
        obv_max = obv_max.shift(offset)
        obv_fast_ma = obv_fast_ma.shift(offset)
        obv_slow_ma = obv_slow_ma.shift(offset)
        obv_long = obv_long.shift(offset)
        obv_short = obv_short.shift(offset)

    if scalar_price:

        def scalar_extremum(original: pl.Expr, count: int) -> pl.Expr:
            if count == 0:
                return original

            # The first child in Polars 2.1 is this leaf's already parsed shift
            # period. Reusing it preserves Python conversion and shift errors.
            shift_amount = original.meta.pop()[0] if shifted else None

            def choose(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
                def repaired() -> pl.Expr:
                    typed_null = pl.when(unshifted_raw.is_null()).then(unshifted_raw)
                    selected = unshifted_raw if count == 1 else typed_null
                    if shifted:
                        retained = unshifted_raw.is_null().shift(shift_amount).is_not_null()
                        return pl.when(retained).then(selected).otherwise(typed_null)
                    return selected

                return choose_scalar(operands, repaired, original)

            return pl.pipe_with_dtype([close_expr, volume_expr], choose)

        if shifted:
            obv_expr = scalar_extremum(obv_expr, 1)
        obv_min = scalar_extremum(obv_min, min_count)
        obv_max = scalar_extremum(obv_max, max_count)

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
