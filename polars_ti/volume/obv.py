# -*- coding: utf-8 -*-
# =============================================================================
# Polars OBV (On Balance Volume) Implementation
# =============================================================================
from math import nan

import polars as pl
import polars.selectors as cs

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils._polars import POLARS_2, POLARS_21
from polars_ti.utils._prefix import run_after_prefix
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr, v_talib
from polars_ti.utils._volume import (
    MAX_ROWS,
    c_obv_levels,
    cast_volume_operand,
    integer_carrier,
    integer_magnitude,
    integral_dtype,
    output_dtype,
    supported_dtype,
    volume_types,
    widen_for_volume,
)


def obv(
    close: IntoExpr,
    volume: IntoExpr,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: On Balance Volume (OBV)

    On Balance Volume is a cumulative indicator to measure buying and selling
    pressure.

    Args:
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: OBV expression
    """
    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    if Imports["talib"] and v_talib(talib):
        obv_expr = _c_obv(close_expr, volume_expr)
    else:
        obv_expr = _native_obv(close_expr, volume_expr)

    if offset != 0:
        obv_expr = obv_expr.shift(offset)

    return obv_expr.alias("OBV")


def _obv_direction(close: pl.Expr, started: pl.Expr) -> pl.Expr:
    change = close.diff()
    return _signed_change(started.shift(1).fill_null(False), change > 0, change < 0)


def _signed_change(previous_pair: pl.Expr, rising: pl.Expr, falling: pl.Expr) -> pl.Expr:
    return pl.when(~previous_pair).then(0).when(rising).then(1).when(falling).then(-1).otherwise(0)


def _promotes_unsigned_steps() -> bool:
    # Probe the actual weak direction product without scanning market data.
    frame = pl.LazyFrame(schema={"price": pl.Int8, "started": pl.Boolean, "amount": pl.UInt128})
    steps = _obv_direction(pl.col("price"), pl.col("started")) * pl.col("amount")
    return frame.select(steps).collect_schema().dtypes()[0] == pl.Int128


_SIGNED_UINT128_PRODUCT = POLARS_21 and _promotes_unsigned_steps()


def _native_obv(
    close: pl.Expr,
    volume: pl.Expr,
    *,
    exact_volume: bool = True,
    exact_price: bool = True,
    widen_direction: bool = False,
    direct_cast: bool = False,
    stable_cumulative_dtype: bool = False,
    steps_only: bool = False,
    unsigned_steps: bool = False,
    restore_uint128: bool = True,
) -> pl.Expr:
    # Starting at the first paired observation retains the native zero seed.
    started = (close.is_finite() & volume.is_finite()).fill_null(False).cum_max()

    def close_carrier(price_type: pl.DataType, volume_type: pl.DataType, _: pl.DataType) -> pl.DataType:
        # A signed Int128 difference spans every supported integer price pair.
        widen = exact_volume or widen_direction or volume_type in (pl.Float32, pl.Float64)
        return pl.Int128 if widen and integral_dtype(price_type) and supported_dtype(volume_type) else price_type

    def accumulator(price_type: pl.DataType, volume_type: pl.DataType, _: pl.DataType) -> pl.DataType:
        if not (supported_dtype(price_type) and integral_dtype(volume_type)):
            return volume_type if direct_cast else pl.Null
        bound = MAX_ROWS * integer_magnitude(volume_type)
        return integer_carrier(-bound, bound, volume_type, signed=True, minimum_bits=64)

    original_close, original_volume = close, volume
    close_type = output_dtype(close, volume, close, close_carrier)
    if exact_volume:
        supported, _, integer_volume = volume_types(close, volume)
        amount_type = output_dtype(close, volume, volume, accumulator)
        if direct_cast:
            volume = cast_volume_operand(volume, amount_type)
        else:
            volume = widen_for_volume(volume, supported & integer_volume, amount_type)
    if exact_price:
        # A compound Decimal can materialize as a finer Float64 on Polars
        # floor. Keep that precision through the original difference.
        close = (
            pl.when(pl.dtype_of(close).matches(cs.decimal()))
            .then(close)
            .otherwise(close.cast(close_type, strict=False))
        )
    sign = _obv_direction(close, started)
    compound = not (original_close.meta.is_column() and original_volume.meta.is_column())
    multiplier = sign.cast(pl.UInt128, strict=False) if unsigned_steps else sign
    if widen_direction and (not compound or steps_only):

        def rma_multiplier(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
            (_, price_type), (_, volume_type) = operands
            if (_SIGNED_UINT128_PRODUCT and volume_type == pl.UInt128) or (
                supported_dtype(price_type) and volume_type in (pl.UInt32, pl.UInt64)
            ):
                # A falling bar is a private gap even when its unsigned volume is zero.
                return sign.cast(volume_type, strict=False)
            return sign

        multiplier = pl.pipe_with_dtype([original_close, original_volume], rma_multiplier)
    signed_volume = multiplier * volume
    # MIDPOINT already knows the volume dtype when it consumes the direct steps.
    # Preserve that resolver graph for callers that supply their own dtype callback.
    if _SIGNED_UINT128_PRODUCT and not (steps_only or widen_direction or compound):
        ordinary = signed_volume

        def steps_for_columns(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
            amount, amount_type = operands[1]
            return sign.cast(pl.UInt128, strict=False) * amount if amount_type == pl.UInt128 else ordinary

        signed_volume = pl.pipe_with_dtype([original_close, original_volume], steps_for_columns)
    if steps_only:
        return signed_volume
    if compound and not direct_cast and ((_SIGNED_UINT128_PRODUCT and restore_uint128) or widen_direction):
        # Resolve each data occurrence in its original order. The expressions
        # supplied by Polars retain scalar, series and window cardinality.
        prices = [original_close, original_close] if exact_price else [original_close]
        amounts = [original_volume, original_volume] if exact_volume else [original_volume]
        inputs = [started.shift(1).fill_null(False), *prices, *prices, *amounts]

        def native_product(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
            bound = iter(operands)
            previous, _ = next(bound)

            def change() -> tuple[pl.Expr, pl.DataType]:
                price, price_type = next(bound)
                if exact_price:
                    other, _ = next(bound)
                    price = (
                        pl.when(pl.dtype_of(original_close).matches(cs.decimal()))
                        .then(price)
                        .otherwise(other.cast(close_type, strict=False))
                    )
                return price.diff(), price_type

            up, price_type = change()
            down, _ = change()
            amount, volume_type = next(bound)
            if exact_volume:
                fallback, _ = next(bound)
                eligible = supported & integer_volume
                amount = (
                    pl.when(eligible)
                    .then(pl.when(eligible).then(amount).cast(amount_type, strict=False))
                    .otherwise(fallback)
                )
            direction = _signed_change(previous, up > 0, down < 0)
            if (_SIGNED_UINT128_PRODUCT and volume_type == pl.UInt128) or (
                widen_direction and supported_dtype(price_type) and volume_type in (pl.UInt32, pl.UInt64)
            ):
                direction = direction.cast(volume_type, strict=False)
            return direction * amount

        signed_volume = pl.pipe_with_dtype(inputs, native_product)
    result = pl.when(started).then(signed_volume).cum_sum()
    if not (POLARS_2 and stable_cumulative_dtype):
        return result

    def cumulative_type(_: pl.DataType, volume_type: pl.DataType, planned: pl.DataType) -> pl.DataType:
        return pl.UInt128 if volume_type == pl.UInt128 else planned

    # UInt128 cumulative sums can plan as Int64 and publish UInt128. Their
    # streaming rolling consumers need the materialized type in the plan.
    carrier = output_dtype(close, original_volume, result, cumulative_type)
    return result.cast(carrier)


def _c_obv(close: pl.Expr, volume: pl.Expr, *, exact_volume: bool = True, private: bool = False) -> pl.Expr:
    supported, integer_close, integer_volume = volume_types(close, volume)
    if private:
        eligible = supported & integer_volume
    elif exact_volume:
        eligible = supported & (integer_close | integer_volume)
    else:
        eligible = supported & integer_close & ~integer_volume

    def compute(batch: pl.Series) -> pl.Series:
        from talib import OBV as TALIB_OBV

        prices, volumes, permit = batch.struct.unnest()
        corrected = len(permit) and permit.item(0)
        if corrected and not private:
            price_dtype, volume_dtype = prices.dtype, volumes.dtype
            wide_price = integral_dtype(price_dtype) and integer_magnitude(price_dtype) > 2**53
            wide_volume = integral_dtype(volume_dtype) and MAX_ROWS * integer_magnitude(volume_dtype) > 2**53
            corrected = wide_price or wide_volume
        if corrected:
            levels = c_obv_levels(prices.to_list(), volumes.to_list())
            if private:
                return pl.Series(levels, dtype=pl.Int128)
            return pl.Series([nan if level is None else float(level) for level in levels], dtype=pl.Float64)
        if private:
            return pl.Series([None] * len(prices), dtype=pl.Int128)
        price_values = legacy_float_array(prices)
        volume_values = legacy_float_array(volumes)
        result = run_after_prefix((price_values, volume_values), lambda arrays: (TALIB_OBV(*arrays),))[0]
        return pl.Series(result)

    # Like the original struct, align scalar expressions with the full source.
    inputs = pl.struct(close.alias("close"), volume.alias("volume"), eligible.alias("eligible"))
    return inputs.map_batches(compute, return_dtype=pl.Int128 if private else pl.Float64)
