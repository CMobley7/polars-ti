# -*- coding: utf-8 -*-
# =============================================================================
# Polars PVOL (Price-Volume) Implementation
# =============================================================================
from functools import cache

import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._polars import POLARS_21
from polars_ti.utils._validate import v_expr
from polars_ti.utils._volume import (
    integral_dtype,
    output_dtype,
    preserve_projection_shape,
    product_carrier,
    supported_dtype,
    volume_types,
)


def pvol(
    close: IntoExpr,
    volume: IntoExpr,
    signed: bool = False,
    offset: int = 0,
) -> PlExpr:
    """Polars: Price-Volume (PVOL)

    Returns the product of price and volume.

    Args:
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        signed: If True, apply sign of close diff. Default: False
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: PVOL expression
    """
    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    supported, integer_close, integer_volume = volume_types(close_expr, volume_expr)
    integral = supported & integer_close & integer_volume
    legacy = close_expr * volume_expr
    if signed:
        original_sign = _legacy_direction(close_expr.diff())
        legacy *= original_sign

    literal_price = close_expr.meta.undo_aliases().meta.is_literal()
    if literal_price and not integral_dtype(pl.dtype_of(close_expr).collect_dtype({})):
        # A literal with an excluded price dtype cannot need either correction.
        # Keep the original projection, including its engine-specific shape.
        return (legacy.shift(offset) if offset else legacy).alias("PVOL")

    def carrier(price_type: pl.DataType, volume_type: pl.DataType, legacy_type: pl.DataType) -> pl.DataType:
        if not (integral_dtype(price_type) and integral_dtype(volume_type)):
            return pl.Null
        return product_carrier(price_type, volume_type, legacy_type, signed=signed)

    def magnitude(price_type: pl.DataType, volume_type: pl.DataType, legacy_type: pl.DataType) -> pl.DataType:
        result_type = carrier(price_type, volume_type, legacy_type)
        return pl.UInt128 if result_type == pl.Float64 else result_type

    dtype = output_dtype(close_expr, volume_expr, legacy, magnitude)
    price = _widen_operand(close_expr, integral, dtype)
    amount = _widen_operand(volume_expr, integral, dtype)
    pvol_expr = price * amount

    if signed:
        applies = supported & integer_close

        if literal_price and volume_expr.meta.root_names() and pl.select(close_expr).height == 1:
            # A one-element price has no preceding tick. Preserve its scalar
            # status when the volume is evaluated in a group.
            direction = pl.lit(0).cast(pl.dtype_of(original_sign))
        else:
            historical = _legacy_direction(pl.when(~applies).then(close_expr).diff())
            exact_price = pl.when(applies).then(close_expr).cast(pl.Int128, strict=False)
            direction = (
                pl.when(applies).then(exact_price.diff().sign().cast(pl.Int32).fill_null(0)).otherwise(historical)
            )
        sign_type = output_dtype(close_expr, volume_expr, legacy, carrier)
        rounds = sign_type.matches(pl.selectors.by_dtype(pl.Float64))
        # The full unsigned magnitude is exact. Canonicalize the direction at zero
        # before it reaches the Float64 publication boundary.
        round_price = pl.when(rounds).then(close_expr).cast(pl.UInt128, strict=False)
        round_amount = pl.when(rounds).then(volume_expr).cast(pl.UInt128, strict=False)
        corrected = pl.when(rounds & ((round_price == 0) | (round_amount == 0))).then(0).otherwise(direction)
        signed_factor = preserve_projection_shape(pl.when(integral).then(corrected)).cast(sign_type, strict=False)
        pvol_expr *= pl.when(integral).then(signed_factor).otherwise(direction)
        if not (close_expr.meta.is_column() and volume_expr.meta.is_column()) and _signed_projection_needs_anchor():
            pvol_expr = _align_signed_projection(pvol_expr, close_expr, volume_expr, applies)

    if offset != 0:
        pvol_expr = pvol_expr.shift(offset)

    return pvol_expr.alias("PVOL")


def _widen_operand(source: pl.Expr, eligible: pl.Expr, dtype: pl.DataTypeExpr) -> pl.Expr:
    selected = preserve_projection_shape(pl.when(eligible).then(source))
    return pl.when(eligible).then(selected.cast(dtype, strict=False)).otherwise(source)


def _legacy_direction(change: pl.Expr) -> pl.Expr:
    if POLARS_21:
        # The in-memory optimizer can hoist a branch of the historical
        # conditional out of a shortened expression and combine unequal masks.
        rising = (change > 0).cast(pl.Int32).fill_null(0)
        falling = (change < 0).cast(pl.Int32).fill_null(0)
        return rising - falling
    return pl.when(change > 0).then(1).when(change < 0).then(-1).otherwise(0).fill_null(1)


def _align_signed_projection(product: pl.Expr, close: pl.Expr, volume: pl.Expr, corrected: pl.Expr) -> pl.Expr:
    # Retain the original projection's dependency on current and lagged close
    # and the volume length. Only their shape is relevant to the zero shift.
    previous_source = close.shift(pl.when(corrected).then(close.len()).otherwise(0))
    previous = previous_source.shift(1)
    direction = pl.when(previous_source > previous).then(1).when(previous_source < previous).then(-1).otherwise(0)
    anchor = previous_source.is_null() | volume.is_null() | direction.is_null()
    return preserve_projection_shape(product).shift(anchor.len() * 0)


@cache
def _signed_projection_needs_anchor() -> bool:
    # Identify the in-memory optimizer that hoists the historical signed
    # direction over the full frame for a shortened projection.
    if POLARS_21:
        return False
    frame = pl.DataFrame(
        {"price": [2, 6, 1, 8, 5], "volume": [3, 1, 4, 7, 2], "selected": [True, False, True, True, False]},
        schema={"price": pl.Float32, "volume": pl.Float32, "selected": pl.Boolean},
    )
    price, volume = pl.col("price").filter("selected"), pl.col("volume").filter("selected")
    historical = price * volume * _legacy_direction(price.diff())
    try:
        frame.lazy().select(historical).collect(engine="in-memory")
    except pl.exceptions.ShapeError:
        return True
    return False
