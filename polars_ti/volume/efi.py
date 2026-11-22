# -*- coding: utf-8 -*-
# =============================================================================
# Polars EFI (Elder's Force Index) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._polars import POLARS_2, POLARS_21
from polars_ti.utils._validate import v_expr, v_pos_int
from polars_ti.utils._volume import (
    align_midpoint_shape,
    cast_volume_operand,
    change_product_bound,
    change_terms,
    correct_price_volume,
    integral_dtype,
    output_dtype,
    real_change_product,
    volume_projection,
    volume_types,
)
from polars_ti.utils._volume_ma import exact_volume_mode, uses_native_midpoint, volume_average


def efi(
    close: IntoExpr,
    volume: IntoExpr,
    length: int = 13,
    mamode: str = "ema",
    drift: int = 1,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Elder's Force Index (EFI)

    Elder's Force Index measures the power behind a price movement using
    price and volume as well as potential reversals and price corrections.

    Args:
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        length: MA smoothing period. Default: 13
        mamode: MA type for smoothing. Default: 'ema'
        drift: The diff period. Default: 1
        talib: If True and TA-Lib installed, use TA-Lib for the MA. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: EFI expression
    """
    from polars_ti.ma import ma

    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if close_expr is None or volume_expr is None:
        return None

    length = v_pos_int(length, "length")

    # EFI = MA(close.diff(drift) * volume, length)
    # Honor the requested talib mode so the native path uses the native EMA
    # (with its NaN-tolerant pandas-ta seed), not TA-Lib's EMA.
    supported, integer_close, integer_volume = volume_types(close_expr, volume_expr)
    corrected = supported & integer_close
    exact_mode = exact_volume_mode(mamode)
    if not exact_mode:
        corrected &= ~integer_volume
    amount = volume_expr
    if POLARS_21:

        def ma_volume_type(price: pl.DataType, volume: pl.DataType, _: pl.DataType) -> pl.DataType:
            # Older Polars multiplied this signed difference and UInt64 volume
            # in Float64. Keep that MA input before NumPy sees an Int128 spill.
            return pl.Float64 if integral_dtype(price) and volume == pl.UInt64 else volume

        amount_type = output_dtype(close_expr, volume_expr, volume_expr, ma_volume_type)
        amount = cast_volume_operand(volume_expr, amount_type)
    legacy_price = close_expr
    if POLARS_21 and not exact_mode:

        def legacy_operand(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
            (price, price_type), (_, volume_type) = operands
            if price_type == pl.UInt64 and integral_dtype(volume_type):
                # Historical non-exact smoothers discard unrepresentable prices
                # before forming either side of the signed difference.
                return price.cast(pl.Int64, strict=False)
            return price

        legacy_price = pl.pipe_with_dtype([close_expr, volume_expr], legacy_operand)
    pv_diff = pl.when(~corrected).then(legacy_price).diff(drift) * amount
    real = real_change_product(close_expr, volume_expr, drift, pv_diff)
    private = change_terms(close_expr, volume_expr, drift)
    efi_expr = volume_average(
        close_expr,
        volume_expr,
        private,
        ma(mamode, real, length, talib=talib),
        mamode,
        length,
        talib,
        change_product_bound,
    )

    original_change = close_expr.diff(drift) * volume_expr
    historical = ma(mamode, legacy_price.diff(drift) * amount, length, talib=talib)
    native_midpoint = uses_native_midpoint(mamode, length, talib)
    if native_midpoint:
        efi_expr = align_midpoint_shape(efi_expr, close_expr, volume_expr)

    def both_null(price_type: pl.DataType, amount_type: pl.DataType) -> bool:
        return price_type == amount_type == pl.Null

    retained_projection = None
    shifted = bool(offset != 0)
    if native_midpoint and POLARS_2:

        def validate_null_product(operands: list[pl.Series]) -> pl.Series:
            if all(operand.dtype == pl.Null for operand in operands):
                # Preserve the original rolling error when neither operand
                # materializes as numeric, including after a schema-only plan.
                operands[0].rolling_min(length)
            return pl.Series([True])

        numeric_null_product = pl.map_batches(
            [close_expr, volume_expr], validate_null_product, return_dtype=pl.Boolean, returns_scalar=True
        )
        if shifted:
            efi_expr = efi_expr.shift(offset)
            # Reuse the original parsed period so each route validates the
            # same shift without parsing a caller's value again.
            periods = efi_expr.meta.pop()[0]
            historical = historical.shift(periods)
            numeric_null_product = numeric_null_product & pl.lit(True).shift(periods, fill_value=True)
            # A shift publishes the declared Null carrier in a group. Shifting
            # an all-null product by zero gives the same values and avoids a
            # padding chunk whose dtype can disagree with flat streaming data.
            null_product = original_change.shift(0)
        elif not close_expr.meta.root_names():
            # Keep a constant close scalar in grouped streaming projections.
            null_product = original_change.reverse()
        else:
            null_product = original_change
        retained_projection = pl.when(numeric_null_product).then(null_product)

    select = volume_projection(
        close_expr,
        volume_expr,
        correct_price_volume,
        retain_historical_dtype=both_null if native_midpoint else None,
        retained_projection=retained_projection,
    )
    efi_expr = select(efi_expr, historical)

    if shifted and retained_projection is None:
        efi_expr = efi_expr.shift(offset)

    return efi_expr.alias(f"EFI_{length}")
