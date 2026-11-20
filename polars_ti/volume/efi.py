# -*- coding: utf-8 -*-
# =============================================================================
# Polars EFI (Elder's Force Index) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._validate import v_expr, v_pos_int
from polars_ti.utils._volume import (
    align_midpoint_shape,
    change_product_bound,
    change_terms,
    correct_price_volume,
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
    if not exact_volume_mode(mamode):
        corrected &= ~integer_volume
    pv_diff = pl.when(~corrected).then(close_expr).diff(drift) * volume_expr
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

    historical = ma(mamode, close_expr.diff(drift) * volume_expr, length, talib=talib)
    native_midpoint = uses_native_midpoint(mamode, length, talib)
    if native_midpoint:
        efi_expr = align_midpoint_shape(efi_expr, close_expr, volume_expr)

    def both_null(price_type: pl.DataType, amount_type: pl.DataType) -> bool:
        return price_type == amount_type == pl.Null

    select = volume_projection(
        close_expr,
        volume_expr,
        correct_price_volume,
        retain_historical_dtype=both_null if native_midpoint else None,
    )
    efi_expr = select(efi_expr, historical)

    if offset != 0:
        efi_expr = efi_expr.shift(offset)

    return efi_expr.alias(f"EFI_{length}")
