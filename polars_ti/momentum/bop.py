# -*- coding: utf-8 -*-
# =============================================================================
# Polars BOP (Balance of Power) Implementation
# =============================================================================
from numbers import Integral

import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._prefix import run_after_prefix
from polars_ti.utils._price import (
    as_c_prices,
    c_price_result,
    integral_prices,
    legacy_float_array,
    needs_wide_prices,
    price_difference,
    wide_price,
)
from polars_ti.utils._validate import v_expr

# The largest eligible body is UInt64 max minus Int64 min.
_MAX_EXACT_SCALAR = (2**127 - 1) // (3 * 2**63 - 1)


def bop(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 1.0,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Balance of Power (BOP)

    Measures market strength of buyers vs sellers.
    BOP = scalar * (close - open) / (high - low). A flat bar with
    finite OHLC has a balance of zero.

    Args:
        open_: Column name or pl.Expr for 'open' prices
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        scalar: Magnification factor. Default: 1.0
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result. Default: 0

    Returns:
        pl.Expr: BOP expression
    """
    import numpy as np

    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    open_expr = v_expr(open_)
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    _use_talib = Imports["talib"] and v_talib(talib)

    if _use_talib:

        def compute_bop(df: pl.DataFrame) -> pl.Series:
            from talib import BOP as TALIB_BOP

            names = ("open", "high", "low", "close")
            open_price, high, low, close = (df[name] for name in names)
            if needs_wide_prices(high, low) or needs_wide_prices(close, open_price):
                open_col, high_col, low_col, close_col = (pl.col(name) for name in names)
                price_range = price_difference(high_col, low_col)
                ratio = price_difference(close_col, open_col) / price_range
                valid = pl.all_horizontal(pl.col(name).is_finite() for name in names)
                exact = pl.when(valid).then(pl.when(price_range <= 0).then(0.0).otherwise(ratio) * scalar)
                return c_price_result(as_c_prices(df, names), exact)
            o = legacy_float_array(open_price)
            h = legacy_float_array(high)
            l = legacy_float_array(low)
            c = legacy_float_array(close)
            result = run_after_prefix((o, h, l, c), lambda arrays: (TALIB_BOP(*arrays),))[0]
            result[~(np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c))] = np.nan
            # TA-Lib BOP is fixed at scalar=1.0; honor a non-default scalar with a
            # linear rescale (BOP = scalar * (close - open) / (high - low)).
            if scalar != 1.0:
                result = result * scalar
            return pl.Series("BOP", result)

        bop_expr = pl.struct(
            [
                open_expr.alias("open"),
                high_expr.alias("high"),
                low_expr.alias("low"),
                close_expr.alias("close"),
            ]
        ).map_batches(lambda s: compute_bop(s.struct.unnest()), return_dtype=pl.Float64)
    else:
        scaled_body = scalar * (close_expr - open_expr)
        legacy = scaled_body / (high_expr - low_expr)
        target = pl.dtype_of(legacy)
        price_range = price_difference(high_expr, low_expr, dtype_from=legacy)
        if isinstance(scalar, Integral):
            if type(scalar) is int and not 0 <= scalar <= 127:
                # A unit scale keeps typed-null coercion and the narrow body carrier. The numerator
                # below applies the full integer scale before its final rounding.
                target = pl.dtype_of((1 * (close_expr - open_expr)) / (high_expr - low_expr))
            exact_body = wide_price(close_expr) - wide_price(open_expr)
            if abs(int(scalar)) <= _MAX_EXACT_SCALAR:
                product = exact_body * pl.lit(int(scalar), dtype=pl.Int128)
            else:
                product = exact_body.cast(pl.Float64) * pl.lit(scalar).cast(pl.Float64)
            # The public dtype can be narrower than the scaled numerator.
            exact_ratio = (product.cast(pl.Float64) / price_range.cast(pl.Float64)).cast(target)
            ratio = (
                pl.when(integral_prices(close_expr, open_expr)).then(exact_ratio).otherwise(scaled_body / price_range)
            )
        else:
            body = price_difference(close_expr, open_expr, dtype_from=scaled_body)
            ratio = scalar * body / price_range
        valid = high_expr.is_finite() & low_expr.is_finite() & close_expr.is_finite() & open_expr.is_finite()
        bop_expr = (
            pl.when(valid).then(pl.when(price_range == 0).then(0.0).otherwise(ratio)).otherwise(None).cast(target)
        )

    if offset != 0:
        bop_expr = bop_expr.shift(offset)

    return bop_expr.alias("BOP")
