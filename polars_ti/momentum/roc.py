# -*- coding: utf-8 -*-
# =============================================================================
# Polars ROC (Rate of Change) Implementation
# =============================================================================
from numbers import Integral

import polars as pl
import polars.selectors as cs

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._polars import POLARS_2
from polars_ti.utils._price import (
    c_price_array,
    c_wide_return,
    integral_prices,
    legacy_float_array,
    needs_wide_prices,
    wide_price,
)
from polars_ti.utils._price_schema import price_field_projection
from polars_ti.utils._validate import v_expr


def _native_roc(close: pl.Expr, lagged: pl.Expr, scalar: float) -> pl.Expr:
    delta = close - lagged
    product = scalar * delta
    if POLARS_2 and isinstance(scalar, Integral):
        # Nonrepresentable Decimal factors historically became null before
        # multiplication. Other operands must keep Polars' signed-literal rules.
        decimal_product = pl.lit(scalar).cast(pl.dtype_of(product), strict=False) * delta
        product = price_field_projection(
            (delta,),
            lambda types: "decimal" if types[0].is_decimal() else "ordinary",
            decimal=decimal_product,
            ordinary=product,
        )
    legacy = product / lagged
    difference = (wide_price(close) - wide_price(lagged)).cast(pl.Float64)
    denominator = lagged.cast(pl.Float64)
    ratio = difference / denominator

    # An integer zero product had no sign before division. Floating products
    # keep IEEE signs, while exact nonzero differences are scaled after division.
    integer_zero = (
        pl.dtype_of(product).matches(cs.integer())
        & difference.is_not_null()
        & ((difference == 0) | (pl.lit(0) == scalar))
    )
    scaled = pl.when(integer_zero).then(pl.lit(0.0) / denominator).otherwise(ratio * scalar)
    eligible = integral_prices(close)
    # An inactive branch can still cast its values to the legacy Decimal dtype.
    safe_scaled = pl.when(eligible).then(scaled).cast(pl.dtype_of(legacy), strict=False)
    return pl.when(eligible).then(safe_scaled).otherwise(legacy)


def roc(
    close: IntoExpr,
    length: int = 10,
    scalar: float = 100.0,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Rate of Change (ROC)

    Measures percent change in price.
    ROC = scalar * (close - close[n]) / close[n]

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Lookback period. Default: 10
        scalar: Magnification factor. Default: 100
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: ROC expression
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    close_expr = v_expr(close)
    if close_expr is None:
        return None

    _use_talib = Imports["talib"] and v_talib(talib) and length > 1
    _length = length
    _scalar = scalar

    if _use_talib:

        def compute_roc(s: pl.Series) -> pl.Series:
            from talib import ROC as TALIB_ROC

            if needs_wide_prices(s):
                result = c_wide_return(s, _length, TALIB_ROC, percentage=True)
            else:
                arr = legacy_float_array(s)
                result = c_price_array(TALIB_ROC, (arr,), timeperiod=_length)
            # TA-Lib ROC hardcodes scalar=100; rescale so user ``scalar`` is
            # honoured. At scalar=100 this is an exact *1.0 no-op.
            return pl.Series(result * (_scalar / 100.0))

        roc_expr = close_expr.map_batches(compute_roc, return_dtype=pl.Float64, is_elementwise=False)
    else:
        roc_expr = _native_roc(close_expr, close_expr.shift(length), scalar)

    if offset != 0:
        roc_expr = roc_expr.shift(offset)

    return roc_expr.alias(f"ROC_{length}")
