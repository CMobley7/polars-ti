# -*- coding: utf-8 -*-
# =============================================================================
# Polars ROCP (Rate of Change Percentage) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import (
    c_price_array,
    c_wide_return,
    integral_prices,
    legacy_float_array,
    needs_wide_prices,
    wide_price,
)
from polars_ti.utils._validate import v_expr


def rocp(
    close: IntoExpr,
    length: int = 10,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Rate of Change Percentage (ROCP)

    Measures the percent change in price over a period, expressed as a ratio
    (not multiplied by 100).

    ROCP = (close - close[n]) / close[n]

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Lookback period. Default: 10
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: ROCP expression
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    close_expr = v_expr(close)
    if close_expr is None:
        return None

    _use_talib = Imports["talib"] and v_talib(talib) and length > 1
    _length = length

    if _use_talib:

        def compute_rocp(s: pl.Series) -> pl.Series:
            from talib import ROCP as TALIB_ROCP

            if needs_wide_prices(s):
                return pl.Series(c_wide_return(s, _length, TALIB_ROCP))
            arr = legacy_float_array(s)
            return pl.Series(c_price_array(TALIB_ROCP, (arr,), timeperiod=_length))

        rocp_expr = close_expr.map_batches(compute_rocp, return_dtype=pl.Float64, is_elementwise=False)
    else:
        shifted = close_expr.shift(length)
        difference = close_expr - shifted
        eligible = integral_prices(close_expr)
        exact = wide_price(close_expr) - wide_price(shifted)
        safe_difference = pl.when(eligible).then(exact).cast(pl.dtype_of(difference / 1))
        numerator = pl.when(eligible).then(safe_difference).otherwise(difference)
        # Keep the final division outside the selection for the native Null dtype.
        rocp_expr = numerator / shifted

    if offset != 0:
        rocp_expr = rocp_expr.shift(offset)

    return rocp_expr.alias(f"ROCP_{length}")
