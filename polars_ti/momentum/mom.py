# -*- coding: utf-8 -*-
from numba import njit

from polars_ti.utils._numba import nb_idiff


@njit(cache=True)
def nb_mom(x, n):
    return nb_idiff(x, n)


# =============================================================================
# Polars MOM (Momentum) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils import v_pos_int
from polars_ti.utils._price import (
    c_period,
    c_price_array,
    c_price_result,
    legacy_float_array,
    needs_wide_prices,
    price_difference,
)
from polars_ti.utils._validate import v_expr


def mom(
    close: IntoExpr,
    length: int = 10,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Momentum (MOM)

    Measures speed of price movement.
    MOM = close - close[n periods ago]. Integer prices return a real-valued difference.

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Lookback period. Default: 10
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: MOM expression
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    close_expr = v_expr(close)
    if close_expr is None:
        return None
    length = v_pos_int(length, "length")

    _use_talib = Imports["talib"] and v_talib(talib) and length > 1
    _length = length

    if _use_talib:

        def compute_mom(s: pl.Series) -> pl.Series:
            from talib import MOM as TALIB_MOM

            if needs_wide_prices(s):
                effective = c_period(_length, TALIB_MOM, 1)
                source = pl.col("price")
                return c_price_result(s.alias("price").to_frame(), price_difference(source, source.shift(effective)))
            arr = legacy_float_array(s)
            result = c_price_array(TALIB_MOM, (arr,), timeperiod=_length)
            return pl.Series(result)

        mom_expr = close_expr.map_batches(compute_mom, return_dtype=pl.Float64)
    else:
        # Pure Polars: MOM = close - close.shift(length)
        mom_expr = price_difference(close_expr, close_expr.shift(length))

    if offset != 0:
        mom_expr = mom_expr.shift(offset)

    return mom_expr.alias(f"MOM_{length}")
