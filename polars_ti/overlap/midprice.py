# -*- coding: utf-8 -*-
# =============================================================================
# Polars MIDPRICE Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils._price import (
    c_period,
    c_price_array,
    c_rolling_midpoint,
    legacy_float_array,
    needs_wide_prices,
    price_average,
)
from polars_ti.utils._validate import v_expr


def midprice(
    high: IntoExpr,
    low: IntoExpr,
    length: int = 2,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Midprice (average of rolling high and low)

    Eligible integer extrema are averaged after widening their sum. The
    accelerated route returns Float64 and pads offsets with NaN.

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        length: Rolling window period. Default: 2
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: MIDPRICE expression
    """
    high_expr = v_expr(high)
    low_expr = v_expr(low)

    if Imports["talib"] and talib:

        def compute_midprice(struct: pl.Series) -> pl.Series:
            from talib import MIDPRICE

            frame = struct.struct.unnest()
            high, low = frame["h"], frame["l"]
            if needs_wide_prices(high, low):
                effective = c_period(length, MIDPRICE, 2, default=14)
                result = c_rolling_midpoint(frame, "h", "l", effective)
            else:
                result = pl.Series(c_price_array(MIDPRICE, (legacy_float_array(high), legacy_float_array(low)), length))
            return result.shift(offset, fill_value=float("nan")) if offset != 0 else result

        return (
            pl.struct(
                [
                    high_expr.alias("h"),
                    low_expr.alias("l"),
                ]
            )
            .map_batches(compute_midprice, return_dtype=pl.Float64)
            .alias(f"MIDPRICE_{length}")
        )
    else:
        lowest_low = low_expr.rolling_min(length)
        highest_high = high_expr.rolling_max(length)
        result = price_average(lowest_low, highest_high)
        if offset != 0:
            result = result.shift(offset)
        return result.alias(f"MIDPRICE_{length}")
