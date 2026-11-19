# -*- coding: utf-8 -*-
# =============================================================================
# Polars True Range Implementation (Pure Native Polars)
# =============================================================================
import polars as pl
import numpy as np

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import (
    as_c_prices,
    c_first_row,
    c_price_result,
    integral_prices,
    needs_wide_prices,
    price_difference,
    wide_price,
)
from polars_ti.utils._validate import v_expr


def _maximum_range(high: pl.Expr, low: pl.Expr, previous: pl.Expr) -> pl.Expr:
    legacy = pl.max_horizontal(high - low, (high - previous).abs(), (previous - low).abs())
    target = pl.dtype_of(pl.when(pl.lit(True)).then(legacy).otherwise(float("nan")))
    wide_high, wide_low, wide_previous = (wide_price(price) for price in (high, low, previous))
    exact = pl.max_horizontal(wide_high - wide_low, (wide_high - wide_previous).abs(), (wide_previous - wide_low).abs())
    mixed = pl.max_horizontal(
        price_difference(high, low),
        price_difference(high, previous, absolute=True),
        price_difference(previous, low, absolute=True),
    )
    return pl.when(integral_prices(high, low, previous)).then(exact.cast(target)).otherwise(mixed.cast(target))


def true_range(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    drift: int = 1,
    talib: bool = True,
    offset: int = 0,
) -> pl.Expr:
    """Polars: True Range

    Uses pure native Polars expressions.

    An method to expand a classical range (high minus low) to include
    possible gap scenarios.

    Formula: TR = max(High - Low, |High - Prev Close|, |Prev Close - Low|)

    Sources:
        https://www.macroption.com/true-range/

    Args:
        high: Column name or pl.Expr for 'high'
        low: Column name or pl.Expr for 'low'
        close: Column name or pl.Expr for 'close'
        drift: Shift period for previous close. Default: 1
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: True Range expression
    """
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if high_expr is None or low_expr is None or close_expr is None:
        return None

    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    if Imports["talib"] and v_talib(talib) and drift == 1:

        def compute_tr(struct: pl.Series) -> pl.Series:
            from talib import TRANGE

            names = ("h", "l", "c")
            frame = struct.struct.unnest()
            high, low, close = (frame[name] for name in names)
            if needs_wide_prices(high, low) or needs_wide_prices(high, close) or needs_wide_prices(close, low):
                source = as_c_prices(frame, names)
                high_col, low_col, close_col = (pl.col(name).fill_nan(None) for name in names)
                start = c_first_row(source, *names)
                valid = (pl.int_range(pl.len()) > start) & high_col.is_not_null() & low_col.is_not_null()
                exact = pl.when(valid).then(_maximum_range(high_col, low_col, close_col.shift()))
                return c_price_result(source, exact)
            return pl.Series(TRANGE(*(price.to_numpy().astype(np.float64) for price in (high, low, close))))

        result = pl.struct(high_expr.alias("h"), low_expr.alias("l"), close_expr.alias("c")).map_batches(
            compute_tr, return_dtype=pl.Float64
        )
    else:
        prev_close = close_expr.shift(drift)
        valid = high_expr.is_finite() & low_expr.is_finite() & prev_close.is_finite()
        result = pl.when(valid).then(_maximum_range(high_expr, low_expr, prev_close)).otherwise(float("nan"))

    if offset != 0:
        result = result.shift(offset)

    return result.alias(f"TRUERANGE_{drift}")
