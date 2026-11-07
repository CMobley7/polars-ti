# -*- coding: utf-8 -*-
# =============================================================================
# Polars BOP (Balance of Power) Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._prefix import run_after_prefix
from polars_ti.utils._validate import v_expr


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

            o = df["open"].to_numpy().astype(np.float64)
            h = df["high"].to_numpy().astype(np.float64)
            l = df["low"].to_numpy().astype(np.float64)
            c = df["close"].to_numpy().astype(np.float64)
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
        price_range = high_expr - low_expr
        body = close_expr - open_expr
        valid = high_expr.is_finite() & low_expr.is_finite() & close_expr.is_finite() & open_expr.is_finite()
        bop_expr = (
            pl.when(valid)
            .then(pl.when(price_range == 0).then(0.0).otherwise(scalar * body / price_range))
            .otherwise(None)
        )

    if offset != 0:
        bop_expr = bop_expr.shift(offset)

    return bop_expr.alias("BOP")
