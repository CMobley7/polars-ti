# -*- coding: utf-8 -*-
# =============================================================================
# Polars AD (Accumulation/Distribution) Implementation
# =============================================================================
import polars as pl
import numpy as np

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._math import non_zero_range
from polars_ti.utils._price import (
    as_c_prices,
    c_first_row,
    c_price_result,
    integral_prices,
    money_flow_numerator,
    needs_wide_prices,
    price_difference,
)
from polars_ti.utils._validate import v_expr


def _ad_c_exact(frame: pl.DataFrame) -> pl.Series:
    names = ("high", "low", "close", "volume")
    source = as_c_prices(frame, names)
    high, low, close, volume = (pl.col(name) for name in names)
    start = c_first_row(source, *names)
    width = price_difference(high, low)
    partial = price_difference(close, low) - price_difference(high, close)
    numerator = (
        pl.when(integral_prices(high, low, close)).then(money_flow_numerator(high, low, close)).otherwise(partial)
    )
    # C skips a nonpositive or unavailable range but propagates a missing
    # close or volume when the range is positive.
    present = pl.int_range(pl.len()) >= start
    flow = (
        pl.when(present & width.is_not_nan() & (width > 0))
        .then((numerator / width * volume).fill_null(float("nan")))
        .otherwise(0.0)
    )
    return c_price_result(source, pl.when(present).then(flow.cum_sum()))


def ad(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    volume: IntoExpr,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Accumulation/Distribution (AD)

    Accumulation/Distribution indicator utilizes the relative position
    of the close to its High-Low range with volume then accumulated.

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        volume: Column name or pl.Expr for 'volume'
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: AD expression
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)
    volume_expr = v_expr(volume)

    if any(e is None for e in [high_expr, low_expr, close_expr, volume_expr]):
        return None

    _use_talib = Imports["talib"] and v_talib(talib)

    if _use_talib:

        def compute_ad(df: pl.DataFrame) -> pl.Series:
            from talib import AD as TALIB_AD

            if df.is_empty():
                return pl.Series([], dtype=pl.Float64)
            high, low, close = (df[name] for name in ("high", "low", "close"))
            if needs_wide_prices(high, low) or needs_wide_prices(close, low) or needs_wide_prices(high, close):
                return _ad_c_exact(df)
            h = high.to_numpy().astype(np.float64)
            l = low.to_numpy().astype(np.float64)
            c = close.to_numpy().astype(np.float64)
            v = df["volume"].to_numpy().astype(np.float64)
            result = TALIB_AD(h, l, c, v)
            return pl.Series("AD", result)

        # Need struct to pass multiple columns
        ad_expr = pl.struct(
            [
                high_expr.alias("high"),
                low_expr.alias("low"),
                close_expr.alias("close"),
                volume_expr.alias("volume"),
            ]
        ).map_batches(lambda s: compute_ad(s.struct.unnest()), return_dtype=pl.Float64)
    else:
        # Pure Polars: AD = cumsum(volume * (2*close - high - low) / (high - low))
        hl_range_safe = non_zero_range(high_expr, low_expr)
        clv = money_flow_numerator(high_expr, low_expr, close_expr) / hl_range_safe
        flow = clv * volume_expr
        started = flow.is_finite().fill_null(False).cum_max()
        accumulated = pl.when(started).then(flow).otherwise(0.0).cum_sum()
        ad_expr = pl.when(started).then(accumulated).otherwise(float("nan"))

    if offset != 0:
        ad_expr = ad_expr.shift(offset)

    return ad_expr.alias("AD")
