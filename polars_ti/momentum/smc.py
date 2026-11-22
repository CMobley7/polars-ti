# -*- coding: utf-8 -*-
# =============================================================================
# Polars Implementation
# =============================================================================
from sys import float_info as sflt

import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.ma import ma
from polars_ti.utils._polars import POLARS_2
from polars_ti.utils._price import wide_price
from polars_ti.utils._price_schema import price_field_projection, shift_materialized_price
from polars_ti.utils._threshold_ma import (
    exact_threshold_mode,
    linreg_options,
    linreg_period,
    linreg_signs,
    linreg_wide_pair,
    price_limits,
    price_threshold_average,
    publish_price_threshold,
    retained_average,
    threshold_mode,
)
from polars_ti.utils._volume import integer_carrier, integral_dtype, output_dtype


def smc(
    open_: IntoExpr = "open",
    high: IntoExpr = "high",
    low: IntoExpr = "low",
    close: IntoExpr = "close",
    abr_length: int = 14,
    close_length: int = 50,
    vol_length: int = 20,
    percent: int = 5,
    vol_ratio: float | pl.Expr = 1.5,
    asint: bool = True,
    mamode: str = "sma",
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Smart Money Concept (SMC)

    The Smart Money concept combines several techniques to identify significant
    price movements that might indicate 'smart money' actions. It uses candlestick
    patterns, moving averages, and imbalance calculations.

    Sources:
        https://www.tradingview.com/script/CnB3fSph-Smart-Money-Concepts-LuxAlgo/

    Args:
        open_ (IntoExpr): Column name or expression for open. Default: "open"
        high (IntoExpr): Column name or expression for high. Default: "high"
        low (IntoExpr): Column name or expression for low. Default: "low"
        close (IntoExpr): Column name or expression for close. Default: "close"
        abr_length (int): Average Bar Range (abr) window length. Default: 14
        close_length (int): The moving average length for 'close'. Default: 50
        vol_length (int): The length for calculating volatility. Default: 20
        percent (int): Percent of wick that exceeds the body. Default: 5
        vol_ratio (float | pl.Expr): Volatility threshold multiplier. An
            expression is evaluated in the caller's query using the published
            moving average. Default: 1.5
        asint (bool): Keep results numerical instead of boolean. Default: True
        mamode (str): See pl_ma(). Default: 'sma'
        talib (bool): If TA Lib is installed and talib is True, uses TA Lib.
            Default: True
        offset (int): How many periods to offset the result. Default: 0

    Returns:
        pl.Expr: Struct expression with columns:
            SMChv - High Volatility flag
            SMCbf - Bottom Imbalance Flag
            SMCbi - Bottom Imbalance Value
            SMCbp - Bottom Imbalance Percent
            SMCtf - Top Imbalance Flag
            SMCti - Top Imbalance Value
            SMCtp - Top Imbalance Percent

        Supported integer high and low inputs publish both imbalance values in
        the smallest signed dtype that fits their declared difference range.
    """
    # Handle swapping if close_length < abr_length
    if close_length < abr_length:
        abr_length, close_length = close_length, abr_length

    _props = f"_{abr_length}_{close_length}_{vol_length}_{percent}"
    eps = sflt.epsilon

    # Convert inputs to expressions
    open_col = pl.col(open_) if isinstance(open_, str) else open_
    high_col = pl.col(high) if isinstance(high, str) else high
    low_col = pl.col(low) if isinstance(low, str) else low
    close_col = pl.col(close) if isinstance(close, str) else close

    # Body calculations
    body_high = pl.max_horizontal(open_col, close_col)
    body_low = pl.min_horizontal(open_col, close_col)
    body = body_high - body_low + eps

    mode = threshold_mode(mamode)
    observed_asint = False

    def imbalance_limits(first: pl.DataType, second: pl.DataType) -> tuple[int, int]:
        high_min, high_max = price_limits(first)
        low_min, low_max = price_limits(second)
        return low_min - high_max, low_max - high_min

    def imbalance_type(first: pl.DataType, second: pl.DataType, _: pl.DataType) -> pl.DataType:
        minimum, maximum = imbalance_limits(first, second)
        return integer_carrier(minimum, maximum, pl.Null, signed=True)

    def fields(
        high_price: pl.Expr,
        low_price: pl.Expr,
        abr: pl.Expr,
        high_volatility: pl.Expr,
        carrier: pl.DataTypeExpr | None = None,
        *,
        unresolved: bool = False,
        as_int: bool | None = None,
    ) -> pl.Expr:
        nonlocal observed_asint

        def imbalance(change: pl.Expr) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
            if carrier is None:
                percent = 100.0 * change / abr
                return (change > 0) & (percent > 1), change, percent
            numerator = change * 100
            percent = numerator / abr
            # A published percentage can round to one on either side of the
            # exact threshold. Keep the original IEEE test when ABR is zero.
            exceeds = pl.when(abr > 0).then(numerator > abr).otherwise(percent > 1)
            return (change > 0) & exceeds, change.cast(carrier), percent

        high_lag = shift_materialized_price(high_price, 2) if unresolved else high_price.shift(2)
        low_lag = shift_materialized_price(low_price, 2) if unresolved else low_price.shift(2)
        bottom_flag, bottom, bottom_pct = imbalance(low_price - high_lag)
        top_flag, top, top_pct = imbalance(low_lag - high_price)
        if as_int is None:
            as_int = observed_asint = bool(asint)
        if as_int:
            high_volatility = high_volatility.cast(pl.Int64)
            bottom_flag, top_flag = bottom_flag.cast(pl.Int64), top_flag.cast(pl.Int64)
        terms = (high_volatility, bottom_flag, bottom, bottom_pct, top_flag, top, top_pct)

        def publish(term: pl.Expr, name: str) -> pl.Expr:
            # Flags already have a concrete dtype for the legacy shift and fill.
            if unresolved and name in {"SMCbi", "SMCbp", "SMCti", "SMCtp"}:
                if shifted:
                    term = shift_materialized_price(term, offset)
                # Fill positions to keep the materialized numeric dtype.
                index = pl.when(term.is_not_null()).then(pl.int_range(term.len()))
                return term.gather(index.forward_fill().backward_fill())
            if shifted:
                term = term.shift(offset)
            return term.forward_fill().backward_fill()

        names = ("SMChv", "SMCbf", "SMCbi", "SMCbp", "SMCtf", "SMCti", "SMCtp")
        return pl.struct(publish(term, name).alias(f"{name}{_props}") for term, name in zip(terms, names, strict=True))

    legacy_abr = high_col.rolling_max(window_size=abr_length) - low_col.rolling_min(window_size=abr_length)
    hld = high_col - low_col + eps
    legacy_volatility = hld > (vol_ratio * ma(mode, hld, vol_length, talib=talib))
    shifted = bool(offset != 0)
    legacy = fields(high_col, low_col, legacy_abr, legacy_volatility)

    def batch_abr(prices: list[pl.Series]) -> pl.Series:
        high, low = prices
        abr = high.rolling_max(window_size=abr_length) - low.rolling_min(window_size=abr_length)
        return abr.cast(pl.Float64)

    high_wide, low_wide = wide_price(high_col), wide_price(low_col)
    exact_abr = high_wide.rolling_max(window_size=abr_length) - low_wide.rolling_min(window_size=abr_length)
    price_range = high_wide - low_wide
    real_range = price_range.cast(pl.Float64) + eps
    carrier = output_dtype(high_col, low_col, high_col, imbalance_type)
    ordinary_period = int(vol_length) if mode == "ema" else vol_length
    ordinary_avg = ma(mode, real_range, ordinary_period, talib=talib)
    ordinary = fields(high_wide, low_wide, exact_abr, real_range > (vol_ratio * ordinary_avg), carrier)
    # Alternate LINREG projections reuse the ordinary representation decision.
    ordinary_asint = observed_asint

    branches = {"legacy": legacy, "ordinary": ordinary}
    if POLARS_2:
        # The streamed rolling node needs a concrete dtype even though the
        # observed range can be evaluated in the original physical type.
        unresolved_abr = pl.map_batches([high_col, low_col], batch_abr, return_dtype=pl.Float64)
        branches["unresolved"] = fields(high_col, low_col, unresolved_abr, legacy_volatility, unresolved=True)
    linreg = False
    if mode == "linreg" and linreg_period(vol_length):
        ratio = linreg_options(vol_ratio)
        linreg = ratio is not None
        if ratio is not None:
            signs = linreg_signs(price_range, vol_length, (ratio,), effective_epsilon=True)
            state = pl.struct(ordinary_avg.alias("mean"), signs.alias("signs"))

            def flag(value: pl.Expr, bundle: pl.Expr) -> pl.Expr:
                published = bundle.struct.field("mean")
                sign = bundle.struct.field("signs").struct.field("sign_0")
                certified = pl.when(published.is_finite()).then(sign > 0)
                return pl.coalesce(certified, value > (vol_ratio * published))

            hv = publish_price_threshold(real_range, state, flag)
            branches["linreg"] = fields(high_wide, low_wide, exact_abr, hv, carrier, as_int=ordinary_asint)
    if exact_threshold_mode(mode):
        # The original binary64 operation changes only four integral ranges.
        # Keep that effective epsilon in the retained state.
        scale = 1 << 52
        scaled_range = price_range * scale + price_range.is_between(-2, 1).cast(pl.Int128)
        if isinstance(vol_ratio, pl.Expr):
            # Factor expressions depend on the caller's columns and group context.
            precise = price_threshold_average(scaled_range, mode, vol_length, talib, (), scale=scale)
            high_volatility = real_range > (vol_ratio * precise.struct.field("mean"))
        else:
            scalar = vol_ratio
            precise = price_threshold_average(scaled_range, mode, vol_length, talib, (scalar,), scale=scale)

            def volatility_flag(value: pl.Expr, state: pl.Expr) -> pl.Expr:
                return pl.coalesce(state.struct.field("sign_0") > 0, value > (scalar * state.struct.field("mean")))

            high_volatility = publish_price_threshold(real_range, precise, volatility_flag)
        branches["retained"] = fields(high_wide, low_wide, exact_abr, high_volatility, carrier)

    def route(first: pl.DataType, second: pl.DataType) -> str:
        if POLARS_2:
            # The original offset publishes Null in a group. Positional
            # indexing is only needed when its values need to be carried.
            if shifted and first == second == pl.Null:
                return "legacy"
            if pl.Unknown in (first, second) or pl.Null in (first, second):
                return "unresolved"
        if not (integral_dtype(first) and integral_dtype(second)):
            return "legacy"
        if linreg and linreg_wide_pair(first, second):
            return "linreg"
        bound = max(map(abs, imbalance_limits(first, second))) + 1
        return "retained" if retained_average(first, second, bound, mode, vol_length) else "ordinary"

    return price_field_projection(
        (high_col, low_col), lambda types: route(*types), distinguish_unknown=POLARS_2 and shifted, **branches
    ).alias(f"SMC{_props}")
