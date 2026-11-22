# -*- coding: utf-8 -*-
# =============================================================================
# Polars THERMO Implementation (Pure Composition)
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.ma import ma
from polars_ti.utils import v_pos_int
from polars_ti.utils._polars import POLARS_2, POLARS_21
from polars_ti.utils._price import integral_prices, wide_price
from polars_ti.utils._price_schema import price_field_projection, shift_materialized_price
from polars_ti.utils._threshold_ma import (
    exact_threshold_mode,
    price_limits,
    price_threshold_average,
    publish_price_threshold,
    retained_average,
    threshold_mode,
)
from polars_ti.utils._validate import v_expr
from polars_ti.utils._volume import integer_carrier, integral_dtype, output_dtype


def _magnitude_bound(high: pl.DataType, low: pl.DataType) -> int:
    high_min, high_max = price_limits(high)
    low_min, low_max = price_limits(low)
    return max(high_max - high_min, low_max - low_min)


def thermo(
    high: IntoExpr,
    low: IntoExpr,
    length: int = 20,
    long: float = 2.0,
    short: float = 0.5,
    mamode: str = "ema",
    asint: bool = True,
    drift: int = 1,
    talib: bool = True,
    offset: int = 0,
) -> pl.Expr:
    """Polars: Elders Thermometer (THERMO)

    Pure composition using pl_ma. Measures price volatility.

    Sources:
        https://www.motivewave.com/studies/elders_thermometer.htm
        https://www.tradingview.com/script/HqvTuEMW-Elder-s-Market-Thermometer-LazyBear/

    Args:
        high: Column name or pl.Expr for 'high'
        low: Column name or pl.Expr for 'low'
        length: The period. Default: 20
        long: The buy factor. Default: 2.0
        short: The sell factor. Default: 0.5
        mamode: MA type. Default: 'ema'
        asint: Return signals as int. Default: True
        drift: The diff period. Default: 1
        talib: Use TA-Lib where the selected MA supports it. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: Struct with thermo, thermo_ma, thermo_long, thermo_short columns.
            Supported integer highs and lows publish thermo in the unsigned
            partner of the wider source. The flags retain their selected
            Int64 or Boolean type.
    """
    high_expr = v_expr(high)
    low_expr = v_expr(low)

    if high_expr is None or low_expr is None:
        return None

    length = v_pos_int(length, "length")
    mode = threshold_mode(mamode)

    def choose_magnitude(high_change: pl.Expr, low_change: pl.Expr) -> pl.Expr:
        return pl.when(high_change < low_change).then(low_change).otherwise(high_change)

    def fields(
        raw: pl.Expr,
        average: pl.Expr,
        precise: pl.Expr | None = None,
        *,
        unresolved: bool = False,
        null_prices: bool = False,
    ) -> pl.Expr:
        long_threshold, short_threshold = average * pl.lit(long), average * pl.lit(short)
        # Polars orders NaN above finite values. It is an unavailable threshold.
        compare = raw if precise is None else raw.cast(pl.Float64)
        long_flag = (compare < long_threshold) & long_threshold.is_not_nan() & long_threshold.is_not_null()
        short_flag = (compare > short_threshold) & short_threshold.is_not_nan() & short_threshold.is_not_null()
        if precise is not None:
            long_flag = pl.coalesce(precise.struct.field("sign_0") < 0, long_flag)
            short_flag = pl.coalesce(precise.struct.field("sign_1") > 0, short_flag)
        if asint:
            long_flag, short_flag = long_flag.cast(pl.Int64), short_flag.cast(pl.Int64)
        terms = (raw, average, long_flag, short_flag)
        if shifted:
            # The average and flags plan concrete types even when the raw
            # magnitude's physical dtype is resolved only during execution.
            if unresolved:
                shifted_raw = shift_materialized_price(raw, offset)
            elif null_prices:
                # A computed Null can publish Float64 under streaming. Keep
                # the input extent and give the offset a physical Null Series.
                shifted_raw = raw.map_batches(
                    lambda term: pl.repeat(None, len(term), dtype=pl.Null, eager=True),
                    return_dtype=pl.Null,
                    is_elementwise=True,
                ).shift(offset)
            else:
                shifted_raw = raw.shift(offset)
            terms = (
                shifted_raw,
                average.shift(offset),
                long_flag.shift(offset),
                short_flag.shift(offset),
            )
        names = ("thermo", "thermo_ma", "thermo_long", "thermo_short")
        return pl.struct(term.alias(name) for term, name in zip(terms, names, strict=True))

    high_change = (high_expr - high_expr.shift(drift)).abs()
    low_change = (low_expr.shift(drift) - low_expr).abs()
    old_raw = choose_magnitude(high_change, low_change)
    old_average = ma(mode, old_raw, length, talib=talib)
    shifted = bool(offset != 0)
    legacy = fields(old_raw, old_average)
    oversized_period = POLARS_21 and any(
        type(period) is int and not -(2**63) <= period < 2**63 for period in (drift, offset)
    )

    def raw_dtype(first: pl.DataType, second: pl.DataType, legacy: pl.DataType) -> pl.DataType:
        if integral_dtype(first) and integral_dtype(second):
            return integer_carrier(0, _magnitude_bound(first, second), pl.Null)
        return legacy

    carrier = output_dtype(high_expr, low_expr, old_raw, raw_dtype)
    high_wide, low_wide = wide_price(high_expr), wide_price(low_expr)
    high_exact = (high_wide - high_wide.shift(drift)).abs().cast(carrier, strict=False)
    low_exact = (low_wide.shift(drift) - low_wide).abs().cast(carrier, strict=False)
    high_move = pl.when(integral_prices(high_expr)).then(high_exact).otherwise(high_change.cast(carrier, strict=False))
    low_move = pl.when(integral_prices(low_expr)).then(low_exact).otherwise(low_change.cast(carrier, strict=False))
    raw = choose_magnitude(high_move, low_move)
    ordinary = fields(raw, ma(mode, raw, length, talib=talib))

    def route(first: pl.DataType, second: pl.DataType) -> str:
        if pl.Unknown in (first, second):
            # Let the native shift validate an oversized period on Unknown inputs.
            return "legacy" if oversized_period else "unresolved"
        if POLARS_2 and shifted and first == second == pl.Null:
            return "null_offset"
        integers = integral_dtype(first) and integral_dtype(second)
        if integers and retained_average(first, second, _magnitude_bound(first, second), mode, length):
            return "retained"
        real_pair = (
            first in (pl.Float32, pl.Float64)
            and integral_dtype(second)
            or second
            in (
                pl.Float32,
                pl.Float64,
            )
            and integral_dtype(first)
        )
        return "ordinary" if integers or real_pair else "legacy"

    branches = {"legacy": legacy, "ordinary": ordinary}
    if POLARS_2:
        if shifted:
            branches["null_offset"] = fields(old_raw, old_average, null_prices=True)

        def unresolved_lag(price: pl.Expr) -> pl.Expr:
            if POLARS_21:
                # Gathering would turn a reduced scalar into a length-one
                # vector and discard its native broadcast within a group.
                return price.pipe_with_dtype(
                    lambda source, dtype: (
                        shift_materialized_price(source, drift)
                        if dtype == pl.Unknown and not source.meta.is_scalar()
                        else source.shift(drift)
                    )
                )
            return shift_materialized_price(price, drift)

        unresolved_raw = choose_magnitude(
            (high_expr - unresolved_lag(high_expr)).abs(),
            (unresolved_lag(low_expr) - low_expr).abs(),
        )
        branches["unresolved"] = fields(unresolved_raw, ma(mode, unresolved_raw, length, talib=talib), unresolved=True)
    if exact_threshold_mode(mode):
        precise = price_threshold_average(raw, mode, length, talib, (long, short))
        branches["retained"] = publish_price_threshold(
            raw, precise, lambda value, state: fields(value, state.struct.field("mean"), state)
        )
    return price_field_projection(
        (high_expr, low_expr), lambda types: route(*types), distinguish_unknown=POLARS_2, **branches
    ).alias(f"THERMO_{length}_{int(long)}_{short}")
