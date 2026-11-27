# -*- coding: utf-8 -*-
# =============================================================================
# Polars THERMO Implementation (Pure Composition)
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.ma import ma
from polars_ti.utils import v_pos_int
from polars_ti.utils._polars import POLARS_2, POLARS_21, POLARS_MAJOR_MINOR
from polars_ti.utils._price import integral_prices, wide_price
from polars_ti.utils._price_schema import price_field_projection, shift_materialized_price
from polars_ti.utils._threshold_ma import (
    Factor,
    exact_threshold_mode,
    linreg_literal_needs_original,
    linreg_options,
    linreg_signs,
    linreg_wide_pair,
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
    observed_asint = False

    def choose_magnitude(high_change: pl.Expr, low_change: pl.Expr) -> pl.Expr:
        return pl.when(high_change < low_change).then(low_change).otherwise(high_change)

    def fields(
        raw: pl.Expr,
        average: pl.Expr,
        precise: pl.Expr | None = None,
        *,
        unresolved: bool = False,
        null_prices: bool = False,
        as_int: bool | None = None,
        shifted_raw: pl.Expr | None = None,
    ) -> pl.Expr:
        nonlocal observed_asint
        long_threshold, short_threshold = average * pl.lit(long), average * pl.lit(short)
        # Polars orders NaN above finite values. It is an unavailable threshold.
        compare = raw if precise is None or mode == "linreg" else raw.cast(pl.Float64)
        long_flag = (compare < long_threshold) & long_threshold.is_not_nan() & long_threshold.is_not_null()
        short_flag = (compare > short_threshold) & short_threshold.is_not_nan() & short_threshold.is_not_null()
        if precise is not None:
            long_flag = pl.coalesce(precise.struct.field("sign_0") < 0, long_flag)
            short_flag = pl.coalesce(precise.struct.field("sign_1") > 0, short_flag)
        if as_int is None:
            as_int = observed_asint = bool(asint)
        if as_int:
            long_flag, short_flag = long_flag.cast(pl.Int64), short_flag.cast(pl.Int64)
        terms = (raw, average, long_flag, short_flag)
        if shifted:
            # The average and flags plan concrete types even when the raw
            # magnitude's physical dtype is resolved only during execution.
            if shifted_raw is None:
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
    ordinary_avg = ma(mode, raw, length, talib=talib)
    ordinary = fields(raw, ordinary_avg)
    # Alternate LINREG projections reuse the ordinary representation decision.
    ordinary_asint = observed_asint

    def route(first: pl.DataType, second: pl.DataType) -> str:
        if pl.Unknown in (first, second):
            # Let the native shift validate an oversized period on Unknown inputs.
            return "legacy" if oversized_period else "unresolved"
        if POLARS_2 and shifted and first == second == pl.Null:
            return "null_offset"
        integers = integral_dtype(first) and integral_dtype(second)
        if linreg and linreg_wide_pair(first, second):
            return "linreg"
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

        high_lag = unresolved_lag(high_expr)
        low_lag = unresolved_lag(low_expr)
        high_movement = (high_expr - high_lag).abs()
        low_movement = (low_lag - low_expr).abs()
        if POLARS_MAJOR_MINOR >= (2, 2) and not oversized_period:

            def choose_unresolved(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
                (high_price, high_type), (previous_high, _), (previous_low, _), (low_price, low_type) = operands
                movement = (high_price - previous_high).abs()
                fallback = high_movement
                if high_type == pl.Unknown and low_type == pl.Int8 and not high_price.meta.is_scalar():
                    # Materialize this mixed-width movement before partition selection.
                    movement = movement.shift(0)
                    fallback = fallback.shift(0)
                return pl.when(movement < (previous_low - low_price).abs()).then(low_movement).otherwise(fallback)

            # Resolve the comparison operands once in their original order.
            unresolved_raw = pl.pipe_with_dtype([high_expr, high_lag, low_lag, low_expr], choose_unresolved)
        else:
            unresolved_raw = choose_magnitude(high_movement, low_movement)
        branches["unresolved"] = fields(unresolved_raw, ma(mode, unresolved_raw, length, talib=talib), unresolved=True)
    ratios: tuple[Factor | None, ...] = ()
    if mode == "linreg" and length >= 2 and not any(map(linreg_literal_needs_original, (long, short))):
        ratios = (linreg_options(long, polars_literal=True), linreg_options(short, polars_literal=True))
    linreg = any(ratio is not None for ratio in ratios)
    if linreg:
        signs = linreg_signs(raw, length, ratios)
        if None in ratios:
            # The original struct must be evaluated by the outer query. In
            # particular, projections still validate both caller literals.
            def mixed_fields(original: pl.Expr, signs: pl.Expr) -> pl.Expr:
                average = original.struct.field("thermo_ma")
                signals = []
                for index, name in enumerate(("thermo_long", "thermo_short")):
                    flag = original.struct.field(name)
                    if ratios[index] is not None:
                        sign = signs.struct.field(f"sign_{index}")
                        exact = sign < 0 if index == 0 else sign > 0
                        if shifted:
                            exact = exact.shift(offset)
                        exact = pl.when(average.is_finite()).then(exact).otherwise(None)
                        if ordinary_asint:
                            exact = exact.cast(pl.Int64)
                        flag = pl.coalesce(exact, flag)
                    signals.append(flag.alias(name))
                return pl.struct(original.struct.field("thermo"), average, *signals)

            branches["linreg"] = publish_price_threshold(ordinary, signs, mixed_fields, dtype=pl.dtype_of(ordinary))
        else:
            state = pl.struct(ordinary_avg.alias("mean"), signs.alias("signs"))

            def flag_fields(value: pl.Expr, bundle: pl.Expr) -> pl.Expr:
                published = bundle.struct.field("mean")
                ready = pl.when(published.is_finite()).then(bundle.struct.field("signs")).otherwise(None)
                if shifted:
                    return fields(
                        value.struct.field("raw"),
                        published,
                        ready,
                        as_int=ordinary_asint,
                        shifted_raw=value.struct.field("shifted"),
                    )
                return fields(value, published, ready, as_int=ordinary_asint)

            # Validate the raw offset in the caller's engine before the average
            # is evaluated. The callback publishes the already shifted raw field.
            observed = pl.struct(raw.shift(offset).alias("shifted"), raw.alias("raw")) if shifted else raw
            branches["linreg"] = publish_price_threshold(observed, state, flag_fields, dtype=pl.dtype_of(ordinary))
    if exact_threshold_mode(mode):
        precise = price_threshold_average(raw, mode, length, talib, (long, short))
        branches["retained"] = publish_price_threshold(
            raw, precise, lambda value, state: fields(value, state.struct.field("mean"), state)
        )
    return price_field_projection(
        (high_expr, low_expr), lambda types: route(*types), distinguish_unknown=POLARS_2, **branches
    ).alias(f"THERMO_{length}_{int(long)}_{short}")
