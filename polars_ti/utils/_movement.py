"""Scope exact price movement to eligible input dtypes."""

from math import isfinite
from operator import gt, lt

import polars as pl

from polars_ti.utils._price import integral_prices, wide_price


def movement_integer(price: pl.Expr, eligible: pl.Expr) -> pl.Expr:
    """Widen the eligible values before arithmetic."""
    return wide_price(pl.when(eligible).then(price))


def movement_result(eligible: pl.Expr, exact: pl.Expr, legacy: pl.Expr) -> pl.Expr:
    """Select exact results and retain the original output dtype."""
    # An inactive cast can reject a value even before the selection runs.
    safe = pl.when(eligible).then(exact).cast(pl.dtype_of(legacy), strict=False)
    return pl.when(eligible).then(safe).otherwise(legacy)


def _scaled_comparison(left: pl.Expr, right: pl.Expr, factor: float, rising: bool) -> pl.Expr:
    """Compare integral prices against the exact observed binary64 factor."""
    numerator, denominator = factor.as_integer_ratio()
    compare = gt if rising else lt
    # The source magnitude is below 2**64. These factors leave room in Int128.
    if max(abs(numerator).bit_length(), denominator.bit_length()) <= 63:
        return compare(left * pl.lit(denominator, dtype=pl.Int128), right * pl.lit(numerator, dtype=pl.Int128))

    def compare_batch(operands: pl.Series) -> pl.Series:
        current: list[int | None] = operands.struct.field("current").to_list()
        previous: list[int | None] = operands.struct.field("previous").to_list()
        result = [
            compare(value * denominator, lag * numerator) if value is not None and lag is not None else None
            for value, lag in zip(current, previous, strict=True)
        ]
        return pl.Series(result, dtype=pl.Boolean)

    return pl.struct(left.alias("current"), right.alias("previous")).map_batches(
        compare_batch, return_dtype=pl.Boolean, is_elementwise=True
    )


def direction(
    close: pl.Expr,
    length: int,
    strict: bool,
    drift: int,
    factor: float | None,
    *,
    rising: bool,
    guarded_diff: bool = True,
) -> pl.Expr:
    """Retain direction windows while comparing supported integer operands exactly."""
    adjusted = close if factor is None else factor * close
    eligible = integral_prices(close)
    wide = movement_integer(close, eligible)
    finite_factor = factor is None or isfinite(factor)
    compare = gt if rising else lt

    if strict:

        def step(lag: int) -> pl.Expr:
            legacy = compare(close, adjusted.shift(lag))
            if not finite_factor:
                return legacy
            if factor is None or factor == 1:
                exact = compare(wide, wide.shift(lag))
            else:
                exact = _scaled_comparison(wide, wide.shift(lag), float(factor), rising)
            return pl.when(eligible).then(exact).otherwise(legacy)

        result = step(drift)
        if length >= 3:
            adjacent = step(1).fill_null(False)
            steps = adjacent.cast(pl.Int8).rolling_min(window_size=length - 2, min_samples=length - 2)
            result = result & steps.shift(2 - drift).cast(pl.Boolean)
        return result.fill_null(False)

    delta = (pl.when(~eligible).then(adjusted) if guarded_diff and finite_factor else adjusted).diff(length)
    legacy = compare(delta, 0) & delta.is_not_nan() & delta.is_not_null()
    if not finite_factor:
        return legacy
    if factor == 0:
        exact = pl.lit(False)
    else:
        order = (lt if rising else gt) if factor is not None and factor < 0 else compare
        exact = order(wide, wide.shift(length)).fill_null(False)
    return pl.when(eligible).then(exact).otherwise(legacy)
