"""Shared readiness and predicates for Squeeze classification."""

from collections.abc import Callable

import polars as pl

from polars_ti.utils._price import finite_observation
from polars_ti.volatility.kc import _kc_range


def _seeded(valid: pl.Expr, length: int) -> pl.Expr:
    complete = valid.fill_null(False).cast(pl.UInt32).rolling_sum(length) == length
    return complete.fill_null(False).cum_max()


def observation_inputs(
    high: pl.Expr, low: pl.Expr, close: pl.Expr, *, use_tr: bool, talib: bool = True
) -> tuple[pl.Expr, pl.Expr]:
    """Use the same price range as KC and require its underlying observations."""
    close_valid = finite_observation(close)
    price_range = _kc_range(high, low, close, tr=use_tr, talib=talib)
    range_valid = finite_observation(high) & finite_observation(low) & finite_observation(price_range)
    if use_tr:
        range_valid = range_valid & finite_observation(close.shift())
    return close_valid.alias("_close_valid"), range_valid.alias("_range_valid")


def squeeze_flags(
    ready: pl.Expr, bb_lower: pl.Expr, bb_upper: pl.Expr, kc_lower: pl.Expr, kc_upper: pl.Expr
) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """Classify a finite pair of bands with strict comparisons at both boundaries."""
    available = ready & pl.all_horizontal(bound.is_finite() for bound in (bb_lower, bb_upper, kc_lower, kc_upper))
    on = (bb_lower > kc_lower) & (bb_upper < kc_upper)
    off = (bb_lower < kc_lower) & (bb_upper > kc_upper)
    return (pl.when(available).then(on), pl.when(available).then(off), pl.when(available).then(~(on | off)))


def classify_squeeze(
    inputs: pl.Expr,
    flags: Callable[[pl.Expr], tuple[pl.Expr, ...]],
    labels: tuple[str, ...],
    name: str,
    *,
    bb_length: int,
    kc_length: int,
    asint: bool,
    offset: int,
) -> pl.Expr:
    """Classify materialized bands once per input batch and preserve output alignment."""
    close_valid = pl.col("_close_valid")
    range_valid = pl.col("_range_valid")
    ready = (
        _seeded(close_valid, bb_length)
        & _seeded(close_valid, kc_length)
        & _seeded(range_valid, kc_length)
        & close_valid
        & range_valid
    )
    dtype = pl.Int64 if asint else pl.Boolean
    missing = float("nan")
    outputs = (
        pl.col("_momentum").cast(pl.Float64).fill_null(missing).shift(offset, fill_value=missing).alias(name),
        *(flag.cast(dtype).shift(offset).alias(label) for flag, label in zip(flags(ready), labels, strict=True)),
    )

    def compute(values: pl.Series) -> pl.Series:
        return values.struct.unnest().select(*outputs).to_struct(name)

    schema = pl.Struct([pl.Field(name, pl.Float64), *(pl.Field(label, dtype) for label in labels)])
    return inputs.map_batches(compute, return_dtype=schema).alias(name)
