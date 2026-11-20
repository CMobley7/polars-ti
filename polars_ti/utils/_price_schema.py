"""Select price-field expressions from materializable schema metadata."""

from collections.abc import Callable

import polars as pl
import polars.selectors as cs

_PRICE_TYPES = cs.by_dtype(
    pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32, pl.Float64
)


def _numeric_marker(value: pl.Series) -> pl.Series:
    field = "numeric" if value.dtype.is_float() else "other"
    return pl.Series([None], dtype=pl.Struct({field: pl.Int64}))


def _price_declaration(source: pl.Expr) -> pl.Expr:
    unaliased = source.meta.undo_aliases()
    if unaliased.meta.is_column():
        numeric = cs.by_name(unaliased.meta.output_name()) & _PRICE_TYPES
        return pl.coalesce(numeric, pl.lit(None))

    # The product of a mean has a concrete real schema for the price types
    # and Int64 for an unresolved input. This is only a schema probe: neither
    # aggregation runs. An unresolved type cannot itself seed a typed null.
    probe_type = pl.dtype_of(source.mean().product())
    marker = pl.lit(None).cast(probe_type).map_batches(_numeric_marker, returns_scalar=True)
    numeric = pl.dtype_of(marker).default_value().struct.field("^numeric$").first()
    return pl.coalesce(source.shift(numeric), pl.lit(None))


def price_field_projection(
    prices: tuple[pl.Expr, ...], route: Callable[[tuple[pl.DataType, ...]], str], **branches: pl.Expr
) -> pl.Expr:
    """Select one whole graph before evaluating inapplicable price operations."""
    markers = pl.struct(
        pl.lit(None).cast(pl.dtype_of(_price_declaration(price))).alias(f"price_{index}")
        for index, price in enumerate(prices)
    )

    def select(types: pl.Series) -> pl.Series:
        branch = route(tuple(types.struct.unnest().dtypes))
        return pl.Series([None], dtype=pl.Struct({branch: pl.Int64}))

    fields = pl.dtype_of(markers.map_batches(select, returns_scalar=True)).default_value().struct
    return pl.coalesce(expression.shift(fields.field(f"^{branch}$").first()) for branch, expression in branches.items())
