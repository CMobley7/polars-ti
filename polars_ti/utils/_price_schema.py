"""Select price-field expressions from materializable schema metadata."""

from collections.abc import Callable

import polars as pl
import polars.selectors as cs

from polars_ti.utils._polars import POLARS_21

_PRICE_TYPES = cs.numeric()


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
    prices: tuple[pl.Expr, ...],
    route: Callable[[tuple[pl.DataType, ...]], str],
    *,
    distinguish_unknown: bool = False,
    **branches: pl.Expr,
) -> pl.Expr:
    """Select one whole graph before evaluating inapplicable price operations."""
    if distinguish_unknown and POLARS_21:
        # Polars can supply the declared dtype without applying arithmetic
        # to it. Preserve temporal routes and the original operation errors.
        def mark(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
            branch = route(tuple(dtype for _, dtype in operands))
            return pl.lit(None, dtype=pl.Struct({branch: pl.Int64}))

        marker = pl.pipe_with_dtype(prices, mark)
    else:
        markers = [
            pl.lit(None).cast(pl.dtype_of(_price_declaration(price))).alias(f"price_{index}")
            for index, price in enumerate(prices)
        ]
        if distinguish_unknown:
            # This pre-2.1 fallback distinguishes Unknown from declared Null
            # where dtype callbacks are unavailable.
            markers.extend(
                pl.lit(None)
                .cast(pl.dtype_of((price.mean() + pl.lit(None, dtype=pl.Float64)).product()))
                .alias(f"kind_{index}")
                for index, price in enumerate(prices)
            )

        def select(types: pl.Series) -> pl.Series:
            dtypes = types.struct.unnest().dtypes
            declared = dtypes[: len(prices)]
            if distinguish_unknown:
                for index, kind in enumerate(dtypes[len(prices) :]):
                    if declared[index] == pl.Null and kind == pl.Int64:
                        declared[index] = pl.Unknown()
            branch = route(tuple(declared))
            return pl.Series([None], dtype=pl.Struct({branch: pl.Int64}))

        marker = pl.struct(markers).map_batches(select, returns_scalar=True)
    fields = pl.dtype_of(marker).default_value().struct
    return pl.coalesce(expression.shift(fields.field(f"^{branch}$").first()) for branch, expression in branches.items())


def shift_materialized_price(source: pl.Expr, periods: int | float | str | pl.Expr | None) -> pl.Expr:
    """Shift a price by indexing its materialized values."""
    # Shifting known integer positions keeps native period coercion and errors
    # without forcing a typed null for the unresolved price itself.
    return source.gather(pl.int_range(source.len(), dtype=pl.Int64).shift(periods))
