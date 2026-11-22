"""Schema bounds and exact price-volume terms for the volume indicators."""

from collections.abc import Callable, Sequence
from math import isfinite

import polars as pl
import polars.selectors as cs

from polars_ti.utils._derived_ma import Terms

_SIGNED = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Int128)
_UNSIGNED = (pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.UInt128)
_INTEGER_LIMITS = {
    dtype: (-(1 << (width - 1)), (1 << (width - 1)) - 1)
    for dtype, width in zip(_SIGNED, (8, 16, 32, 64, 128), strict=True)
} | {dtype: (0, (1 << width) - 1) for dtype, width in zip(_UNSIGNED, (8, 16, 32, 64, 128), strict=True)}
_INTEGRAL = (*_SIGNED[:-1], *_UNSIGNED[:-1])
_SUPPORTED = (*_INTEGRAL, pl.Float32, pl.Float64)
MAX_ROWS = _INTEGER_LIMITS[pl.get_index_type()][1]


def integral_dtype(dtype: pl.DataType) -> bool:
    """Whether the original dtype lies in the supported integer domain."""
    return dtype in _INTEGRAL


def supported_dtype(dtype: pl.DataType) -> bool:
    """Whether the original dtype has a supported price-volume route."""
    return dtype in _SUPPORTED


def volume_types(close: pl.Expr, volume: pl.Expr) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """Return the supported-pair, integer-price and integer-volume predicates."""
    price_dtype, volume_dtype = pl.dtype_of(close), pl.dtype_of(volume)
    supported = price_dtype.matches(cs.by_dtype(*_SUPPORTED)) & volume_dtype.matches(cs.by_dtype(*_SUPPORTED))
    return supported, price_dtype.matches(cs.by_dtype(*_INTEGRAL)), volume_dtype.matches(cs.by_dtype(*_INTEGRAL))


def output_dtype(
    close: pl.Expr,
    volume: pl.Expr,
    legacy: pl.Expr,
    choose: Callable[[pl.DataType, pl.DataType, pl.DataType], pl.DataType],
) -> pl.DataTypeExpr:
    """Infer a static carrier using only the three declared types."""
    markers = [
        pl.lit(None).cast(pl.dtype_of(source)).alias(name)
        for name, source in (("close", close), ("volume", volume), ("legacy", legacy))
    ]

    def select_dtype(batch: pl.Series) -> pl.Series:
        price_dtype, volume_dtype, legacy_dtype = batch.struct.unnest().dtypes
        dtype = choose(price_dtype, volume_dtype, legacy_dtype)
        return pl.Series([None], dtype=dtype)

    return pl.dtype_of(pl.struct(markers).map_batches(select_dtype, returns_scalar=True))


def volume_projection(
    close: pl.Expr,
    volume: pl.Expr,
    needs_correction: Callable[[pl.DataType, pl.DataType], bool],
    *,
    retain_historical_dtype: Callable[[pl.DataType, pl.DataType], bool] | None = None,
    retained_projection: pl.Expr | None = None,
    scalar_markers: bool = False,
) -> Callable[[pl.Expr, pl.Expr], pl.Expr]:
    """Project only the expression for the original declaration's route."""
    columns = close.meta.is_column() and volume.meta.is_column()
    if columns and retained_projection is None:
        return lambda corrected, _historical: corrected

    def projection_dtype(price_type: pl.DataType, volume_type: pl.DataType, _: pl.DataType) -> pl.DataType:
        if retain_historical_dtype is not None and retain_historical_dtype(price_type, volume_type):
            field = "grouped_dtype"
        elif columns or needs_correction(price_type, volume_type):
            field = "corrected"
        else:
            field = "historical"
        return pl.Struct({field: pl.Int64})

    markers = output_dtype(close, volume, close, projection_dtype).default_value().struct

    def shift_marker(field: str) -> pl.Expr:
        marker = markers.field(field)
        # A grouped optimizer can hoist the constant before calculating the
        # shift. Read one value even when the marker acquires group height.
        return marker.first() if scalar_markers else marker

    def select(corrected: pl.Expr, historical: pl.Expr) -> pl.Expr:
        # The struct selector expands to one expression in the selected route
        # and none in the other before any data-dependent work.
        projections = [
            (corrected if columns else preserve_projection_shape(corrected)).shift(shift_marker("^corrected$")),
            historical.shift(shift_marker("^historical$")),
        ]
        if retain_historical_dtype is not None:
            # A shift can enforce the planned dtype before Polars resolves
            # the original materialized dtype of an excluded group.
            retained = historical if retained_projection is None else retained_projection
            projections.append(pl.when(markers.field("^grouped_dtype$") == 0).then(retained))
        return pl.coalesce(projections)

    return select


def preserve_projection_shape(source: pl.Expr) -> pl.Expr:
    """Keep duplicate corrective operands from being hoisted to frame height."""
    return pl.concat_list(source).list.eval(pl.element()).list.first()


def cast_volume_operand(source: pl.Expr, carrier: pl.DataTypeExpr) -> pl.Expr:
    """Apply a static carrier while preserving compound Null materialization."""
    # Polars can plan a compound as Null and materialize a Float64 all-null
    # series. Casting that legacy value to Null changes downstream coercion.
    declared_null = pl.dtype_of(source).matches(cs.by_dtype(pl.Null))
    return pl.when(declared_null).then(source).otherwise(source.cast(carrier, strict=False))


def align_midpoint_shape(result: pl.Expr, close: pl.Expr, volume: pl.Expr) -> pl.Expr:
    """Retain the scalar or vector grouping of a native MIDPOINT projection."""
    if close.meta.is_column() and volume.meta.is_column():
        return result
    # A window UDF produces a vector even when both original operands are
    # scalar aggregations. Only the Boolean input layout is needed to recover
    # the group's extent, independently of the materialized numeric types.
    available = close.is_not_null() & volume.is_not_null()
    row = available.cum_count().cast(pl.Int64) - 1
    return result.implode().list.get(row)


def correct_price_volume(price_type: pl.DataType, volume_type: pl.DataType) -> bool:
    """Whether a product can preserve units from the original integer price."""
    return integral_dtype(price_type) and supported_dtype(volume_type)


def integer_magnitude(dtype: pl.DataType) -> int:
    """Return the supremum of the absolute integral dtype domain."""
    return max(map(abs, _INTEGER_LIMITS[dtype]))


def change_product_bound(close: pl.DataType, volume: pl.DataType) -> int:
    """Bound an integral price change times an integral volume."""
    minimum, maximum = _INTEGER_LIMITS[close]
    return (maximum - minimum) * integer_magnitude(volume)


def integer_carrier(
    minimum: int, maximum: int, legacy: pl.DataType, *, signed: bool = False, minimum_bits: int = 8
) -> pl.DataType:
    """Retain the existing integer carrier if it covers the entire interval."""

    def fits(dtype: pl.DataType) -> bool:
        lower, upper = _INTEGER_LIMITS[dtype]
        return lower <= minimum and maximum <= upper and (upper - lower).bit_length() >= minimum_bits

    if legacy in (_SIGNED if signed else _INTEGER_LIMITS) and fits(legacy):
        return legacy
    candidates = _SIGNED if signed or minimum < 0 else _UNSIGNED
    return next((dtype for dtype in candidates if fits(dtype)), pl.Float64)


def integer_products(price: Terms, previous: Terms, volume: Terms) -> Terms:
    """Multiply signed exact movements and preserve unavailable operands."""
    return [
        None if current is None or prior is None or amount is None else (current - prior) * amount
        for current, prior, amount in zip(price, previous, volume, strict=True)
    ]


def c_obv_levels(
    prices: Sequence[int | float | None], volumes: Sequence[int | float | None]
) -> list[int | float | None]:
    """Follow C seed and ordered comparisons before Float64 publication."""
    output: list[int | float | None] = [None] * len(prices)
    start = next(
        (
            row
            for row, (price, volume) in enumerate(zip(prices, volumes, strict=True))
            if price is not None and volume is not None and isfinite(price) and isfinite(volume)
        ),
        len(prices),
    )
    if start == len(prices):
        return output
    previous, level = prices[start], volumes[start]
    output[start] = level
    for row in range(start + 1, len(prices)):
        current, amount = prices[row], volumes[row]
        if level is not None and current is not None and previous is not None:
            if current > previous:
                level = level + amount if amount is not None else None
            elif current < previous:
                level = level - amount if amount is not None else None
        output[row] = level
        previous = current
    return output


def unpack_terms(series: pl.Series) -> Terms:
    """Read a private signed integer stream without a floating conversion."""
    if series.dtype == pl.Binary:
        return [None if value is None else int.from_bytes(value, signed=True) for value in series]
    return series.to_list()


def _pack_terms(values: Terms, dtype: pl.DataType) -> pl.Series:
    if dtype == pl.Binary:
        return pl.Series(
            [None if value is None else value.to_bytes((value.bit_length() + 8) // 8, signed=True) for value in values],
            dtype=pl.Binary,
        )
    return pl.Series(values, dtype=dtype)


def change_terms(close: pl.Expr, volume: pl.Expr, drift: int) -> pl.Expr:
    """Compute exact signed price changes multiplied by volume."""
    supported, integer_close, integer_volume = volume_types(close, volume)
    eligible = supported & integer_close & integer_volume

    def private_type(price_dtype: pl.DataType, volume_dtype: pl.DataType, _: pl.DataType) -> pl.DataType:
        if integral_dtype(price_dtype) and integral_dtype(volume_dtype):
            bound = change_product_bound(price_dtype, volume_dtype)
            if bound > _INTEGER_LIMITS[pl.Int128][1]:
                return pl.Binary
        return pl.Int128

    dtype = output_dtype(close, volume, close, private_type)

    def exact(source: pl.Expr) -> pl.Expr:
        return pl.when(eligible).then(source.cast(pl.Int128, strict=False)).otherwise(pl.lit(None, dtype=pl.Int128))

    price, amount = exact(close), exact(volume)

    def compute(batch: pl.Series) -> pl.Series:
        price, previous, amount, permit, marker = batch.struct.unnest()
        if not len(price) or not permit.item(0):
            return pl.repeat(None, len(price), dtype=marker.dtype, eager=True)
        values = integer_products(price.to_list(), previous.to_list(), amount.to_list())
        return _pack_terms(values, marker.dtype)

    inputs = pl.struct(
        price.alias("price"),
        price.shift(drift).alias("previous"),
        amount.alias("volume"),
        eligible.alias("eligible"),
        pl.lit(None).cast(dtype).alias("marker"),
    )
    return inputs.map_batches(compute, return_dtype=dtype, is_elementwise=False)


def real_change_product(
    close: pl.Expr,
    volume: pl.Expr,
    drift: int,
    legacy: pl.Expr,
) -> pl.Expr:
    """Preserve an integral price move through the existing real product boundary."""
    supported, integer_close, integer_volume = volume_types(close, volume)
    mixed = supported & integer_close & ~integer_volume

    def real_carrier(price_type: pl.DataType, volume_type: pl.DataType, legacy_type: pl.DataType) -> pl.DataType:
        return legacy_type if integral_dtype(price_type) and volume_type in (pl.Float32, pl.Float64) else pl.Null

    def arithmetic_dtype(price_type: pl.DataType, volume_type: pl.DataType, legacy_type: pl.DataType) -> pl.DataType:
        marker = real_carrier(price_type, volume_type, legacy_type)
        return pl.Float64 if marker == pl.Null else marker

    result_type = output_dtype(close, volume, legacy, real_carrier)
    work_type = output_dtype(close, volume, legacy, arithmetic_dtype)
    exact = pl.when(mixed).then(close.cast(pl.Int128, strict=False))
    amount = pl.when(mixed).then(volume.cast(work_type, strict=False))
    corrected = amount * exact.diff(drift).cast(work_type)
    return pl.when(mixed).then(pl.when(mixed).then(corrected).cast(result_type, strict=False)).otherwise(legacy)


def product_carrier(close: pl.DataType, volume: pl.DataType, legacy: pl.DataType, *, signed: bool) -> pl.DataType:
    """Choose a publication dtype for all possible products of the declared pair."""
    if not (integral_dtype(close) and integral_dtype(volume)):
        return legacy
    endpoints = [left * right for left in _INTEGER_LIMITS[close] for right in _INTEGER_LIMITS[volume]]
    minimum, maximum = min(endpoints), max(endpoints)
    if signed:
        maximum = max(abs(minimum), abs(maximum))
        minimum = -maximum
    return integer_carrier(minimum, maximum, legacy)


def widen_for_volume(source: pl.Expr, eligible: pl.Expr, carrier: pl.DataTypeExpr) -> pl.Expr:
    """Select a wider numeric lane without casting an excluded observation."""
    return pl.when(eligible).then(pl.when(eligible).then(source).cast(carrier, strict=False)).otherwise(source)
