"""Public offset, grouping, and dtype regressions for the dependency upgrade."""

from datetime import date, datetime, timedelta
from re import escape
from typing import Literal

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils._polars import POLARS_21
from polars_ti.utils._price_schema import shift_materialized_price

ENGINES: tuple[Literal["in-memory", "auto", "streaming"], ...] = ("in-memory", "auto", "streaming")
INDICATORS = ("drawdown", "efi-ema", "efi-sma", "efi-midpoint", "smc", "thermo")


class _FalseOne(int):
    def __bool__(self) -> bool:
        return False


class _HistoricalZero(int):
    def __ne__(self, other: object) -> bool:
        return False


def _offset_field(name: str, offset: int | str | pl.Expr) -> pl.Expr:
    if name == "drawdown":
        return ti.drawdown("price", offset=offset)
    if name == "smc":
        return ti.smc("price", "price", "low", "low", abr_length=1, vol_length=2, offset=offset, talib=False)
    if name == "thermo":
        return ti.thermo("price", "low", length=2, offset=offset, talib=False)
    return ti.efi("price", "volume", 2, mamode=name.removeprefix("efi-"), offset=offset, talib=False)


@pytest.mark.parametrize("name", INDICATORS)
@pytest.mark.parametrize("engine", ENGINES)
def test_price_and_efi_offset_uses_original_comparison(name: str, engine: str) -> None:
    frame = pl.LazyFrame({"price": [10, 12, 11, 7, 9], "low": [6, 5, 9, 4, 3], "volume": [2] * 5})
    for custom, plain in ((_FalseOne(1), 1), (_HistoricalZero(1), 0)):
        expected = frame.select(_offset_field(name, plain)).collect(engine=engine)
        actual = frame.select(_offset_field(name, custom)).collect(engine=engine)
        assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize(("name", "oversized_drift"), [(name, False) for name in INDICATORS] + [("thermo", True)])
def test_price_and_efi_evaluates_offset_comparison_once(name: str, oversized_drift: bool) -> None:
    class Comparison:
        def __bool__(self) -> bool:
            events.append("truth")
            return True

    class Offset(int):
        def __ne__(self, other: object) -> Comparison:
            assert other == 0
            events.append("comparison")
            return Comparison()

    events: list[str] = []
    frame = pl.LazyFrame({"price": [10, 12, 11, 7, 9], "low": [6, 5, 9, 4, 3], "volume": [2] * 5})
    if oversized_drift:
        field = ti.thermo("price", "low", length=2, drift=2**63, offset=Offset(1), talib=False)
        # Dtype routing may run during both planning and execution.
        query = frame.select(field)
        assert query.collect_schema() == query.head(0).collect(engine="in-memory").schema
    else:
        actual = frame.select(_offset_field(name, Offset(1))).collect(engine="in-memory")
        expected = frame.select(_offset_field(name, 1)).collect(engine="in-memory")
        assert_frame_equal(actual, expected, check_exact=True)
    assert events == ["comparison", "truth"]


@pytest.mark.parametrize("name", INDICATORS)
@pytest.mark.parametrize("engine", ENGINES)
def test_price_and_efi_empty_offset_name_is_a_missing_column(name: str, engine: str) -> None:
    frame = pl.LazyFrame({"price": [10, 12, 11, 7, 9], "low": [6, 5, 9, 4, 3], "volume": [2] * 5})
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match='unable to find column ""'):
        frame.select(_offset_field(name, "")).collect(engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_drawdown_rejects_vector_named_offset_on_unknown_projection(engine: str) -> None:
    frame = pl.LazyFrame({"price": pl.Series([10, 8, 9], dtype=pl.Int16), "excluded": [b"x"] * 3, "n": [1] * 3})
    frame = frame.with_columns(price=pl.when(pl.lit(False)).then(pl.col("excluded") * 1).otherwise(pl.col("price")))
    field = ti.drawdown("price", offset="n").struct.field("DD")
    with pytest.raises(pl.exceptions.ShapeError, match="'n' must be a scalar value"):
        frame.select(field).collect(engine=engine)


@pytest.mark.parametrize("name", INDICATORS)
def test_price_and_efi_expr_offset_still_raises_during_construction(name: str) -> None:
    with pytest.raises(TypeError, match="truth value of an Expr is ambiguous"):
        _offset_field(name, pl.lit(1))


def test_price_and_efi_validate_inputs_before_offset_comparison() -> None:
    class Offset(int):
        def __ne__(self, other: object) -> bool:
            raise ValueError("offset evaluated before indicator inputs")

    offset = Offset(1)
    assert ti.drawdown(None, offset=offset) is None
    with pytest.raises(ValueError, match="length must be an integer >= 1"):
        ti.efi("price", "volume", 0, offset=offset)
    with pytest.raises(ValueError, match="length must be an integer >= 1"):
        ti.thermo("price", "low", 0, offset=offset)
    with pytest.raises(OverflowError, match="can't convert negative int to unsigned"):
        ti.smc("price", "price", "low", "low", abr_length=-1, offset=offset)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("offset", [-1, 1])
def test_computed_null_offsets_use_same_routes_as_plain_integers(engine: str, offset: int) -> None:
    frame = pl.LazyFrame({"g": [0, 0, 0, 1, 1, 1], "value": [None] * 6})
    price = pl.col("value") / 2.0
    options = {} if not Imports["talib"] else {"talib": False}

    def queries(periods: int) -> tuple[pl.LazyFrame, pl.LazyFrame]:
        smc = ti.smc(price, price, price, price, abr_length=1, vol_length=2, offset=periods, **options)
        thermo = ti.thermo(price, price, length=2, offset=periods, **options)
        return frame.group_by("g", maintain_order=True).agg(smc), frame.select(thermo)

    original_smc, original_thermo = queries(offset)
    actual_smc, actual_thermo = queries(_FalseOne(offset))
    assert_frame_equal(actual_smc.collect(engine=engine), original_smc.collect(engine=engine), check_exact=True)
    try:
        expected_thermo = original_thermo.collect(engine=engine)
    except pl.exceptions.PanicException as error:
        # Historical streaming may reject a Float64 chunk after shifting the
        # declared Null result. Both offset forms must have the same outcome.
        diagnostic = "type Float64 is incompatible with expected type Null"
        assert pl.__version__ == "1.44.2" and engine == "streaming" and diagnostic in str(error)
        with pytest.raises(pl.exceptions.PanicException, match="type Float64 is incompatible with expected type Null"):
            actual_thermo.collect(engine=engine)
    else:
        assert_frame_equal(actual_thermo.collect(engine=engine), expected_thermo, check_exact=True)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("unknown_high", [True, False])
@pytest.mark.parametrize(
    ("offset", "expected"),
    [(0, [[None, 5], [None, 8, 4]]), (1, [[None, None], [None, None, 8]]), (-1, [[5, None], [8, 4, None]])],
)
def test_thermo_grouped_unknown_broadcasts_reduced_operand(
    engine: str, unknown_high: bool, offset: int, expected: list[list[int | None]]
) -> None:
    frame = pl.LazyFrame({"g": [0, 0, 1, 1, 1], "p": pl.Series([10, 5, 15, 7, 3], dtype=pl.Int8), "x": [b"x"] * 5})
    frame = frame.with_columns(high=pl.when(pl.lit(False)).then(pl.col("x") * 1).otherwise(pl.col("p")))
    assert frame.collect_schema()["high"] == pl.Unknown
    unknown, reduced = pl.col("high"), pl.col("p").first()
    high, low = (unknown, reduced) if unknown_high else (reduced, unknown)
    field = ti.thermo(high, low, length=2, talib=False, offset=offset).struct.field("thermo")
    query = frame.group_by("g", maintain_order=True).agg(field)
    assert query.collect_schema()["thermo"] == pl.List(pl.Unknown)
    actual = query.collect(engine=engine)
    if not unknown_high:
        # The original when/otherwise selects the null scalar high change
        # when the comparison with the known low change is null.
        expected = [[None, None], [None, None, None]]
    assert actual.rows() == list(zip([0, 1], expected, strict=True))
    assert actual["thermo"].dtype == pl.List(pl.Int8)


def _unknown_prices() -> pl.LazyFrame:
    frame = pl.LazyFrame(
        {
            "g": [0, 0, 1, 1, 1],
            "p": pl.Series([10, 5, 15, 7, 3], dtype=pl.Int8),
            "l": pl.Series([9, 4, 5, 9, 12], dtype=pl.Int8),
            "excluded": [b"x"] * 5,
            "steps": [1] * 5,
        }
    )
    excluded = pl.when(pl.lit(False)).then(pl.col("excluded") * 1)
    return frame.with_columns(uh=excluded.otherwise(pl.col("p")), ul=excluded.otherwise(pl.col("l")))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("context", ["group", "window"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("reducer", ["first", "last", "max"])
@pytest.mark.parametrize("unknown_vector", [False, True])
@pytest.mark.parametrize("reduced_high", [False, True])
def test_thermo_grouped_reduced_unknown_keeps_native_scalar_broadcast(
    engine: Literal["in-memory", "auto", "streaming"],
    context: str,
    offset: int,
    reducer: str,
    unknown_vector: bool,
    reduced_high: bool,
) -> None:
    frame = _unknown_prices()
    assert frame.collect_schema()["uh"] == frame.collect_schema()["ul"] == pl.Unknown
    source = pl.col("uh" if reduced_high else "ul")
    reductions = {"first": source.first(), "last": source.last(), "max": source.max()}
    reduced = reductions[reducer]
    vector = pl.col(("ul" if unknown_vector else "l") if reduced_high else ("uh" if unknown_vector else "p"))
    high, low = (reduced, vector) if reduced_high else (vector, reduced)
    public = ti.thermo(high, low, length=2, talib=False, offset=offset)
    physical_high, physical_low = (
        (pl.col("p").first(), pl.col("l")) if reduced_high else (pl.col("p"), pl.col("l").first())
    )
    # The selection compares against a null scalar in both orientations.
    # Reproduce the original narrow carrier and native scalar broadcast.
    high_change = (physical_high - physical_high.shift(1)).abs()
    low_change = (physical_low.shift(1) - physical_low).abs()
    raw = pl.when(high_change < low_change).then(low_change).otherwise(high_change)
    average = ti.ma("ema", raw, 2, talib=False)
    upper, lower = average * 2, average / 2
    expected = pl.struct(
        raw.shift(offset).alias("thermo"),
        average.shift(offset).alias("thermo_ma"),
        ((raw < upper) & upper.is_not_nan() & upper.is_not_null()).cast(pl.Int64).shift(offset).alias("thermo_long"),
        ((raw > lower) & lower.is_not_nan() & lower.is_not_null()).cast(pl.Int64).shift(offset).alias("thermo_short"),
    )

    def project(field: pl.Expr) -> pl.LazyFrame:
        if context == "group":
            return frame.group_by("g", maintain_order=True).agg(field)
        return frame.select(field.over("g"))

    for actual, reference in (
        (public, expected.alias("THERMO_2_2_0.5")),
        (public.struct.field("thermo"), expected.struct.field("thermo")),
    ):
        assert_frame_equal(
            project(actual).collect(engine=engine), project(reference).collect(engine=engine), check_exact=True
        )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "periods",
    [0, 1, -1, 1.5, -1.5, -(2**63), 2**63 - 1, 2**63, None, pl.lit(1), pl.col("steps"), pl.col("steps").first()],
    ids=[
        "zero",
        "positive",
        "negative",
        "fractional",
        "negative-fractional",
        "min-int64",
        "max-int64",
        "overflow",
        "null",
        "scalar-literal",
        "vector",
        "scalar-reduction",
    ],
)
def test_materialized_price_shift_matches_native_periods(engine: str, periods: int | float | pl.Expr | None) -> None:
    frame = _unknown_prices()
    known = frame.select(pl.col("p").shift(periods).alias("shifted"))
    actual = frame.select(shift_materialized_price(pl.col("uh"), periods).alias("shifted"))
    try:
        expected = known.collect(engine=engine)
    except (pl.exceptions.ComputeError, pl.exceptions.ShapeError) as error:
        with pytest.raises(type(error), match=escape(str(error).splitlines()[0])):
            actual.collect(engine=engine)
    else:
        assert_frame_equal(actual.collect(engine=engine), expected, check_exact=True)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("indicator", ["drawdown", "smc", "thermo"])
def test_unknown_shift_follows_native_fractional_coercion(engine: str, indicator: str) -> None:
    frame = _unknown_prices()

    def select(offset: float) -> pl.Expr:
        if indicator == "drawdown":
            return ti.drawdown("uh", offset=offset).struct.field("DD")
        if indicator == "smc":
            return ti.smc("p", "uh", "l", "l", abr_length=1, vol_length=2, offset=offset, talib=False).struct.field(
                "SMCbi_1_50_2_5"
            )
        return ti.thermo("uh", "l", length=2, offset=offset, talib=False).struct.field("thermo")

    if not POLARS_21 and engine == "streaming":
        # The earlier engine can reject the unresolved input before its shift.
        return
    for offset in (-1.5, 1.5):
        assert_frame_equal(
            frame.select(select(offset)).collect(engine=engine),
            frame.select(select(int(offset))).collect(engine=engine),
            check_exact=True,
        )


@pytest.mark.parametrize("engine", ENGINES)
def test_unknown_thermo_drift_and_drawdown_offset_validate_native_periods(engine: str) -> None:
    frame = _unknown_prices()
    vector_drift = ti.thermo("uh", "ul", length=2, talib=False, drift=pl.col("steps"))
    for selected in (vector_drift, vector_drift.struct.field("thermo")):
        with pytest.raises(pl.exceptions.ShapeError, match="'n' must be a scalar value"):
            frame.select(selected).collect(engine=engine)
    oversized = ti.thermo("uh", "ul", length=2, talib=False, drift=2**63)
    native_null = ti.thermo("uh", "ul", length=2, talib=False, drift=5)
    for actual, reference in (
        (oversized, native_null),
        (oversized.struct.field("thermo"), native_null.struct.field("thermo")),
        (ti.drawdown("uh", offset=2**63).struct.field("DD"), ti.drawdown("uh", offset=5).struct.field("DD")),
    ):
        if POLARS_21 or engine == "streaming":
            with pytest.raises(
                pl.exceptions.ComputeError, match="shift value 'n' must not be null|invalid value of 'n' in shift"
            ):
                frame.select(actual).collect(engine=engine)
        else:
            # The retained 1.x in-memory shift still produces nulls on overflow.
            with pytest.warns(DeprecationWarning, match="shift value 'n' is null"):
                observed = frame.select(actual).collect(engine=engine)
            assert_frame_equal(observed, frame.select(reference).collect(engine=engine), check_exact=True)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("drift", "integer"),
    [(1.5, 1), (-1.5, -1), (pl.lit(1), 1), (pl.col("steps").first(), 1), (0, 0), (-(2**63), 5), (2**63 - 1, 5)],
    ids=["fractional", "negative-fractional", "literal", "reduction", "zero", "min-int64", "max-int64"],
)
def test_unknown_thermo_drift_uses_native_scalar_coercion(
    engine: str, drift: int | float | pl.Expr, integer: int
) -> None:
    frame = _unknown_prices()
    field = ti.thermo("uh", "ul", length=2, talib=False, drift=drift)
    reference = ti.thermo("uh", "ul", length=2, talib=False, drift=integer)
    for actual, expected in ((field, reference), (field.struct.field("thermo"), reference.struct.field("thermo"))):
        if not POLARS_21 and engine == "streaming" and integer != 0:
            # Both retained 1.x endpoints already reject this dual-Unknown
            # native shift under explicit streaming for either period form.
            for projection in (actual, expected):
                with pytest.raises(pl.exceptions.PanicException, match=r"Unknown\(Any\) from AnyValues"):
                    frame.select(projection).collect(engine=engine)
        else:
            assert_frame_equal(
                frame.select(actual).collect(engine=engine),
                frame.select(expected).collect(engine=engine),
                check_exact=True,
            )


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 native overflow validation order")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("malformed_price", [False, True])
@pytest.mark.parametrize("period_name", ["drift", "offset"])
@pytest.mark.parametrize("period", [-(2**63) - 1, 2**63])
def test_thermo_builtin_overflow_preserves_native_validation_phase(
    engine: str, grouped: bool, malformed_price: bool, period_name: str, period: int
) -> None:
    inputs = pl.LazyFrame(
        {
            "g": [0, 0, 1, 1, 1],
            "p": pl.Series([10, 5, 15, 7, 3], dtype=pl.Int8),
            "low": pl.Series([9, 4, 5, 9, 12], dtype=pl.Int8),
            "bad_price": ["bad"] * 5,
            "excluded": [b"x"] * 5,
        }
    )
    unresolved = pl.when(pl.lit(False)).then(pl.col("excluded") * 1)
    physical_high = pl.col("bad_price").cast(pl.Int8) if malformed_price else pl.col("p")
    inputs = inputs.with_columns(uh=unresolved.otherwise(physical_high), ul=unresolved.otherwise(pl.col("low")))
    field = ti.thermo("uh", "ul", length=2, talib=False, **{period_name: period})
    error, diagnostic = (
        (pl.exceptions.InvalidOperationError, "conversion from `str` to `i8`")
        if malformed_price and (grouped or engine == "in-memory")
        else (pl.exceptions.ComputeError, "shift value 'n' must not be null|invalid value of 'n' in shift")
    )
    for projection in (field, field.struct.field("thermo")):
        selected = inputs.group_by("g", maintain_order=True).agg(projection) if grouped else inputs.select(projection)
        # The original graph plans successfully even when both inputs to
        # shift are invalid. The first exception belongs to collection.
        selected.collect_schema()
        with pytest.raises(error, match=diagnostic):
            selected.collect(engine=engine)


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 THERMO oversized-period routing")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("talib", [False, True], ids=["native", "optional"])
@pytest.mark.parametrize("period_name", ["drift", "offset"])
@pytest.mark.parametrize("period", [-(2**63) - 1, 2**63])
@pytest.mark.parametrize(
    ("high_dtype", "low_dtype", "carrier"),
    [
        (pl.Int8, pl.Int8, pl.UInt8),
        (pl.Int16, pl.Int16, pl.UInt16),
        (pl.Int32, pl.Int32, pl.UInt32),
        (pl.Int64, pl.Int64, pl.UInt64),
        (pl.UInt64, pl.UInt64, pl.UInt64),
        (pl.Int8, pl.Int16, pl.UInt16),
        (pl.Int8, pl.UInt8, pl.UInt8),
    ],
)
def test_thermo_typed_overflow_preserves_published_carrier(
    high_dtype: type[pl.DataType],
    low_dtype: type[pl.DataType],
    carrier: type[pl.DataType],
    period: int,
    period_name: str,
    talib: bool,
    engine: Literal["in-memory", "auto", "streaming"],
) -> None:
    frame = pl.LazyFrame(
        {"high": pl.Series([10, 8, 9], dtype=high_dtype), "low": pl.Series([3, 7, 4], dtype=low_dtype)}
    )
    full = ti.thermo("high", "low", length=2, talib=talib, **{period_name: period})
    raw = full.struct.field("thermo")
    fields = {"thermo": carrier, "thermo_ma": pl.Float64, "thermo_long": pl.Int64, "thermo_short": pl.Int64}
    for projection, dtype in ((raw, carrier), (full, pl.Struct(fields))):
        query = frame.select(projection.alias("value"))
        expected = pl.DataFrame(schema={"value": dtype})
        assert query.collect_schema() == expected.schema
        assert_frame_equal(query.head(0).collect(engine=engine), expected, check_exact=True)


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 THERMO oversized-period routing")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("talib", [False, True], ids=["native", "optional"])
@pytest.mark.parametrize("period_name", ["drift", "offset"])
@pytest.mark.parametrize("period", [-(2**63) - 1, 2**63])
def test_thermo_typed_overflow_preserves_downstream_dtype_of_cast(
    engine: Literal["in-memory", "auto", "streaming"], talib: bool, period_name: str, period: int
) -> None:
    frame = pl.LazyFrame({"high": pl.Series([10, 8, 9], dtype=pl.Int8), "low": pl.Series([3, 7, 4], dtype=pl.Int8)})
    raw = ti.thermo("high", "low", length=2, talib=talib, **{period_name: period}).struct.field("thermo")
    actual = frame.select(pl.lit(255).cast(pl.dtype_of(raw)).alias("value")).collect(engine=engine)
    assert_frame_equal(actual, pl.DataFrame({"value": pl.Series([255], dtype=pl.UInt8)}), check_exact=True)


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 THERMO retained shift diagnostics")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("talib", [False, True], ids=["native", "optional"])
@pytest.mark.parametrize("period_name", ["drift", "offset"])
@pytest.mark.parametrize("period", [-(2**63) - 1, 2**63])
@pytest.mark.parametrize("mode", ["ema", "sma", "midpoint"])
@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64])
def test_thermo_wide_overflow_keeps_first_retained_route_diagnostic(
    dtype: type[pl.DataType],
    mode: str,
    period: int,
    period_name: str,
    talib: bool,
    engine: Literal["in-memory", "auto", "streaming"],
) -> None:
    frame = pl.LazyFrame({"high": pl.Series([10, 8, 9], dtype=dtype), "low": pl.Series([3, 7, 4], dtype=dtype)})
    full = ti.thermo("high", "low", length=2, mamode=mode, talib=talib, **{period_name: period})
    # The retained projection evaluates its offset inside the eager callback.
    # The initial drift still runs in the selected outer collection engine.
    message = "shift value 'n' must not be null."
    if period_name == "drift" and engine != "in-memory":
        carrier = "Int128" if period < 0 else "UInt64"
        message = f"invalid value of 'n' in shift: {carrier}({period})"
    for projection in (full, full.struct.field("thermo")):
        query = frame.select(projection)
        query.collect_schema()
        with pytest.raises(pl.exceptions.ComputeError) as error:
            query.collect(engine=engine)
        assert str(error.value).splitlines()[0] == message


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("kind", ["duration", "date", "datetime"])
def test_thermo_temporal_prices_keep_raw_and_full_output(engine: str, kind: str) -> None:
    if kind == "duration":
        origin, unit = timedelta(0), timedelta(seconds=1)
    elif kind == "date":
        origin, unit = date(2026, 1, 1), timedelta(days=1)
    else:
        origin, unit = datetime(2026, 1, 1), timedelta(days=1)
    frame = pl.LazyFrame(
        {
            "high": [origin + n * unit for n in [10, 5, 15, 7, 3]],
            "low": [origin + n * unit for n in [3, 7, 15, 5, 10]],
        }
    )
    field = ti.thermo("high", "low", length=2, talib=False)
    raw_query = frame.select(field.struct.field("thermo"))
    full_query = frame.select(field)
    assert raw_query.collect_schema()["thermo"] in (pl.Duration("us"), pl.Duration("ms"))
    raw = raw_query.collect(engine=engine)
    assert raw["thermo"].to_list() == [None, 5 * unit, 10 * unit, 10 * unit, 5 * unit]
    full = full_query.collect(engine=engine).unnest(full_query.collect_schema().names()[0])
    published = raw.lazy().with_columns(thermo_ma=ti.ma("ema", "thermo", 2, talib=False))
    average = pl.col("thermo_ma")
    below, above = (average * 2, average / 2)
    expected = published.select(
        "thermo",
        "thermo_ma",
        ((pl.col("thermo") < below) & below.is_not_nan() & below.is_not_null()).cast(pl.Int64).alias("thermo_long"),
        ((pl.col("thermo") > above) & above.is_not_nan() & above.is_not_null()).cast(pl.Int64).alias("thermo_short"),
    ).collect(engine=engine)
    assert_frame_equal(full, expected, check_exact=True)


@pytest.mark.parametrize(
    ("indicator", "prices", "message"),
    [
        ("smc", [timedelta(seconds=1)] * 4, "+ not allowed on duration[μs] and dyn float"),
        ("smc", ["one", "two", "three", "four"], "division with 'String' datatypes is not allowed"),
        ("thermo", ["one", "two", "three", "four"], "sub operation not supported for dtypes `str` and `str`"),
    ],
)
def test_price_route_preserves_original_invalid_arithmetic(
    indicator: str, prices: list[timedelta] | list[str], message: str
) -> None:
    frame = pl.LazyFrame({"high": prices, "low": prices})
    if indicator == "smc":
        field = ti.smc("high", "high", "low", "low", abr_length=1, vol_length=2, offset=1, talib=False)
    else:
        field = ti.thermo("high", "low", length=2, offset=1, talib=False)
    query = frame.select(field)
    if indicator == "thermo":
        # The original String subtraction is rejected during materialization.
        assert query.collect_schema()["THERMO_2_2_0.5"].fields[0].dtype == pl.String
        with pytest.raises(pl.exceptions.InvalidOperationError, match=escape(message)):
            query.collect(engine="in-memory")
        return
    with pytest.raises(pl.exceptions.InvalidOperationError, match=escape(message)):
        query.collect_schema()


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 retained Null shift validation")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("layout", ["dual_compound", "scalar_compound", "vector_compound"])
@pytest.mark.parametrize(
    ("offset", "exception", "message"),
    [
        (2**63, pl.exceptions.ComputeError, "shift value 'n' must not be null|invalid value of 'n' in shift"),
        ("missing", pl.exceptions.ColumnNotFoundError, 'unable to find column "missing"'),
        ("v", pl.exceptions.ShapeError, "'n' must be a scalar value"),
    ],
)
def test_efi_retained_null_validates_shift(
    engine: str, layout: str, offset: int | str, exception: type[Exception], message: str
) -> None:
    frame = pl.LazyFrame({"v": [None] * 4})
    price = pl.col("v") / 2.0 if layout == "dual_compound" else pl.lit(None)
    volume = (pl.col("v").first() if layout == "scalar_compound" else pl.col("v")) / 2.0
    query = frame.select(ti.efi(price, volume, 2, mamode="midpoint", talib=False, offset=offset))
    with pytest.raises(exception, match=message):
        query.collect(engine=engine)
