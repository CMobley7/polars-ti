# -*- coding: utf-8 -*-
"""Unit tests for polars_ti/candles/cdl_inside.py Polars implementation."""

import subprocess
import sys
from datetime import date
from decimal import Decimal
from io import BytesIO, StringIO

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.candles.cdl_inside import cdl_inside


class TestPlCdlInside:
    """Tests for pl_cdl_inside."""

    def test_detects_inside_bar(self):
        """Test that inside bars are detected correctly."""
        df = pl.DataFrame(
            {
                "open": [100.0, 100.0, 98.0],
                "high": [110.0, 105.0, 100.0],  # Decreasing highs
                "low": [90.0, 92.0, 95.0],  # Increasing lows
                "close": [105.0, 102.0, 99.0],
            }
        )
        result = df.select(cdl_inside("open", "high", "low", "close"))["CDL_INSIDE"]
        # Index 1 and 2 should be inside bars
        assert result.to_list()[1] == 100  # First inside bar
        assert result.to_list()[2] == 100  # Second inside bar

    def test_no_inside_bar_higher_high(self):
        """Test no detection when high is higher than previous."""
        df = pl.DataFrame(
            {
                "open": [95.0, 100.0, 110.0],
                "high": [100.0, 110.0, 120.0],  # Increasing highs
                "low": [90.0, 92.0, 95.0],
                "close": [98.0, 105.0, 115.0],
            }
        )
        result = df.select(cdl_inside("open", "high", "low", "close"))["CDL_INSIDE"]
        # Should not detect inside bar when high increases
        assert result.to_list()[1] == 0
        assert result.to_list()[2] == 0

    def test_custom_scalar(self):
        """Test that custom scalar is applied."""
        df = pl.DataFrame(
            {
                "open": [100.0, 100.0],
                "high": [110.0, 105.0],
                "low": [90.0, 92.0],
                "close": [105.0, 102.0],
            }
        )
        result = df.select(cdl_inside("open", "high", "low", "close", scalar=50.0))["CDL_INSIDE"]
        assert result.to_list()[1] == 50

    def test_first_value_is_zero(self):
        """Test that first value is 0 (no previous bar to compare)."""
        df = pl.DataFrame(
            {
                "open": [100.0, 100.0, 98.0],
                "high": [110.0, 105.0, 100.0],
                "low": [90.0, 92.0, 95.0],
                "close": [105.0, 102.0, 99.0],
            }
        )
        result = df.select(cdl_inside("open", "high", "low", "close"))["CDL_INSIDE"]
        assert result.to_list()[0] == 0

    def test_asbool_returns_boolean(self):
        """Test that asbool=True returns boolean values."""
        df = pl.DataFrame(
            {
                "open": [100.0, 100.0],
                "high": [110.0, 105.0],
                "low": [90.0, 92.0],
                "close": [105.0, 102.0],
            }
        )
        result = df.select(cdl_inside("open", "high", "low", "close", asbool=True))["CDL_INSIDE"]
        assert result.dtype == pl.Boolean
        assert result.to_list()[1] is True

    def test_offset_shifts_result(self):
        """Test that offset shifts the result."""
        df = pl.DataFrame(
            {
                "open": [100.0, 100.0, 98.0],
                "high": [110.0, 105.0, 100.0],
                "low": [90.0, 92.0, 95.0],
                "close": [105.0, 102.0, 99.0],
            }
        )
        result = df.select(cdl_inside("open", "high", "low", "close", offset=1))["CDL_INSIDE"]
        # With offset=1, values should be shifted forward
        assert result.to_list()[0] is None  # First value becomes null
        assert result.to_list()[2] == 100  # Inside bar shifted from index 1 to 2

    def test_with_null_values(self):
        """Handles null values gracefully."""
        df = pl.DataFrame(
            {
                "open": [None] + [100.0] * 9,
                "high": [110.0] * 10,
                "low": [90.0] * 10,
                "close": [105.0] * 10,
            }
        )
        result = df.select(cdl_inside("open", "high", "low", "close"))
        assert result.height == 10

    def test_with_zeros(self):
        """Handles zero values."""
        df = pl.DataFrame(
            {
                "open": [0.0] * 5 + [100.0] * 5,
                "high": [0.0] * 4 + [110.0, 105.0, 100.0, 95.0, 90.0, 85.0],
                "low": [0.0] * 4 + [90.0, 92.0, 95.0, 97.0, 85.0, 80.0],
                "close": [0.0] * 5 + [105.0] * 5,
            }
        )
        result = df.select(cdl_inside("open", "high", "low", "close"))
        assert result.height == 10

    def test_lazy_execution(self):
        """Works with LazyFrame."""
        df = pl.DataFrame(
            {
                "open": [100.0, 100.0, 98.0],
                "high": [110.0, 105.0, 100.0],
                "low": [90.0, 92.0, 95.0],
                "close": [105.0, 102.0, 99.0],
            }
        )
        lazy_df = df.lazy()
        result = lazy_df.select(cdl_inside("open", "high", "low", "close")).collect()
        assert "CDL_INSIDE" in result.columns


def _inside_missing_frame(column: str, missing: float | None, dtype: pl.DataType) -> pl.DataFrame:
    highs = [12.0, 10.0, 9.5, 9.0, 8.0]
    lows = [0.0, 1.0, 2.0, 3.0, 4.0]
    (highs if column == "high" else lows)[2] = missing
    return pl.DataFrame(
        {
            "high": pl.Series(highs, dtype=dtype),
            "low": pl.Series(lows, dtype=dtype),
            "open": [None] * 5,
            "close": [np.nan] * 5,
        }
    )


def _assert_inside(output: pl.Series, values: list[bool | int | None], asbool: bool) -> None:
    assert output.name == "CDL_INSIDE"
    assert output.dtype == (pl.Boolean if asbool else pl.Int64)
    assert output.is_null().to_list() == [value is None for value in values]
    assert output.to_list() == values


@pytest.mark.parametrize("column", ["high", "low"])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("asbool", [True, False])
def test_inside_nan_matches_null_at_current_and_previous_rows(column, dtype, asbool):
    """The missing range affects both its own bar and the next bar."""
    nullable = _inside_missing_frame(column, None, dtype)
    frame = _inside_missing_frame(column, np.nan, dtype)
    expected = [None, True, None, None, True] if asbool else [0, 100, 0, 0, 100]
    direct = cdl_inside("open", "high", "low", "close", asbool=asbool)
    computed = cdl_inside(
        "open", (pl.col("high") + 0).alias("h"), (pl.col("low") + 0).alias("l"), "close", asbool=asbool
    )

    _assert_inside(nullable.select(direct).to_series(), expected, asbool)
    _assert_inside(frame.select(direct).to_series(), expected, asbool)
    query = frame.lazy().select(computed)
    assert query.collect_schema() == nullable.select(direct).schema
    for engine in ("in-memory", "streaming"):
        _assert_inside(query.collect(engine=engine).to_series(), expected, asbool)


@pytest.mark.parametrize(
    ("high", "low"),
    [
        ([12.0, np.nan, 11.0], [2.0, 1.0, 0.0]),
        ([10.0, 11.0, 12.0], [1.0, np.nan, 2.0]),
    ],
)
def test_inside_definitive_false_dominates_missing_comparison(high, low):
    """Nullable AND yields false when the other operand disproves containment."""
    frame = pl.DataFrame({"high": high, "low": low})
    result = frame.select(cdl_inside("open", "high", "low", "close", asbool=True))
    _assert_inside(result.to_series(), [None, False, False], True)


def test_inside_infinities_ties_scalar_and_offset():
    """Infinities participate in ordering and boundary ties stay outside."""
    frame = pl.DataFrame({"high": [np.inf, 10, 10, 9, 8], "low": [-np.inf, 1, 2, 2, 3]})
    boolean = frame.select(cdl_inside("open", "high", "low", "close", asbool=True, offset=-1))
    scaled = frame.select(cdl_inside("open", "high", "low", "close", scalar=30, offset=1))
    _assert_inside(boolean.to_series(), [True, False, False, True, None], True)
    _assert_inside(scaled.to_series(), [None, 0, 30, 0, 0], False)


def test_inside_accessor_study_and_pattern():
    """The DataFrame entry points use ranges even when open and close are missing."""
    frame = _inside_missing_frame("low", np.nan, pl.Float64)
    expected = [0, 100, 0, 0, 100]
    study = ti.Study(name="inside range", ti=[dict(kind="cdl_inside")])
    for result in (
        frame.ti.cdl_inside(),
        ti.cdl_pattern(frame, name="inside").select("CDL_INSIDE"),
        frame.ti.study(study, errors="raise", talib=False).select("CDL_INSIDE"),
    ):
        _assert_inside(result.to_series(), expected, False)


@pytest.mark.parametrize(
    "dtype, lower, upper",
    [
        (pl.Decimal(20, 2), Decimal("10000000000000000.00"), Decimal("10000000000000000.01")),
        (pl.Int64, 2**53 + 3, 2**53 + 4),
        (pl.UInt64, 2**63 + 1, 2**63 + 2),
        (pl.Int128, -(2**100) - 1, -(2**100)),
        (pl.UInt128, 2**100, 2**100 + 1),
        (pl.Date, date(2000, 1, 1), date(2000, 1, 2)),
        (pl.String, "NaN", "other"),
        (pl.Binary, b"NaN", b"\xff"),
        (pl.Categorical, "NaN", "other"),
        (pl.Enum(["NaN", "other"]), "NaN", "other"),
        (pl.Boolean, False, True),
    ],
)
def test_inside_keeps_original_operand_order_and_schema(dtype, lower, upper):
    """Both exact operand positions keep the original comparison and dtype."""
    one_group = pl.DataFrame(
        {
            "high": pl.Series([upper, lower, None, upper, lower], dtype=dtype),
            "low": pl.Series([lower, upper, None, lower, upper], dtype=dtype),
            "group": [0] * 5,
        }
    )
    frame = pl.concat([one_group, one_group.with_columns(group=pl.lit(1, pl.Int64))], rechunk=False)
    assert frame["high"].n_chunks() == 2
    high, low = pl.col("high"), pl.col("low")
    parent = (high < high.shift(1)) & (low > low.shift(1))
    actual = cdl_inside("open", high.alias("h"), low.alias("l"), "close", asbool=True)
    expected = frame.select(parent.alias("CDL_INSIDE")).to_series().to_list()
    assert expected == [None, True, None, None, True, False, True, None, None, True]
    _assert_inside(frame.select(actual).to_series(), expected, True)
    comparisons = actual.meta.undo_aliases().meta.pop()
    operands = [
        child.alias(f"arg_{index}_{side}")
        for index, cmp in enumerate(comparisons)
        for side, child in enumerate(cmp.meta.pop())
    ]
    assert len(operands) == 4
    assert frame.lazy().select(operands).collect_schema().dtypes() == [dtype] * 4

    for engine in ("in-memory", "streaming"):
        _assert_inside(frame.lazy().select(actual).collect(engine=engine).to_series(), expected, True)
        grouped = frame.lazy().select(actual.over("group")).collect(engine=engine).to_series()
        _assert_inside(grouped, [None, True, None, None, True] * 2, True)


@pytest.mark.parametrize("dtype", [pl.Int16, pl.Float32, pl.Float64])
def test_inside_grouped_unknown_price_matches_materialized_dtype(dtype):
    """A supported Unknown declaration preserves grouping and resolves its true dtype."""
    values = [12, 10, 9, 8] if dtype == pl.Int16 else [12, 10, np.nan, 8]
    frame = pl.DataFrame(
        {
            "group": [0, 1] * 4,
            "high": pl.Series([value for value in values for _ in range(2)], dtype=dtype),
            "low": [0, 0, 1, 1, 2, 2, 3, 3],
            "excluded": [b"x"] * 8,
        }
    ).lazy()
    source = frame.with_columns(adjusted=pl.when(pl.lit(False)).then(pl.col("excluded") * 1).otherwise(pl.col("high")))
    assert source.collect_schema()["adjusted"] == pl.Unknown
    materialized = source.collect(engine="in-memory")
    assert materialized.schema["adjusted"] == dtype
    high, low = pl.col("adjusted"), pl.col("low")
    parent = ((high < high.shift(1)) & (low > low.shift(1))).alias("parent")
    actual = cdl_inside("open", high.alias("h"), (low + 0).alias("l"), "close", asbool=True)
    # A typed null reference states the desired behavior independently of NaN ordering.
    expected = [[None, True, True, True]] * 2 if dtype == pl.Int16 else [[None, True, None, None]] * 2
    for engine in ("in-memory", "streaming"):
        historical = source.group_by("group", maintain_order=True).agg(parent).collect(engine=engine)
        assert historical["parent"].to_list() == (expected if dtype == pl.Int16 else [[None, True, False, True]] * 2)
        for current in (source, materialized.lazy()):
            grouped = current.group_by("group", maintain_order=True).agg(actual).collect(engine=engine)
            assert grouped.schema["CDL_INSIDE"] == pl.List(pl.Boolean)
            assert grouped["CDL_INSIDE"].to_list() == expected


def test_inside_mixed_computed_float_and_exact_operand():
    """A Float32 NaN and an exact UInt64 near-tie keep their independent semantics."""
    base = 2**63 + 1
    frame = pl.DataFrame(
        {
            "high": pl.Series([12.0, np.nan, 10.0, 9.0], dtype=pl.Float32),
            "low": pl.Series([base + step for step in range(4)], dtype=pl.UInt64),
        }
    )
    actual = cdl_inside("open", (pl.col("high") / 2).alias("h"), (pl.col("low") + 0).alias("l"), "close", asbool=True)
    for engine in ("in-memory", "streaming"):
        _assert_inside(frame.lazy().select(actual).collect(engine=engine).to_series(), [None, None, None, True], True)


def test_inside_typed_null_preserves_nullable_and():
    """An all-null range preserves the other comparison's definitive false."""
    frame = pl.DataFrame({"high": pl.Series([None] * 3, dtype=pl.Null), "low": [1, 2, 2]})
    actual = cdl_inside("open", "high", "low", "close", asbool=True)
    _assert_inside(frame.select(actual).to_series(), [None, None, False], True)


def _check_native_round_trip() -> None:
    decimal_type = pl.Decimal(20, 2)
    lower, upper = Decimal("10000000000000000.00"), Decimal("10000000000000000.01")
    exact = pl.DataFrame(
        {
            "high": pl.Series([upper, lower], dtype=decimal_type),
            "low": pl.Series([2**63 + 1, 2**63 + 2], dtype=pl.UInt64),
        }
    )
    for asbool in (True, False):
        expression = cdl_inside("open", "high", "low", "close", asbool=asbool)
        restored = [
            pl.Expr.deserialize(BytesIO(expression.meta.serialize(format="binary")), format="binary"),
            pl.Expr.deserialize(StringIO(expression.meta.serialize(format="json")), format="json"),
        ]
        for candidate in [expression, *restored]:
            for missing in (np.nan, None):
                expected = [None, True, None, None, True] if asbool else [0, 100, 0, 0, 100]
                result = _inside_missing_frame("low", missing, pl.Float64).select(candidate)
                _assert_inside(result.to_series(), expected, asbool)
            _assert_inside(exact.select(candidate).to_series(), [None, True] if asbool else [0, 100], asbool)


def test_inside_raw_expression_serializes_without_cloudpickle():
    """Binary and JSON expressions round-trip without a Python dtype callback or UDF."""
    script = """
import runpy
import sys

sys.modules["cloudpickle"] = None
try:
    import cloudpickle
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("cloudpickle unexpectedly imported")

runpy.run_path(sys.argv[1])["_check_native_round_trip"]()
"""
    child = subprocess.run([sys.executable, "-c", script, __file__], check=False, capture_output=True, text=True)
    assert child.returncode == 0, child.stdout + child.stderr


def _inside_object_frame(*columns: str) -> pl.DataFrame:
    frame = pl.DataFrame({"open": [2.0, 3.0], "high": [12, 10], "low": [0, 1], "close": [2.0, 3.0]})
    return frame.with_columns(pl.Series(column, frame[column].to_list(), dtype=pl.Object) for column in columns)


@pytest.mark.parametrize("columns", [("high",), ("low",), ("high", "low")], ids=["high", "low", "both"])
@pytest.mark.parametrize("engine", ["eager", "in-memory", "streaming"])
def test_inside_object_comparison_raises_catchable_polars_error(columns, engine):
    """An unsupported Object range fails like other non-comparable input dtypes."""
    frame = _inside_object_frame(*columns)
    expression = cdl_inside("open", "high", "low", "close")
    with pytest.raises(pl.exceptions.InvalidOperationError) as failure:
        if engine == "eager":
            frame.select(expression)
        else:
            frame.lazy().select(expression).collect(engine=engine)
    assert isinstance(failure.value, Exception)
    assert not isinstance(failure.value, pl.exceptions.PanicException)


@pytest.mark.parametrize("column", ["high", "low"])
@pytest.mark.parametrize("errors", ["ignore", "warn"])
def test_inside_study_continues_after_object_input(column, errors):
    """Study skips the unsupported range and emits the following indicator."""
    frame = _inside_object_frame(column)
    study = ti.Study(name="inside with unsupported range", ti=[dict(kind="cdl_inside"), dict(kind="sma", length=1)])
    if errors == "warn":
        with pytest.warns(RuntimeWarning, match="cdl_inside.*InvalidOperationError"):
            result = frame.ti.study(study, errors=errors)
    else:
        result = frame.ti.study(study, errors=errors)
    assert "CDL_INSIDE" not in result.columns
    assert result["SMA_1"].to_list() == [2.0, 3.0]


@pytest.mark.parametrize("column", ["high", "low"])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    "dtype, values",
    [
        (pl.List(pl.Int64), [[2], [1]]),
        (pl.Array(pl.Int64, 1), [[2], [1]]),
        (pl.Struct({"value": pl.Int64}), [{"value": 2}, {"value": 1}]),
    ],
)
def test_inside_noncomparable_ranges_keep_parent_error_class(column, engine, dtype, values):
    """Nested price dtypes still fail like the original comparisons."""
    frame = pl.DataFrame({"high": [12, 10], "low": [0, 1]}).with_columns(pl.Series(column, values, dtype=dtype))
    high, low = pl.col("high"), pl.col("low")
    parent = (high < high.shift(1)) & (low > low.shift(1))
    for expression in (parent, cdl_inside("open", high, low, "close")):
        query = frame.lazy().select(expression)
        with pytest.raises(pl.exceptions.InvalidOperationError):
            query.collect(engine=engine)
