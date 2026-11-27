"""Public regression tests for AOBV on the Polars 2.1 streaming boundary."""

from math import isnan

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils._polars import POLARS_21
from tests.test_integer_volume_accumulators import _legacy_obv


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 scalar projection")
@pytest.mark.parametrize("size", [0, 1, 6])
@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("mode", ["ema", "midpoint"])
@pytest.mark.parametrize("offset", [0, -1, 1])
def test_aobv_adaptive_scalar_extrema(size: int, engine: str, mode: str, offset: int) -> None:
    frame = pl.LazyFrame({"v": pl.Series([None] * size, dtype=pl.Null)})
    close, volume = pl.lit(1).alias("price"), -((pl.nth(0).last()) / 2.0)
    kwargs = {} if not Imports["talib"] else {"talib": False}
    fields = ti.aobv(
        close, volume, fast=2, slow=3, min_lookback=True, max_lookback=2**32, mamode=mode, offset=offset, **kwargs
    )
    first_three = [field.meta.output_name() for field in fields[:3]]
    planned_raw = frame.select(_legacy_obv(close, volume).alias("OBV")).collect_schema()["OBV"]
    for selected in ([fields[0]], [fields[1]], [fields[2]], fields):
        query = frame.select(selected)
        planned = query.collect_schema()
        for name in first_three:
            if name in planned:
                assert planned[name] == planned_raw
        actual = query.collect(engine=engine)
        assert actual.height == 1
        for name in first_three:
            if name in actual:
                assert actual[name].dtype == pl.Float64
                assert actual[name].to_list() == [None]
        if len(selected) == len(fields):
            assert actual.dtypes[3:] == [pl.Float64, pl.Float64, pl.Int64, pl.Int64]
            if offset:
                assert actual.row(0) == (None,) * 7
            else:
                fast, slow, long_flag, short_flag = actual.row(0)[3:]
                assert (long_flag, short_flag) == (0, 0)
                if mode == "midpoint":
                    assert fast is None and slow is None
                else:
                    assert isnan(fast) and isnan(slow)


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 dtype callback")
@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
def test_aobv_defers_resolved_caller_and_reuses_concrete_null_path(engine: str) -> None:
    frame = pl.LazyFrame({"v": pl.Series([None] * 4, dtype=pl.Null)})
    events: list[tuple[bool, pl.DataType]] = []

    def resolve(expression: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        events.append((expression.meta.eq(pl.col("v")), dtype))
        return expression.last() / 2.0

    volume = pl.nth(0).pipe_with_dtype(resolve)
    fields = ti.aobv(pl.lit(1), volume, fast=2, slow=3, talib=False)
    query = frame.select(fields)
    assert events == []
    expected = frame.select(ti.aobv(pl.lit(1), pl.col("v").last() / 2.0, fast=2, slow=3, talib=False))
    assert_frame_equal(query.collect(engine=engine), expected.collect(engine=engine), check_exact=True)
    assert events and all(resolved and dtype == pl.Null for resolved, dtype in events)


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 scalar projection")
@pytest.mark.parametrize("leaf", [0, 1, 2])
@pytest.mark.parametrize(
    ("offset", "exception", "message"),
    [
        (2**63, pl.exceptions.ComputeError, "invalid value of 'n' in shift"),
        ("missing", pl.exceptions.ColumnNotFoundError, 'unable to find column "missing"'),
        ("v", pl.exceptions.ShapeError, "'n' must be a scalar value"),
    ],
)
def test_aobv_scalar_shift_keeps_original_validation(
    leaf: int, offset: int | str, exception: type[Exception], message: str
) -> None:
    frame = pl.LazyFrame({"v": pl.Series([None] * 6, dtype=pl.Null)})
    fields = ti.aobv(pl.lit(1), pl.col("v").first() / 2.0, talib=False, offset=offset)
    with pytest.raises(exception, match=message):
        frame.select(fields[leaf]).collect(engine="streaming")


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 offset conversion boundary")
def test_aobv_custom_offset_is_parsed_once_per_original_leaf() -> None:
    class Offset:
        def __init__(self) -> None:
            self.events: list[int] = []
            self.comparisons = 0

        def __ne__(self, other: object) -> bool:
            self.comparisons += 1
            if self.comparisons > 1:
                raise ValueError("repeated offset comparison")
            return True

        def __index__(self) -> int:
            periods = (0, 1, -1, 2, -2, 0, 1)
            period = periods[len(self.events) % len(periods)]
            self.events.append(period)
            return period

    offset = Offset()
    frame = pl.LazyFrame({"v": pl.Series([None] * 4, dtype=pl.Null)})
    fields = ti.aobv(
        pl.lit(1), pl.col("v").first() / 2.0, fast=2, slow=3, min_lookback=1, max_lookback=3, talib=False, offset=offset
    )
    parsed = offset.events.copy()
    assert parsed[:7] == [0, 1, -1, 2, -2, 0, 1]
    assert len(parsed) <= 8
    result = frame.select(fields).collect(engine="streaming")
    assert result.height == 1
    assert result.row(0)[:3] == (None, None, None)
    assert offset.events == parsed
    assert offset.comparisons == 1


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 dtype callback")
@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize(
    ("declared", "planned", "physical", "expected"),
    [
        (pl.Null, pl.Int32, pl.Float32, [None] * 4),
        (pl.Float32, pl.Float32, pl.Float32, [0.0, 2.0, None, 6.0]),
        (pl.UInt128, pl.UInt128, pl.UInt128, [0, 3, None, 6]),
    ],
)
def test_aobv_pure_caller_resolves_original_column_and_dtype(
    engine: str,
    declared: type[pl.DataType],
    planned: type[pl.DataType],
    physical: type[pl.DataType],
    expected: list[int | float | None],
) -> None:
    values = [None] * 4 if declared == pl.Null else [3, 2, None, 4]
    frame = pl.LazyFrame({"v": pl.Series(values, dtype=declared), "c": [1, 2, 1, 2]})
    events: list[pl.DataType] = []

    def resolve(operand: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        assert operand.meta.eq(pl.col("v"))
        events.append(dtype)
        if dtype == pl.Null:
            return operand.last() / pl.lit(2, dtype=pl.Float32)
        if dtype == pl.UInt128:
            return operand.first()
        assert dtype == pl.Float32
        return operand

    volume = pl.nth(0).pipe_with_dtype(resolve)
    options = {"talib": False} if Imports["talib"] else {}
    fields = ti.aobv("c", volume, fast=2, slow=3, min_lookback=1, max_lookback=3, mamode="midpoint", **options)
    query = frame.select(fields[0])
    assert not events
    if declared == pl.Null:
        amount = pl.col("v").last() / pl.lit(2, dtype=pl.Float32)
        expected_schema = frame.select(_legacy_obv(pl.col("c"), amount).alias("OBV")).collect_schema()
    else:
        expected_schema = pl.Schema({"OBV": planned})
    assert query.collect_schema() == expected_schema
    assert events and all(dtype == declared for dtype in events)
    if declared == pl.Null:
        # The archived fixed-Float32 witness invokes the resolver once fewer
        # than the rejected R10 graph on this isolated terminal.
        assert len(events) == 14
    events.clear()
    actual = query.collect(engine=engine)
    assert actual.schema == pl.Schema({"OBV": physical})
    assert actual["OBV"].to_list() == expected
    assert events and all(dtype == declared for dtype in events)
    if declared == pl.Null:
        assert len(events) == 14


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 dtype callback")
@pytest.mark.parametrize("terminal", ["schema", "auto", "in-memory", "streaming"])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("mode", ["ema", "midpoint"])
@pytest.mark.parametrize(
    ("failing", "expected_calls"),
    [
        ("volume", ("price", "volume")),
        ("price", ("price",)),
        ("both", ("price",)),
        ("nested", ("price", "volume", "nested")),
    ],
)
def test_aobv_pure_caller_error_precedence(
    terminal: str, full: bool, mode: str, failing: str, expected_calls: tuple[str, ...]
) -> None:
    frame = pl.LazyFrame({"v": [None] * 4, "c": [1, 2, 1, 2]})
    events: list[str] = []

    def nested(operand: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        assert operand.meta.eq(pl.col("v")) and dtype == pl.Null
        events.append("nested")
        raise ValueError("deterministic nested rejection on Null")

    def price_callback(operand: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        assert operand.meta.eq(pl.col("c")) and dtype == pl.Int64
        events.append("price")
        if failing in ("price", "both"):
            raise ValueError("deterministic price rejection on Int64")
        return operand

    def volume_callback(operand: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        assert operand.meta.eq(pl.col("v")) and dtype == pl.Null
        events.append("volume")
        if failing == "volume":
            raise ValueError("deterministic volume rejection on Null")
        return operand.last() / pl.lit(2, dtype=pl.Float32)

    price = pl.col("c").pipe_with_dtype(price_callback)
    volume = pl.nth(0).pipe_with_dtype(volume_callback)
    if failing == "nested":
        volume = volume.cast(pl.dtype_of(pl.nth(0).pipe_with_dtype(nested)))
    options = {"talib": False} if Imports["talib"] else {}
    fields = ti.aobv(price, volume, fast=2, slow=3, min_lookback=1, max_lookback=3, mamode=mode, **options)
    query = frame.select(fields if full else fields[0])
    assert not events
    rejected = expected_calls[-1]
    dtype_name = "Int64" if rejected == "price" else "Null"
    with pytest.raises(ValueError, match=f"deterministic {rejected} rejection on {dtype_name}"):
        if terminal == "schema":
            query.collect_schema()
        else:
            query.collect(engine=terminal)
    if failing == "nested" and mode == "ema":
        # EMA resolves its dtype-gated alternatives before reaching the nested cast.
        expected_calls = ("price", "volume") * 2 + ("price",) * 4 + ("volume", "volume", "nested")
    assert tuple(events) == expected_calls


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 dtype callback")
@pytest.mark.parametrize("mode", ["ema", "midpoint"])
def test_aobv_parameter_validation_precedes_all_caller_callbacks(mode: str) -> None:
    events: list[pl.DataType] = []

    def reject(operand: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        events.append(dtype)
        raise ValueError(f"unreached callback for {operand}")

    price = pl.col("c").pipe_with_dtype(reject)
    volume = pl.nth(0).pipe_with_dtype(reject)
    options = {"talib": False} if Imports["talib"] else {}
    invalid_offset = pl.lit(1)
    with pytest.raises(OverflowError, match="can't convert negative int to unsigned"):
        ti.aobv(price, volume, mamode=mode, min_lookback=-1, offset=invalid_offset, **options)
    with pytest.raises(TypeError, match="truth value of an Expr is ambiguous"):
        ti.aobv(price, volume, mamode=mode, min_lookback=1, offset=invalid_offset, **options)
    assert not events


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 MIDPOINT resolver")
@pytest.mark.parametrize(("leaf", "expected_calls"), [(0, 14), (5, 1216), (6, 1216), (None, 3690)])
def test_aobv_midpoint_resolves_each_flag_once_per_delta(leaf: int | None, expected_calls: int) -> None:
    frame = pl.LazyFrame({"v": [None] * 4, "c": [1, 2, 1, 2]})
    calls = 0

    def resolve(expression: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        nonlocal calls
        assert expression.meta.eq(pl.col("v")) and dtype == pl.Null
        calls += 1
        return expression.last() / pl.lit(2, dtype=pl.Float32)

    volume = pl.nth(0).pipe_with_dtype(resolve)
    fields = ti.aobv("c", volume, fast=2, slow=3, min_lookback=1, max_lookback=3, mamode="midpoint", talib=False)
    query = frame.select(fields if leaf is None else fields[leaf])
    assert calls == 0
    query.collect_schema()
    assert calls == expected_calls
    calls = 0
    query.collect(engine="in-memory")
    assert calls == expected_calls
