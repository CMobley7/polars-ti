"""Exact integer arithmetic and historical compatibility for WB_TSV."""

from fractions import Fraction
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from io import BytesIO, StringIO
from itertools import accumulate
from math import copysign, inf, isnan
from re import fullmatch
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports


def _rail_frame(last: int = 127) -> pl.DataFrame:
    return pl.DataFrame({"p": [127, -128, last], "v": [10, 8, 9]}, schema={"p": pl.Int8, "v": pl.Int8})


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("mode", ["sma", "MidPoint"])
@pytest.mark.parametrize("layout", ["named", "aliases", "staged"])
def test_exact_rail_fields(engine: Literal["in-memory", "streaming"], mode: str, layout: str) -> None:
    """Check the one-row terms and two-row signal after a signed rail crossing."""
    frame = _rail_frame().lazy()
    price, volume = pl.col("p"), pl.col("v")
    if layout == "staged":
        frame = frame.with_columns(price.shift(0), volume + pl.lit(0, dtype=pl.Int8))
    if layout == "aliases":
        price, volume = price.alias("price"), volume.alias("amount")
    raw, signal, ratio = ti.wb_tsv(price, volume, length=1, signal=2, mamode=mode)
    assert frame.select(raw).collect(engine=engine).to_series().to_list() == [None, -2040, 2295]
    assert frame.select(signal).collect(engine=engine).item(-1, 0) == float(Fraction(255, 2))
    assert frame.select(ratio).collect(engine=engine).item(-1, 0) == 18.0


@pytest.mark.parametrize("mode", ["sma", "midpoint"])
@pytest.mark.parametrize("field", [0, 1, 2], ids=["raw", "signal", "ratio"])
def test_independently_projected_asymmetric_fields(mode: str, field: int) -> None:
    """Use unequal movements so the raw and signal errors cannot cancel in the ratio."""
    exact = (2286, Fraction(2286 - 2040, 2), Fraction(2286, 123))
    expected = exact[field] if field == 0 else float(exact[field])
    assert _rail_frame(126).select(ti.wb_tsv("p", "v", 1, 2, mode)[field]).item(-1, 0) == expected


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("layout", ["over", "aggregation"])
@pytest.mark.parametrize("offset", [-1, 1])
def test_interleaved_groups_and_offset(engine: Literal["in-memory", "streaming"], layout: str, offset: int) -> None:
    """Apply each window and final field shift within the group, including a singleton."""
    frame = pl.DataFrame(
        {"key": [0, 1, 0, 1, 0, 1, 2], "p": [127, -128, -128, 127, 126, -128, 42], "v": [10, 1, 8, 2, 9, 4, 0]},
        schema={"key": pl.Int64, "p": pl.Int8, "v": pl.Int8},
    )
    source = pl.concat([frame.head(3), frame.slice(3)], rechunk=False).lazy()
    fields = ti.wb_tsv("p", "v", 1, 2, offset=offset)
    names = ["TSV_1_2", "TSVs_1_2", "TSVr_1_2"]
    field_types = [pl.Int64, pl.Float64, pl.Float64]
    raw_expected = [None, None, None, None, -2040, 510, None]
    if offset == -1:
        raw_expected = [-2040, 510, 2286, -1020, None, None, None]
    if layout == "over":
        query = source.select(field.over("key") for field in fields)
        schema = pl.Schema(dict(zip(names, field_types, strict=True)))
    else:
        query = source.group_by("key", maintain_order=True).agg(fields)
        schema = pl.Schema({"key": pl.Int64, **{name: pl.List(dtype) for name, dtype in zip(names, field_types)}})
    assert query.collect_schema() == schema
    result = query.collect(engine=engine)
    assert result.schema == schema
    if layout == "aggregation":
        result = result.explode(names)
        raw_expected = [raw_expected[index] for index in (0, 2, 4, 1, 3, 5, 6)]
    assert result[names[0]].to_list() == raw_expected
    signal_values = [value for value in result[names[1]].to_list() if value is not None and not isnan(value)]
    ratio_values = [value for value in result[names[2]].to_list() if value is not None and not isnan(value)]
    assert signal_values == ([123.0, -255.0] if offset == -1 else [])
    assert ratio_values == ([float(Fraction(2286, 123)), 4.0] if offset == -1 else [])


@pytest.mark.parametrize("drift", [0, 2, -2, -(2**31), 2**31 - 1])
@pytest.mark.parametrize("alias", [False, True])
def test_nonunit_drift_and_daily_gate(drift: int, alias: bool) -> None:
    """Use yesterday's movement for the gate and retain null operands with a zero gate."""
    prices = [127, -128, -128, 126, None, 127, -128, -128, 127]
    volumes = [7, 8, None, 9, 2, 2, -128, 4, 1]
    terms: list[int | None] = []
    for index, (price, volume) in enumerate(zip(prices, volumes, strict=True)):
        lagged = prices[index - drift] if 0 <= index - drift < len(prices) else None
        yesterday = prices[index - 1] if index else None
        if price is None or lagged is None or volume is None:
            terms.append(None)
        else:
            terms.append((price - lagged) * volume * int(yesterday is not None and price != yesterday))
    frame = pl.DataFrame({"p": prices, "v": volumes}, schema={"p": pl.Int8, "v": pl.Int8})
    price_expr = pl.col("p").alias("price") if alias else pl.col("p")
    raw = ti.wb_tsv(price_expr, "v", length=1, signal=1, drift=drift)[0]
    assert frame.select(raw).to_series().to_list() == terms


@pytest.mark.parametrize("operand", ["price", "volume"])
def test_aliased_inline_operand_keeps_historical_fields(operand: str) -> None:
    """Keep the complete historical call if either operand is computed inline."""
    price = pl.col("p").shift(0).alias("price") if operand == "price" else pl.col("p")
    volume = (pl.col("v") + pl.lit(0, dtype=pl.Int8)).alias("volume") if operand == "volume" else pl.col("v")
    frame = _rail_frame().select(ti.wb_tsv(price, volume, 1, 2))
    assert frame["TSV_1_2"].to_list() == [None, 8, -9]
    assert frame.row(-1) == (-9, -0.5, 18.0)


def test_wide_signal_cancellation_remains_backend_compatible() -> None:
    """Preserve existing wide SMA cancellation and MIDPOINT's exact extremum mean."""
    source = pl.DataFrame({"p": [0, 1, 0], "v": [0, 2**62, 2**62 - 1]})
    expected_raw = [None, 2**62, -(2**62 - 1)]
    for mode, expected in (("sma", 0.0), ("midpoint", 0.5)):
        result = source.select(ti.wb_tsv("p", "v", 1, 2, mode))
        assert result["TSV_1_2"].to_list() == expected_raw
        assert result["TSVs_1_2"][-1] == expected


def test_grouped_all_null_offset_keeps_version_specific_outcome() -> None:
    """Keep Polars 2.1's collection error and Polars 2.2's Float64 null lists."""
    source = pl.LazyFrame({"p": [None] * 4, "v": [None] * 4, "g": [0, 0, 1, 1]})
    source = source.with_columns(pl.col("p", "v") / 2.0)
    price, volume = pl.col("p").alias("price"), pl.col("v").alias("volume")
    query = source.group_by("g", maintain_order=True).agg(ti.wb_tsv(price, volume, 1, 2, offset=-1)[0])
    polars_floor = pl.__version__ == "2.1.0"
    assert query.collect_schema()["TSV_1_2"] == pl.List(pl.Int32 if polars_floor else pl.Float64)
    if polars_floor:
        with pytest.raises(pl.exceptions.SchemaError, match="cannot build list with different dtypes"):
            query.collect()
    else:
        assert query.collect()["TSV_1_2"].to_list() == [[None, None], [None, None]]


def test_pruned_callable_column_alias() -> None:
    """A schema-only pruned query preserves the baseline's twelve mapper calls."""
    calls: list[str] = []

    def rename(name: str) -> str:
        calls.append(name)
        if len(calls) > 12:
            raise ValueError("unexpected alias invocation")
        return "price"

    source = pl.LazyFrame(
        {"p": [0, 1, 3, 4], "v": [0, 1, 4, 2], "g": [0, 0, 1, 1]}, schema={"p": pl.Int16, "v": pl.Int16, "g": pl.Int8}
    )
    fields = ti.wb_tsv(pl.col("p").name.map(rename), "v", length=1, signal=2)
    assert source.with_columns(fields).select("g").collect_schema() == pl.Schema({"g": pl.Int8})
    assert calls == ["p"] * 12


def test_excluded_price_keeps_alias_error_first() -> None:
    """A Binary price renamer can fail before arithmetic supertype inference."""

    def reject(_: str) -> str:
        raise ValueError("caller rejects the price name")

    source = pl.LazyFrame({"p": [b"a", b"b"], "v": [2, 4]})
    raw = ti.wb_tsv(pl.col("p").name.map(reject), "v", 1, 2)[0]
    with pytest.raises(ValueError, match="caller rejects the price name"):
        source.select(raw).collect_schema()


@pytest.mark.parametrize("mode", ["sma", "midpoint"])
def test_installed_signal_binding_forwarding_and_pruning(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Forward exact terms to actual C, skip raw-only work and keep period one native."""
    if not Imports["talib"]:
        pytest.skip("requires genuine TA-Lib")
    binding = import_module("talib")
    original = getattr(binding, mode.upper())
    calls: list[tuple[npt.NDArray[np.float64], int, npt.NDArray[np.float64]]] = []

    def observe(values: npt.NDArray[np.float64], *, timeperiod: int) -> npt.NDArray[np.float64]:
        result = original(values, timeperiod=timeperiod)
        calls.append((values.copy(), timeperiod, result.copy()))
        return result

    monkeypatch.setattr(binding, mode.upper(), observe)
    raw, signal, _ = ti.wb_tsv("p", "v", 1, 2, mode)
    source = _rail_frame().lazy()
    source.select(raw).collect()
    assert not calls
    public = source.select(signal).collect().to_series()
    assert len(calls) == 1
    array, length, returned = calls[0]
    assert length == 2
    np.testing.assert_array_equal(array, [np.nan, -2040.0, 2295.0])
    np.testing.assert_array_equal(public.to_numpy(), returned)
    assert public.null_count() == 0
    calls.clear()
    period_one = source.select(ti.wb_tsv("p", "v", 1, 1, mode)[1]).collect().to_series()
    assert period_one.to_list() == [None, -2040.0, 2295.0]
    assert not calls


def test_ratio_preserves_ieee_division() -> None:
    """Expose signed infinities, zero-over-zero NaN and the sign of a finite zero."""
    frame = pl.DataFrame(
        {"p": [0, 127, 0, 127, 127, 127], "v": [0, 1, 1, 1, 0, 0]}, schema={"p": pl.Int8, "v": pl.Int8}
    )
    ratio = frame.select(ti.wb_tsv("p", "v", 1, 2, "sma")[2]).to_series()
    assert (ratio[2], ratio[3]) == (-inf, inf)
    assert isnan(ratio[5])
    negative = frame.with_columns(-pl.col("v")).select(ti.wb_tsv("p", "v", 1, 2)[2]).to_series()
    assert negative[4] == 0.0 and copysign(1.0, negative[4]) == -1.0


_Engine = Literal["in-memory", "streaming"]
_Encoding = Literal["binary", "json"]
_Value = int | float | None
_NAMES = ("TSV_1_2", "TSVs_1_2", "TSVr_1_2")


def _value_bits(value: _Value) -> str | int | None:
    return value.hex() if isinstance(value, float) else value


def _verify_columns(frame: pl.DataFrame, expected: tuple[list[_Value], ...]) -> None:
    assert frame.width == len(expected)
    for column, values in zip(frame, expected, strict=True):
        assert list(map(_value_bits, column)) == list(map(_value_bits, values)), column.name


def _expected_fields(raw: list[int | None], signal: int, mode: str) -> tuple[list[_Value], ...]:
    unavailable = float("nan") if Imports["talib"] and signal > 1 else None
    averages: list[_Value] = []
    ratios: list[_Value] = []
    for index, value in enumerate(raw):
        window = raw[max(0, index - signal + 1) : index + 1]
        terms = [term for term in window if term is not None]
        if len(terms) != signal:
            average = unavailable
        elif mode == "sma":
            average = float(Fraction(sum(terms), signal))
        else:
            average = float(Fraction(min(terms) + max(terms), 2))
        averages.append(average)
        if value is None or average is None:
            ratios.append(None)
        elif average == 0.0:
            ratios.append(float("nan") if value == 0 else copysign(inf, value) * copysign(1, average))
        else:
            ratios.append(value / average)
    return list(raw), averages, ratios


def test_public_accessor_and_lazy_projection() -> None:
    """Share the corrected defaults and exact output fields across public entry points."""
    source = _rail_frame(126)
    expected = _expected_fields([None, -2040, 2286], 2, "sma")
    _verify_columns(source.ti.wb_tsv("p", "v", length=1, signal=2), expected)
    appended = source.ti.wb_tsv("p", "v", length=1, signal=2, append=True)
    assert appended.columns == [*source.columns, *_NAMES]
    assert appended.select("p", "v").equals(source)
    fields = ti.wb_tsv("p", "v", 1, 2)
    lazy = source.lazy().with_columns(fields)
    for name, values in zip(_NAMES, expected, strict=True):
        _verify_columns(lazy.select(name).collect(), (values,))
    _verify_columns(appended.select(_NAMES), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("mode", ["sma", "midpoint"])
@pytest.mark.parametrize(
    "layout", ["price", "volume", "multikey", "dynamic", "rolling", "alias-key", "separate", "over"]
)
def test_group_keys_use_full_declared_schema(engine: _Engine, mode: str, layout: str) -> None:
    """Include actual operand keys in planning and check all physical group rows."""
    price_key = layout == "price"
    source = pl.LazyFrame(
        {"p": [5, 5, 5] if price_key else [127, -128, 126], "v": [2, 2, 2], "g": [0, 0, 0], "t": [0, 1, 2]},
        schema={"p": pl.Int8, "v": pl.Int8, "g": pl.Int8, "t": pl.Int64},
    )
    price, volume = pl.col("p"), pl.col("v")
    if layout in {"multikey", "rolling", "over"}:
        price, volume = price.alias("price"), volume.alias("amount")
    elif layout in {"dynamic", "alias-key"}:
        volume = volume.alias("amount")
    expressions = ti.wb_tsv(price, volume, 1, 2, mode)
    raw = [None, 0, 0] if price_key else [None, -510, 508]
    if layout == "over":
        query = source.select(field.over("v") for field in expressions)
        assert query.collect_schema() == pl.Schema(dict(zip(_NAMES, (pl.Int64, pl.Float64, pl.Float64), strict=True)))
        _verify_columns(query.collect(engine=engine), _expected_fields(raw, 2, mode))
        return
    if layout == "dynamic":
        query = source.group_by_dynamic("t", every="10i", group_by="v").agg(expressions)
    elif layout == "rolling":
        query = source.rolling("t", period="10i", group_by="v").agg(expressions)
    else:
        keys = {
            "price": ["p"],
            "volume": ["v"],
            "multikey": ["v", "g"],
            "alias-key": [pl.col("v").alias("key")],
            "separate": ["g"],
        }[layout]
        query = source.group_by(*keys, maintain_order=True).agg(expressions)
    planned = query.collect_schema()
    result = query.collect(engine=engine)
    assert result.schema == planned
    assert planned.dtypes()[-3:] == [pl.List(pl.Int64), pl.List(pl.Float64), pl.List(pl.Float64)]
    lengths = (1, 2, 3) if layout == "rolling" else (3,)
    assert result.height == len(lengths)
    for position, length in enumerate(lengths):
        selected = result.slice(position, 1).select(_NAMES).explode(list(_NAMES))
        _verify_columns(selected, _expected_fields(raw[:length], 2, mode))
    raw_projection = query.select(_NAMES[0]).collect(engine=engine)
    assert raw_projection.equals(result.select(_NAMES[0]))


@pytest.mark.parametrize("mode", ["sma", "midpoint"])
@pytest.mark.parametrize("layout", ["volume", "price", "rolling", "dense", "empty"])
def test_actual_c_grouped_and_dense_forwarding(monkeypatch: pytest.MonkeyPatch, mode: str, layout: str) -> None:
    """Forward completed exact windows through the actual one-input C binding."""
    if not Imports["talib"]:
        pytest.skip("requires genuine TA-Lib")
    binding = import_module("talib")
    original = getattr(binding, mode.upper())
    calls: list[tuple[npt.NDArray[np.float64], int, npt.NDArray[np.float64]]] = []

    def forward(array: npt.NDArray[np.float64], *, timeperiod: int) -> npt.NDArray[np.float64]:
        returned = original(array, timeperiod=timeperiod)
        calls.append((array.copy(), timeperiod, returned.copy()))
        return returned

    monkeypatch.setattr(binding, mode.upper(), forward)
    prices = [5, 5, 5] if layout == "price" else [127, -128, -127]
    source = pl.DataFrame(
        {"p": prices, "v": [8, 8, 8], "t": [0, 1, 2]}, schema={"p": pl.Int8, "v": pl.Int8, "t": pl.Int64}
    ).lazy()
    if layout == "empty":
        source = source.head(0)

    def projected(expr: pl.Expr) -> pl.LazyFrame:
        if layout == "rolling":
            return source.rolling("t", period="10i", group_by="v").agg(expr)
        if layout in {"price", "volume"}:
            return source.group_by("p" if layout == "price" else "v").agg(expr)
        return source.select(expr)

    drift = 0 if layout == "dense" else 1
    fields = ti.wb_tsv("p", "v", 1, 2, mode, drift)
    projected(fields[0]).collect()
    assert not calls
    output = projected(fields[1]).collect()
    signal = output[_NAMES[1]]
    expected_arrays = {
        "volume": [[float("nan"), -2040.0, 8.0]],
        "price": [[float("nan"), 0.0, 0.0]],
        "rolling": [[float("nan")], [float("nan"), -2040.0], [float("nan"), -2040.0, 8.0]],
        "dense": [[0.0, 0.0, 0.0]],
        "empty": [[0.0]],
    }[layout]
    assert len(calls) == len(expected_arrays)
    if layout == "rolling":
        # Window lengths distinguish calls even when Polars schedules them out of order.
        assert output["t"].to_list() == [0, 1, 2]
        calls.sort(key=lambda call: len(call[0]))
    for index, ((array, period, returned), expected) in enumerate(zip(calls, expected_arrays, strict=True)):
        assert array.dtype == np.float64 and period == 2
        np.testing.assert_array_equal(array, expected)
        result = signal[index] if layout in {"price", "volume", "rolling"} else signal
        assert result.null_count() == 0
        np.testing.assert_array_equal(result.to_numpy(), returned[: len(result)])
    calls.clear()
    projected(ti.wb_tsv("p", "v", 1, 1, mode, drift)[1]).collect()
    assert not calls


def test_genuine_historical_dense_int128_midpoint_declines() -> None:
    """Retain the legacy 128-bit conversion error on genuinely wide dense input."""
    if not Imports["talib"]:
        pytest.skip("requires genuine TA-Lib")
    source = pl.LazyFrame({"p": [1, 2, 3], "v": [1, 2, 3]}, schema={"p": pl.Int128, "v": pl.Int8})
    fields = ti.wb_tsv("p", "v", 1, 2, "midpoint", drift=0)
    assert source.select(fields[0]).collect().to_series().dtype == pl.Int128
    signal = source.select(fields[1])
    assert signal.collect_schema() == pl.Schema({_NAMES[1]: pl.Float64})
    with pytest.raises(pl.exceptions.InvalidOperationError, match="128-bit integer"):
        signal.collect()


def _codec() -> bool:
    if find_spec("cloudpickle") is None:
        with pytest.raises(PackageNotFoundError):
            version("cloudpickle")
        return False
    return True


def _serialized_buffer(payload: bytes | str) -> BytesIO | StringIO:
    return BytesIO(payload) if isinstance(payload, bytes) else StringIO(payload)


@pytest.mark.parametrize("encoding", ["binary", "json"])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int64, pl.Float64])
@pytest.mark.parametrize(("mode", "period"), [("sma", 2), ("midpoint", 2), ("midpoint", 1)])
def test_expr_and_lazy_frame_transport_without_cloudpickle(
    encoding: _Encoding, dtype: type[pl.DataType], mode: str, period: int
) -> None:
    """Round-trip native graphs and preserve the existing UDF serialization failures."""
    if _codec():
        pytest.skip("requires the no-cloudpickle environment")
    source = _rail_frame(126).cast({"p": dtype, "v": dtype}).lazy()
    source = source.with_columns(pl.lit(1).alias("key"))
    expressions = ti.wb_tsv(pl.col("p").alias("price"), "v", 1, period, mode)
    for index, expression in enumerate(expressions):
        has_udf = index != 0 and (mode == "sma" or (Imports["talib"] and period > 1))
        query = source.select(expression)
        if has_udf:
            with pytest.raises(pl.exceptions.ComputeError):
                expression.meta.serialize(format=encoding)
            with pytest.raises(pl.exceptions.ComputeError):
                query.serialize(format=encoding)
            continue
        reloaded = pl.Expr.deserialize(_serialized_buffer(expression.meta.serialize(format=encoding)), format=encoding)
        assert source.select(reloaded).collect_schema() == query.collect_schema()
        assert source.select(reloaded).collect().equals(query.collect())
        grouped = source.group_by("key", maintain_order=True).agg(reloaded)
        for original in (query, grouped):
            revived = pl.LazyFrame.deserialize(_serialized_buffer(original.serialize(format=encoding)), format=encoding)
            assert revived.collect_schema() == original.collect_schema()
            assert revived.collect().equals(original.collect())


@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int64, pl.Float64])
def test_raw_dependency_projection(dtype: type[pl.DataType]) -> None:
    """Keep public root multiplicity, order, and single-column expansion."""
    fields = ti.wb_tsv("p", "v", 1, 2, "midpoint")
    roots = fields[0].meta.root_names()
    assert roots == ["v", "p", "p", "p"]
    assert not fields[0].meta.has_multiple_outputs()
    assert [expr.meta.output_name() for expr in fields] == list(_NAMES)
    source = _rail_frame().cast({"p": dtype, "v": dtype}).lazy().with_columns(extra=pl.lit(2))
    projected = source.select(list(dict.fromkeys(roots))).select(fields[0]).collect()
    assert projected.equals(source.select(fields[0]).collect())


@pytest.mark.parametrize("operands", ["price", "volume", "both"])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int64, pl.Float64])
def test_raw_undo_aliases_removes_nested_user_naming(operands: str, dtype: type[pl.DataType]) -> None:
    """Remove both a volume output alias and any actual caller mapper."""
    frame = _rail_frame().cast({"p": dtype, "v": dtype}).lazy()
    calls: list[str] = []

    def reject(name: str) -> str:
        calls.append(name)
        raise ValueError("detached naming function")

    price, volume = pl.col("p"), pl.col("v")
    if operands in {"price", "both"}:
        price = price.name.map(reject)
    volume = volume.name.map(reject) if operands in {"volume", "both"} else volume.alias("amount")
    expression = ti.wb_tsv(price, volume, 1, 2, "midpoint")[0].meta.undo_aliases()
    assert expression.meta.output_name() == "v"
    frame.select(expression).collect()
    assert calls == []


class _UnreadMeta(pl.Expr):
    @property
    def meta(self) -> pl.expr.meta.ExprMetaNameSpace:
        """Fail if admission invokes caller-overridden metadata."""
        raise AssertionError("caller metadata was read")


class _InheritedUnreadMeta(_UnreadMeta):
    """Carry inherited harmless lookup and the real Polars native handle."""


@pytest.mark.parametrize("operand", [0, 1])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Float64])
def test_unread_metadata_subclass_remains_eligible(operand: int, dtype: type[pl.DataType]) -> None:
    """Inspect canonical metadata on both operands while retaining normal value behavior."""
    operands = [pl.col("p"), pl.col("v")]
    operands[operand] = _InheritedUnreadMeta._from_pyexpr(operands[operand]._pyexpr)
    expected = [None, -2040, 2295]
    source = _rail_frame().cast({"p": dtype, "v": dtype})
    raw = source.select(ti.wb_tsv(*operands, 1, 2)[0]).to_series()
    assert raw.to_list() == expected
    assert raw.dtype == (pl.Int64 if dtype == pl.Int8 else pl.Float64)


@pytest.mark.parametrize("field", [1, 2])
def test_midpoint_undo_aliases_preserves_backend_owned_naming(field: int) -> None:
    """Retain the original mapper sequence from the signal fields' backend."""
    calls: list[str] = []

    def reject(name: str) -> str:
        calls.append(name)
        raise ValueError("original mapper", name)

    operands = [pl.col(name).name.map(reject) for name in ("p", "v")]
    expression = ti.wb_tsv(*operands, 1, 2, "midpoint")[field].meta.undo_aliases()
    query = _rail_frame().lazy().select(expression)
    if Imports["talib"]:
        assert query.collect_schema() == pl.Schema({"v": pl.Float64})
        assert query.collect().height == 3
        assert calls == []
    else:
        with pytest.raises(ValueError, match="original mapper"):
            query.collect_schema()
        assert calls == ["v"]


class _CallerFailure(ValueError):
    """An exact caller-owned exception independent of Polars error rendering."""


class _Length(int):
    """A caller-owned option that cannot enter the exact built-in domain."""


class _Mode(str):
    """A caller-owned mode that cannot enter the exact built-in domain."""


@pytest.mark.parametrize("operand", ["price", "volume"])
def test_reported_expr_proxy_preserves_first_actual_operation(operand: str) -> None:
    """Let the original caller hook win without speculative metaclass equality."""
    events: list[tuple[str, int | bool]] = []
    sentinel = _CallerFailure("reported Expr caller", 29)

    class ForeignMeta(type):
        def __eq__(self, other: object) -> bool:
            """Make observable any speculative metaclass comparison."""
            events.append(("metaclass equality", False))
            raise AssertionError("compared caller metaclass")

        __hash__ = type.__hash__

    class Proxy(metaclass=ForeignMeta):
        __class__ = pl.Expr
        _pyexpr = None

        def diff(self, period: int) -> pl.Expr:
            """Publish the original price hook and object identity."""
            assert self is proxy
            events.append(("diff", period))
            raise sentinel

        def __mul__(self, right: pl.Expr) -> pl.Expr:
            assert self is proxy
            events.append(("multiply", type(right) is pl.Expr))
            raise sentinel

    proxy = Proxy()
    assert isinstance(proxy, pl.Expr)
    price = cast(pl.Expr, proxy) if operand == "price" else pl.col("p")
    volume = cast(pl.Expr, proxy) if operand == "volume" else pl.col("v")
    with pytest.raises(_CallerFailure) as captured:
        ti.wb_tsv(price, volume, 1, 2, "midpoint")
    assert captured.value is sentinel and captured.value.args == ("reported Expr caller", 29)
    assert events == ([("diff", 1)] if operand == "price" else [("multiply", True)])


@pytest.mark.parametrize("inherited", [False, True])
def test_raw_class_dictionary_collision_defers_to_caller(inherited: bool) -> None:
    """A late foreign key can win an actual lookup even after a canonical entry."""
    sentinel = _CallerFailure("colliding class key", 29)

    def operands(padding: int) -> tuple[pl.Expr, list[tuple[str, str | int]]]:
        events: list[tuple[str, str | int]] = []
        active = False

        class ForeignKey(str):
            def __hash__(self) -> int:
                return hash("diff")

            def __eq__(self, other: object) -> bool:
                if active:
                    events.append(("key", str(other)))
                return active and type(other) is str and other == "diff"

        def caller_diff(self: pl.Expr, period: int) -> pl.Expr:
            assert self is price
            events.append(("diff", period))
            raise sentinel

        namespace = {str(index): index for index in range(padding)}
        namespace.update(__getattribute__=object.__getattribute__, _pyexpr=None)
        deleted = ForeignKey("temporary")
        namespace[deleted] = 0
        namespace["diff"] = pl.Expr.diff
        del namespace[deleted]
        namespace[ForeignKey("retained")] = caller_diff
        cls = type("CollidingPrice", (pl.Expr,), namespace)
        if inherited:
            cls = type("InheritedPrice", (cls,), {})
        price = cls._from_pyexpr(pl.col("p")._pyexpr)
        active = True
        return price, events

    for padding in range(200):
        price, before = operands(padding)
        try:
            price.diff(1)
        except _CallerFailure as captured:
            assert captured is sentinel and before == [("key", "diff"), ("diff", 1)]
            break
    else:
        pytest.fail("collision fixture did not reach the historical lookup on this interpreter")
    price, after = operands(padding)
    with pytest.raises(_CallerFailure) as observed:
        ti.wb_tsv(price, "v", 1, 2, "midpoint")
    assert observed.value is sentinel and observed.value.args == ("colliding class key", 29)
    assert after == before


@pytest.mark.parametrize("colliding", [False, True])
def test_instance_storage_dict_subclass_is_read_passively(colliding: bool) -> None:
    """Bypass harmless dict method traps and let a foreign key win only on actual lookup."""
    events: list[tuple[str, str | int]] = []
    caller = _CallerFailure("colliding instance key", 29)

    class TrapDict(dict[str, object]):
        def trap(self, *args: object) -> None:
            """Detect speculative membership, iteration or method lookup."""
            raise AssertionError("called user dictionary method")

        __contains__ = __iter__ = items = get = trap

    class ForeignKey(str):
        def __hash__(self) -> int:
            return hash("diff")

        def __eq__(self, other: object) -> bool:
            events.append(("key", str(other)))
            return type(other) is str and other == "diff"

    price = pl.col("p")
    storage = TrapDict({"_pyexpr": price._pyexpr})
    if colliding:

        def caller_diff(period: int) -> pl.Expr:
            events.append(("diff", period))
            raise caller

        dict.__setitem__(storage, ForeignKey("lookup collision"), caller_diff)
    price.__dict__ = storage
    if colliding:
        with pytest.raises(_CallerFailure) as captured:
            ti.wb_tsv(price, "v", 1, 2)
        assert captured.value is caller and captured.value.args == ("colliding instance key", 29)
        assert events == [("key", "diff"), ("diff", 1)]
    else:
        assert _rail_frame().select(ti.wb_tsv(price, "v", 1, 2)[0]).to_series().to_list() == [None, -2040, 2295]
        assert events == []


def test_format_precedes_diff() -> None:
    """Let suffix formatting fail before looking up an effective diff binding."""
    events: list[tuple[str, str | int]] = []
    sentinel = _CallerFailure("length formatting failed", 27)

    class FormattingLength(int):
        def __format__(self, spec: str) -> str:
            events.append(("format", spec))
            raise sentinel

    price = pl.col("p")

    def caller_diff(period: int) -> pl.Expr:
        events.append(("diff", period))
        raise AssertionError("price checked before suffix")

    price.diff = caller_diff
    with pytest.raises(_CallerFailure) as captured:
        ti.wb_tsv(price, "v", FormattingLength(1), 2, "midpoint")
    assert captured.value is sentinel and captured.value.args == ("length formatting failed", 27)
    assert events == [("format", "")]


def test_offset_compares_once() -> None:
    """Compare the offset once for the whole set of published fields."""
    events: list[tuple[str, int]] = []

    class Offset(int):
        def __ne__(self, other: object) -> bool:
            assert type(other) is int
            events.append(("offset", other))
            return False

    fields = ti.wb_tsv("p", "v", 1, 2, "midpoint", offset=Offset(0))
    assert [field.meta.output_name() for field in fields] == list(_NAMES)
    assert events == [("offset", 0)]


def test_historical_amount_hook_precedes_fresh_drift_lookup() -> None:
    """Respect a caller replacing the price method during volume multiplication."""
    events: list[tuple[str, int]] = []
    price = pl.col("p")
    original = price.diff
    sentinel = _CallerFailure("updated drift", 19)

    class Volume(pl.Expr):
        def __mul__(self, right: pl.Expr) -> pl.Expr:
            events.append(("volume", 0))
            price.diff = fail_drift
            return super().__mul__(right)

    def first(period: int) -> pl.Expr:
        events.append(("daily", period))
        return original(period)

    def fail_drift(period: int) -> pl.Expr:
        events.append(("drift", period))
        raise sentinel

    price.diff = first
    volume = Volume._from_pyexpr(pl.col("v")._pyexpr)
    with pytest.raises(_CallerFailure) as captured:
        ti.wb_tsv(price, volume, 1, 2, drift=-1)
    assert captured.value is sentinel and captured.value.args == ("updated drift", 19)
    assert events == [("daily", 1), ("volume", 0), ("drift", -1)]


@pytest.mark.parametrize("binding", ["instance", "unbound", "noncallable"])
def test_effective_price_diff_binding_is_historical(binding: str) -> None:
    """Do not mask any caller-written instance binding of the non-data method."""
    sentinel = _CallerFailure("instance daily diff", 31)

    def reject(period: int) -> pl.Expr:
        assert period == 1
        raise sentinel

    price = pl.col("p")
    if binding == "instance":
        price.diff = reject
        with pytest.raises(_CallerFailure) as captured:
            ti.wb_tsv(price, "v", 1, 2)
        assert captured.value is sentinel
        return
    replacement = pl.Expr.diff if binding == "unbound" else None
    price.__dict__["diff"] = replacement
    failure = AttributeError if binding == "unbound" else TypeError
    with pytest.raises(failure) as historical:
        price.diff(1)
    with pytest.raises(failure) as observed:
        ti.wb_tsv(price, "v", 1, 2)
    assert observed.value.args == historical.value.args


def test_instance_volume_multiply_retains_special_method_lookup() -> None:
    """Allow a harmless instance attribute that Python ignores for multiplication."""
    volume = pl.col("v")

    def unexpected(_: pl.Expr) -> pl.Expr:
        raise AssertionError("instance-only multiplication was called")

    volume.__dict__["__mul__"] = unexpected
    volume.__dict__["__getattribute__"] = unexpected
    raw = _rail_frame().select(ti.wb_tsv("p", volume, 1, 2)[0]).to_series()
    assert raw.to_list() == [None, -2040, 2295]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("length", 0),
        ("length", True),
        ("length", _Length(1)),
        ("signal", 100001),
        ("signal", True),
        ("signal", _Length(2)),
        ("drift", 2**31),
        ("drift", False),
        ("drift", _Length(1)),
        ("mamode", "ema"),
        ("mamode", None),
        ("mamode", _Mode("midpoint")),
    ],
)
def test_declined_options_skip_operand_admission(monkeypatch: pytest.MonkeyPatch, name: str, value: object) -> None:
    """Complete the option checks before attempting passive operand admission."""
    module = import_module(ti.wb_tsv.__module__)
    sentinel = _CallerFailure("original diff before MA validation", 19)

    def forbidden(*args: object) -> bool:
        raise AssertionError("consulted operand admission for a declined option")

    def reject(period: int) -> pl.Expr:
        assert period == 1
        raise sentinel

    monkeypatch.setattr(module, "_eligible_operands", forbidden, raising=False)
    if hasattr(module, "eligible"):
        monkeypatch.setattr(module, "eligible", forbidden)
    price = pl.col("p")
    price.diff = reject
    options: dict[str, object] = {"length": 1, "signal": 2, "mamode": "midpoint", "drift": 1}
    options[name] = value
    with pytest.raises(_CallerFailure) as captured:
        ti.wb_tsv(price, "v", **options)
    assert captured.value is sentinel and captured.value.args == ("original diff before MA validation", 19)


def test_native_sma_receives_raw_and_prunes_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a genuine absent row, forward the exact raw array to the native kernel."""
    if Imports["talib"]:
        pytest.skip("requires a genuinely absent TA-Lib backend")
    sma = import_module("polars_ti.overlap.sma")
    kernel = sma.nb_sma
    calls: list[tuple[npt.NDArray[np.float64], int]] = []

    def forward(array: npt.NDArray[np.float64], period: int) -> npt.NDArray[np.float64]:
        calls.append((array.copy(), period))
        return kernel(array, period)

    monkeypatch.setattr(sma, "nb_sma", forward)
    raw, signal, _ = ti.wb_tsv("p", "v", 1, 2)
    frame = _rail_frame(126).lazy()
    frame.select(raw).collect()
    assert not calls
    assert frame.select(signal).collect().to_series().to_list() == [None, None, 123.0]
    assert len(calls) == 1 and calls[0][1] == 2
    np.testing.assert_array_equal(calls[0][0], [np.nan, -2040.0, 2286.0])


@pytest.mark.parametrize(
    ("price_type", "length", "signal", "mode", "admitted"),
    [
        (pl.UInt16, 256, 2, "sma", True),
        (pl.UInt16, 257, 2, "sma", False),
        (pl.UInt32, 8192, 1, "sma", True),
        (pl.UInt32, 8193, 1, "sma", False),
        (pl.UInt32, 256, 63, "sma", True),
        (pl.UInt32, 256, 64, "sma", False),
        (pl.UInt32, 8192, 2, "midpoint", True),
        (pl.UInt32, 8193, 2, "midpoint", False),
    ],
)
def test_active_declared_window_boundaries(
    price_type: type[pl.DataType], length: int, signal: int, mode: str, admitted: bool
) -> None:
    """Check every public row on both sides of each active declared boundary."""
    maximum = 2**16 - 1 if price_type == pl.UInt16 else 2**32 - 1
    size = length + signal + 4
    prices = [maximum if row % 2 else 0 for row in range(size)]
    amounts = [-128 if row % 2 else 127 for row in range(size)]
    prices[-1] += 1 if prices[-1] == 0 else -1
    frame = pl.DataFrame({"p": prices, "v": amounts}, schema={"p": price_type, "v": pl.Int8})
    source = pl.concat([frame.head(3), frame.slice(3)], rechunk=False).lazy()
    query = source.select(ti.wb_tsv("p", "v", length, signal, mode))
    raw_type = pl.Int32 if price_type == pl.UInt16 else pl.Int64
    expected_types = [raw_type, pl.Float64, pl.Float64]
    assert query.collect_schema().dtypes() == expected_types
    actual = query.collect()
    assert actual.dtypes == expected_types and actual.height == size
    assert all(isinstance(value, (int, float)) and not isnan(value) for value in actual.row(-1))
    if admitted:
        terms = [amounts[row] * (prices[row] - prices[row - 1]) for row in range(1, size)]
        prefixes = list(accumulate(terms, initial=0))
        exact_raw = [None if row < length else prefixes[row] - prefixes[row - length] for row in range(size)]
        _verify_columns(actual, _expected_fields(exact_raw, signal, mode))
    else:
        from polars_ti.ma import ma

        delta = pl.col("p").diff()
        sign = pl.when(delta > 0).then(1).when(delta < 0).then(-1).otherwise(0)
        historical = (pl.col("v") * sign.abs() * delta).rolling_sum(length, min_samples=length)
        old_signal = ma(mode, historical, signal)
        expected = source.select(
            historical.alias("raw"), old_signal.alias("signal"), (historical / old_signal).alias("ratio")
        ).collect()
        _verify_columns(actual, tuple(column.to_list() for column in expected))


def test_int16_uint16_stays_on_historical_int32_carrier() -> None:
    """Keep the historical arithmetic when the full declared product cannot fit."""
    source = pl.LazyFrame({"p": [-32768, 32767], "v": [0, 65535]}, schema={"p": pl.Int16, "v": pl.UInt16})
    query = source.select(ti.wb_tsv("p", "v", 1, 1)[0])
    assert query.collect_schema().dtypes() == [pl.Int32]
    assert query.collect().to_series().to_list() == [None, -65535]


@pytest.mark.parametrize("mode", ["sma", "midpoint"])
@pytest.mark.parametrize("inherited", [False, True])
def test_class_diff_private_marker_preserves_first_failure(mode: str, inherited: bool) -> None:
    """Retain an effective non-callable class binding and stop before offset comparison."""
    module = import_module(ti.wb_tsv.__module__)

    class Shadow(pl.Expr):
        diff = getattr(module, "_MISSING", object())

    class InheritedShadow(Shadow):
        pass

    compared: list[object] = []

    class OffsetSpy(int):
        def __ne__(self, other: object) -> bool:
            compared.append(other)
            return False

    cls = InheritedShadow if inherited else Shadow
    price = cls._from_pyexpr(pl.col("p")._pyexpr)
    with pytest.raises(TypeError) as historical:
        price.diff(1)
    assert historical.value.args == ("'object' object is not callable",)
    error_type: type[TypeError] | None = None
    error_args: tuple[object, ...] = ()
    returned_count = None
    try:
        fields = ti.wb_tsv(price, "v", 1, 2, mode, offset=OffsetSpy(0))
        returned_count = None if fields is None else len(fields)
    except TypeError as error:
        error_type, error_args = type(error), error.args
    assert (error_type, error_args, compared, returned_count) == (
        type(historical.value),
        historical.value.args,
        [],
        None,
    )


@pytest.mark.parametrize("slot", ["__mul__", "__getattribute__"])
def test_other_class_private_marker_is_passively_declined(slot: str) -> None:
    """Distinguish an effective special-method marker from an absent class key."""
    module = import_module(ti.wb_tsv.__module__)
    cls = type("SpecialMethodShadow", (pl.Expr,), {slot: module._MISSING})
    shadow = cls._from_pyexpr(pl.col("v")._pyexpr)
    assert not module._eligible_operands(pl.col("p"), shadow)


@pytest.mark.parametrize("operand", [0, 1])
@pytest.mark.parametrize("storage", ["property", "missing", "foreign", "custom-access"])
def test_passive_handle_admission_does_not_read_caller_hooks(storage: str, operand: int) -> None:
    """Decline unsafe or missing native storage using raw instance and class lookup."""
    module = import_module(ti.wb_tsv.__module__)
    reads: list[str] = []

    class HandleProperty(pl.Expr):
        @property
        def _pyexpr(self) -> object:
            reads.append("_pyexpr")
            raise AssertionError("admission read the caller property")

    class CustomAccess(pl.Expr):
        def __getattribute__(self, name: str) -> object:
            reads.append(name)
            raise AssertionError("admission executed custom attribute access")

    operands = [pl.col("p"), pl.col("v")]
    if storage == "property":
        operands[operand] = HandleProperty.__new__(HandleProperty)
    elif storage == "custom-access":
        operands[operand] = CustomAccess._from_pyexpr(operands[operand]._pyexpr)
    else:
        namespace = vars(operands[operand])
        if storage == "missing":
            del namespace["_pyexpr"]
        else:
            namespace["_pyexpr"] = object()
    assert not module._eligible_operands(*operands)
    assert reads == []


@pytest.mark.parametrize(("price", "volume"), [(None, "v"), ("p", 0), (None, 0)])
def test_invalid_review_operands_return_before_formatting(price: str | None, volume: str | int) -> None:
    """Reject either invalid operand before formatting the shared column suffix."""

    class UnformattableLength(int):
        def __format__(self, spec: str) -> str:
            raise AssertionError("an invalid operand reached suffix formatting")

    assert ti.wb_tsv(price, volume, UnformattableLength(1), 2) is None


def _historical_review_fields(price: pl.Expr, amount: pl.Expr, mode: str, period: int) -> list[pl.Expr]:
    """Build the published expression independently for requests ineligible for widening."""
    daily = price.diff(1)
    sign = pl.when(daily > 0).then(1).when(daily < 0).then(-1).otherwise(0)
    raw = ((amount * sign.abs()) * price.diff(1)).rolling_sum(window_size=1, min_samples=1)
    signal = ti.ma(name=mode, source=raw, length=period)
    return [
        expr.alias(f"{name}_1_{period}")
        for name, expr in zip(("TSV", "TSVs", "TSVr"), (raw, signal, raw / signal), strict=True)
    ]


@pytest.mark.parametrize("mode", ["sma", "midpoint"])
@pytest.mark.parametrize("period", [0, 2.5, True, -(2**31), 100001, 2**31])
@pytest.mark.parametrize("size", [0, 3])
def test_review_real_ma_periods_retain_historical_contract(mode: str, period: int | float, size: int) -> None:
    """Exercise the actual dispatcher and its installed TA-Lib boundary on declined requests."""
    if not Imports["talib"]:
        pytest.skip("requires genuine TA-Lib")
    source = _rail_frame(126).head(size).lazy()

    def outcome(historical: bool) -> tuple[object, ...]:
        planned = None
        stage = "construction"
        try:
            fields = (
                _historical_review_fields(pl.col("p"), pl.col("v"), mode, cast(int, period))
                if historical
                else ti.wb_tsv("p", "v", 1, cast(int, period), mode)
            )
            query = source.select(fields)
            stage = "schema"
            planned = query.collect_schema()
            stage = "collection"
            frame = query.collect()
        except (TypeError, ValueError, OverflowError, RuntimeError, pl.exceptions.PolarsError) as error:
            return stage, planned, type(error), error.args
        except Exception as error:
            # The genuine TA-Lib binding also raises the built-in Exception for TA_BAD_PARAM.
            assert type(error) is Exception and "TA_BAD_PARAM" in str(error)
            return stage, planned, type(error), error.args
        return "result", planned, frame

    expected, actual = outcome(True), outcome(False)
    assert actual[:2] == expected[:2]
    if expected[0] == "result":
        assert_frame_equal(cast(pl.DataFrame, actual[2]), cast(pl.DataFrame, expected[2]), check_exact=True)
    else:
        assert actual == expected


def test_review_declined_ema_uses_historical_raw() -> None:
    """Keep historical signed-rail arithmetic when selecting a different moving average."""
    source = _rail_frame(126)
    expected = source.select(_historical_review_fields(pl.col("p"), pl.col("v"), "ema", 2))
    actual = source.select(ti.wb_tsv("p", "v", 1, 2, "ema"))
    assert actual["TSV_1_2"].to_list() == [None, 8, -18]
    assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mode", ["sma", "midpoint"])
def test_review_signal_recovers_or_poisoned_after_interior_gap(
    engine: Literal["in-memory", "streaming"], grouped: bool, mode: str
) -> None:
    """Check finite pre-gap output and the actual backend's behavior on later exact terms."""
    prices = [127, -128, -127, None, 16, 23, 25, 28, 30]
    terms = [None, -2040, 8, None, None, 56, 16, 24, 16]
    source = pl.LazyFrame({"p": prices, "v": [8] * len(prices)}, schema={"p": pl.Int8, "v": pl.Int8})
    fields = ti.wb_tsv("p", "v", 1, 2, mode)
    types = dict(zip(_NAMES, (pl.Int64, pl.Float64, pl.Float64), strict=True))
    if grouped:
        query = source.with_columns(g=pl.lit(0)).group_by("g").agg(fields)
        expected_schema = pl.Schema({"g": pl.Int32, **{name: pl.List(kind) for name, kind in types.items()}})
    else:
        query = source.select(fields)
        expected_schema = pl.Schema(types)
    assert query.collect_schema() == expected_schema
    result = query.collect(engine=engine)
    assert result.schema == expected_schema
    if grouped:
        result = result.explode(_NAMES)
    assert result[_NAMES[0]].to_list() == terms
    if Imports["talib"]:
        values = np.array(terms, dtype=np.float64)
        binding = getattr(import_module("talib"), mode.upper())
        averages = binding(values, timeperiod=2).tolist()
        if mode == "sma":
            assert all(isnan(value) for value in averages[3:])
        else:
            assert averages[6:] == [36.0, 20.0, 20.0]
    else:
        averages = [None, None, -1016.0, None, None, None, 36.0, 20.0, 20.0]
    assert averages[2] == -1016.0
    ratios = [None if a is None or b is None else a / b for a, b in zip(terms, averages, strict=True)]
    expected = pl.DataFrame(dict(zip(_NAMES, (terms, averages, ratios), strict=True)), schema=types)
    assert_frame_equal(result.select(_NAMES), expected, check_exact=True)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mode", ["sma", "midpoint"])
def test_review_scalar_inline_retains_historical_broadcast(grouped: bool, mode: str) -> None:
    """Keep the declined inline scalar's broadcast and raw arithmetic."""
    source = _rail_frame(-127).lazy().with_columns(g=pl.lit(0))
    amount = pl.lit(8, dtype=pl.Int8)
    fields = ti.wb_tsv("p", amount, 1, 2, mode)
    legacy = _historical_review_fields(pl.col("p"), amount, mode, 2)
    if grouped:
        actual, expected = (source.group_by("g").agg(expressions).collect() for expressions in (fields, legacy))
    else:
        actual, expected = (source.select(expressions).collect() for expressions in (fields, legacy))
    assert actual[_NAMES[0]].to_list() == ([[None, 8, 8]] if grouped else [None, 8, 8])
    assert_frame_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mode", ["sma", "midpoint"])
def test_review_staged_scalar_broadcast_is_widened(grouped: bool, mode: str) -> None:
    """Widen a named integer volume staged by an upstream scalar aggregation."""
    source = pl.LazyFrame({"p": [127, -128, -127], "v": [8, 3, 5]}, schema={"p": pl.Int8, "v": pl.Int8})
    source = source.with_columns(pl.col("v").first().alias("amount"), g=pl.lit(0))
    fields = ti.wb_tsv("p", "amount", 1, 2, mode)
    query = source.group_by("g").agg(fields) if grouped else source.select(fields)
    schema = pl.Schema(dict(zip(_NAMES, (pl.Int64, pl.Float64, pl.Float64), strict=True)))
    if grouped:
        schema = pl.Schema({"g": pl.Int32, **{name: pl.List(kind) for name, kind in schema.items()}})
    assert query.collect_schema() == schema
    result = query.collect()
    assert result.schema == schema
    if grouped:
        result = result.explode(_NAMES)
    assert result[_NAMES[0]].to_list() == [None, -2040, 8]
    assert result.row(-1)[-2:] == (-1016.0, -1 / 127)


def test_review_int8_uint64_retains_historical_raw_dtype() -> None:
    """Keep the floor's Int128 raw result and the ceiling's Int64 result."""
    source = pl.LazyFrame({"p": [127, -128, -127], "v": [8, 8, 8]}, schema={"p": pl.Int8, "v": pl.UInt64})
    query = source.select(ti.wb_tsv("p", "v", 1, 2)[0])
    dtype = pl.Int128 if pl.__version__ == "2.1.0" else pl.Int64
    assert query.collect_schema() == pl.Schema({_NAMES[0]: dtype})
    raw = query.collect().to_series()
    assert raw.dtype == dtype and raw.to_list() == [None, 8, 8]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("mode", ["sma", "midpoint"])
@pytest.mark.parametrize("operand", ["p", "v"])
def test_review_nonempty_staged_unknown_retains_historical_stages(
    engine: Literal["in-memory", "streaming"], grouped: bool, mode: str, operand: str
) -> None:
    """Preserve a staged Unknown declaration and its eventual physical behavior."""
    source = pl.LazyFrame(
        {"p": [127, -128, 127, 0], "v": [10, 8, 9, 0], "g": [0, 0, 1, 1]},
        schema={"p": pl.Int8, "v": pl.Int8, "g": pl.Int32},
    ).with_columns(binary=pl.lit(b"x"))
    source = source.with_columns(
        pl.when(pl.lit(False)).then(pl.col("binary") * 1).otherwise(pl.col("p")).alias(operand)
    )
    assert source.collect_schema()[operand] == pl.Unknown
    materialized = source.collect(engine=engine)
    assert materialized.height == 4 and materialized.schema[operand] != pl.Unknown

    def query(historical: bool) -> pl.LazyFrame:
        fields = (
            _historical_review_fields(pl.col("p"), pl.col("v"), mode, 2)
            if historical
            else ti.wb_tsv("p", "v", 1, 2, mode)
        )
        return source.group_by("g", maintain_order=True).agg(fields) if grouped else source.select(fields)

    legacy, public = query(True), query(False)
    unknown_dtype = "DataType expression is not allowed to instantiate to `unknown`"
    flat_streaming = engine == "streaming" and not grouped

    def schema_outcome(plan: pl.LazyFrame) -> pl.Schema | tuple[type[Exception], str]:
        try:
            return plan.collect_schema()
        except pl.exceptions.InvalidOperationError as error:
            assert mode == "midpoint" and not Imports["talib"] and str(error).startswith(unknown_dtype)
            return type(error), unknown_dtype

    def collection_outcome(plan: pl.LazyFrame) -> pl.DataFrame | tuple[type[BaseException], str]:
        try:
            return plan.collect(engine=engine)
        except pl.exceptions.InvalidOperationError as error:
            assert mode == "midpoint" and not Imports["talib"] and str(error).startswith(unknown_dtype)
            return type(error), unknown_dtype
        except pl.exceptions.SchemaError as error:
            assert flat_streaming
            assert (operand == "p" and pl.__version__ == "2.1.0") or (
                operand == "v" and pl.__version__ in ("2.1.0", "2.2.0")
            )
            physical_dtype = "Int8" if operand == "p" else "Int32"
            cause = f"type {physical_dtype} is incompatible with expected type Null"
            assert fullmatch(
                cause + r"\n\nThis error occurred with the following context stack:\n"
                r"\t\[1\] failed to vstack column '_POLARS_TMP_PHYS_\d+'\n",
                str(error),
            ), error
            return type(error), f"vstack: {cause}"
        except pl.exceptions.PanicException as error:
            assert flat_streaming and operand == "p" and pl.__version__ == "2.2.0"
            cause = "constructing a Series with data type Unknown(Any) from AnyValues is not supported"
            assert fullmatch(
                r'called `Result::unwrap\(\)` on an `Err` value: Context \{ error: InvalidOperation\(ErrString\("'
                r'constructing a Series with data type Unknown\(Any\) from AnyValues is not supported"\)\), '
                r'msg: ErrString\("while constructing Series \'_POLARS_TMP_PHYS_\d+\'"\) \}',
                str(error),
            ), error
            return type(error), cause

    assert schema_outcome(public) == schema_outcome(legacy)
    for historical, observed in ((legacy, public), (query(True), query(False))):
        expected_result = collection_outcome(historical)
        actual_result = collection_outcome(observed)
        if isinstance(expected_result, pl.DataFrame):
            assert isinstance(actual_result, pl.DataFrame)
            assert_frame_equal(actual_result, expected_result, check_exact=True)
        else:
            assert isinstance(actual_result, tuple)
            assert actual_result == expected_result
