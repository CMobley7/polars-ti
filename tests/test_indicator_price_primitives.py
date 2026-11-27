"""Independent arithmetic and backend contracts for widened price expressions."""

import math
import os
import subprocess
import sys
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from struct import pack

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils._polars import POLARS_21

PRICE_TYPES = (
    (pl.Int8, -(2**7), 2**7 - 1),
    (pl.UInt8, 0, 2**8 - 1),
    (pl.Int16, -(2**15), 2**15 - 1),
    (pl.UInt16, 0, 2**16 - 1),
    (pl.Int32, -(2**31), 2**31 - 1),
    (pl.UInt32, 0, 2**32 - 1),
    (pl.Int64, -(2**63), 2**63 - 1),
    (pl.UInt64, 0, 2**64 - 1),
)

OVERLAPS = (
    (ti.hl2, ("high", "low"), (1, 1), "HL2"),
    (ti.medprice, ("high", "low"), (1, 1), "MEDPRICE"),
    (ti.hlc3, ("high", "low", "close"), (1, 1, 1), "HLC3"),
    (ti.typprice, ("high", "low", "close"), (1, 1, 1), "TYPPRICE"),
    (ti.ohlc4, ("open", "high", "low", "close"), (1, 1, 1, 1), "OHLC4"),
    (ti.avgprice, ("open", "high", "low", "close"), (1, 1, 1, 1), "AVGPRICE"),
    (ti.wcp, ("high", "low", "close"), (1, 1, 2), "WCP"),
)
ACCELERATED = pytest.mark.skipif(not Imports["talib"], reason="requires a real TA-Lib installation")


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(("dtype", "lower", "upper"), PRICE_TYPES)
def test_typed_unsigned_and_signed_extrema(dtype: pl.DataType, lower: int, upper: int, requested: bool) -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([upper, upper, lower, upper], dtype=dtype),
            "high": pl.Series([upper, upper, upper - 1, upper - 1], dtype=dtype),
            "low": pl.Series([upper, lower, lower, lower], dtype=dtype),
            "close": pl.Series([upper, lower, upper - 1, lower], dtype=dtype),
            "volume": [1.0] * 4,
        }
    )
    for indicator, columns, weights, name in OVERLAPS:
        expression = indicator(*columns, talib=requested)
        query = frame.lazy().select(expression)
        expected = [
            float(Fraction(sum(value * weight for value, weight in zip(row, weights)), sum(weights)))
            for row in frame.select(*columns).iter_rows()
        ]
        assert query.collect_schema() == pl.Schema({name: pl.Float64})
        assert query.collect()[name].to_list() == pytest.approx(expected)
    for indicator, columns, name in (
        (ti.midpoint, ("high",), "MIDPOINT_2"),
        (ti.midprice, ("high", "low"), "MIDPRICE_2"),
    ):
        result = frame.select(indicator(*columns, length=2, talib=requested))[name]
        lows = frame[columns[-1]].to_list()
        highs = frame["high"].to_list()
        expected = [
            float(Fraction(min(lows[row - 1 : row + 1]) + max(highs[row - 1 : row + 1]), 2)) for row in range(1, 4)
        ]
        assert result.dtype == pl.Float64
        assert result[1:].to_list() == pytest.approx(expected)
        assert math.isnan(result[0]) if requested and Imports["talib"] else result[0] is None


@pytest.mark.parametrize("dtype,lower,upper", PRICE_TYPES)
def test_price_difference_before_real_conversion(dtype: pl.DataType, lower: int, upper: int) -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([upper, upper, lower], dtype=dtype),
            "high": pl.Series([upper, upper, upper - 1], dtype=dtype),
            "low": pl.Series([upper, lower, lower], dtype=dtype),
            "close": pl.Series([upper, lower, upper - 1], dtype=dtype),
            "volume": [1.0] * 3,
        }
    )
    result = frame.select(
        ti.mom("close", length=1, talib=False),
        ti.slope("close"),
        ti.true_range("high", "low", "close", talib=False),
        ti.bop("open", "high", "low", "close", talib=False),
        ti.marketfi("high", "low", "volume"),
    )
    moves = [None, float(lower - upper), float(upper - 1 - lower)]
    assert result["MOM_1"].to_list() == moves
    assert result["MOM_1"].dtype == pl.Float64
    assert result["SLOPE_1"].to_list() == moves
    assert math.isnan(result["TRUERANGE_1"][0])
    assert result["TRUERANGE_1"][1:].to_list() == [float(upper - lower), float(upper - 1 - lower)]
    assert result["BOP"].to_list() == [0.0, -1.0, 1.0]
    assert result["MARKETFI"].to_list() == [0.0, float(upper - lower), float(upper - 1 - lower)]


@pytest.mark.parametrize("floating", ["high", "low", "close"])
def test_mixed_prefix_and_computed_input(floating: str) -> None:
    frame = pl.DataFrame(
        {
            name: pl.Series(
                [1.25, None] if name == floating else [127, 127], dtype=pl.Float32 if name == floating else pl.Int8
            )
            for name in ("high", "low", "close")
        }
    )
    high = pl.col("high").shift(0)
    query = frame.lazy().select(ti.hlc3(high, "low", "close", talib=False), ti.wcp(high, "low", "close", talib=False))
    assert query.collect_schema() == pl.Schema({"HLC3": pl.Float32, "WCP": pl.Float32})
    result = query.collect()
    assert result["HLC3"].to_list() == [pytest.approx(255.25 / 3), None]
    expected_wcp = sum(frame[name][0] * weight for name, weight in zip(("high", "low", "close"), (1, 1, 2))) / 4
    assert result["WCP"].to_list() == [pytest.approx(expected_wcp), None]


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_float_arithmetic_and_typed_nulls(dtype: pl.DataType) -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([0.125, None, 1e20], dtype=dtype),
            "low": pl.Series([0.5, 1.25, -1e20], dtype=dtype),
            "close": pl.Series([1.25, float("nan"), 0.125], dtype=dtype),
            "missing": [None] * 3,
        }
    )
    high, low, close = (pl.col(column) for column in ("high", "low", "close"))
    query = frame.lazy().select(
        ti.hlc3(high, low, close, talib=False),
        ti.wcp(high, low, close, talib=False),
        ti.hlc3("missing", "missing", "missing", talib=False).alias("missing"),
    )
    result = query.collect()
    assert result.schema["HLC3"] == query.collect_schema()["HLC3"] == dtype
    assert result.schema["WCP"] == query.collect_schema()["WCP"] == dtype
    missing = pl.col("missing")
    control = frame.lazy().select(((missing + missing + missing) / 3).alias("missing"))
    assert query.collect_schema()["missing"] == control.collect_schema()["missing"]
    assert result.schema["missing"] == control.collect().schema["missing"]
    assert result["HLC3"].equals(frame.select(((high + low + close) / 3).alias("HLC3"))["HLC3"])
    assert result["WCP"].equals(frame.select(((high + low + 2 * close) / 4).alias("WCP"))["WCP"])
    assert result["missing"].to_list() == [None] * 3


@pytest.mark.parametrize("requested", [False, True])
def test_cross_signed_narrow_cancellation(requested: bool) -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([-(2**63), -(2**63)], dtype=pl.Int64),
            "low": pl.Series([2**63 + 1, 2**63 + 1], dtype=pl.UInt64),
            "close": pl.Series([-1, -2], dtype=pl.Int64),
        }
    )
    assert frame.select(ti.hl2("high", "low", talib=requested))["HL2"].to_list() == [0.5, 0.5]
    assert frame.select(ti.hlc3("high", "low", "close", talib=requested))["HLC3"].to_list() == [0, -1 / 3]


@pytest.mark.parametrize("dtype,base", [(pl.Int128, 2**120), (pl.UInt128, 2**127 + 5)])
def test_widest_arithmetic_keeps_legacy_values(dtype: pl.DataType, base: int) -> None:
    frame = pl.DataFrame({"close": pl.Series([base, base + 1], dtype=dtype)})
    close = pl.col("close")
    result = frame.select(ti.hl2(close, pl.lit(3, dtype=dtype), talib=False), ti.mom(close, length=1, talib=False))
    assert result["HL2"].equals(frame.select(((close + pl.lit(3, dtype=dtype)) / 2).alias("HL2"))["HL2"])
    assert result["MOM_1"].dtype == pl.Float64
    assert result["MOM_1"].to_list() == [None, 1.0]


@pytest.mark.parametrize("requested", [False, True])
def test_true_range_previous_close_and_missing_rules(requested: bool) -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([None, 126, -120, -120, -120, None, -120], dtype=pl.Int8),
            "low": pl.Series([-128, 124, -125, -125, -125, -125, -125], dtype=pl.Int8),
            "close": pl.Series([127, 127, None, -125, -120, -120, -120], dtype=pl.Int8),
        }
    )
    result = frame.select(ti.true_range("high", "low", "close", talib=requested)).to_series()
    assert result.is_nan().to_list() == (
        [True, True, False, False, False, True, False]
        if requested and Imports["talib"]
        else [True, False, False, True, False, True, False]
    )
    assert result[2] == 252
    assert result[4] == 5


@ACCELERATED
@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64])
def test_eligible_wide_prices_bypass_c(monkeypatch: pytest.MonkeyPatch, dtype: pl.DataType) -> None:
    import talib

    def fail(*args: object, **kwargs: object) -> None:
        pytest.fail("TA-Lib consumed prices that require exact integer arithmetic")

    for backend in ("MEDPRICE", "TYPPRICE", "AVGPRICE", "WCLPRICE", "MIDPOINT", "MIDPRICE", "MOM", "TRANGE", "BOP"):
        monkeypatch.setattr(talib, backend, fail)
    base = 2**62 if dtype == pl.Int64 else 2**63 + 8
    frame = pl.DataFrame(
        {
            name: pl.Series([base + delta, base + delta, base + delta + 1], dtype=dtype)
            for name, delta in (("open", 0), ("high", 3), ("low", 0), ("close", 1))
        }
    )
    for indicator, columns, _, name in OVERLAPS:
        assert frame.select(indicator(*columns))[name].dtype == pl.Float64
    result = frame.select(
        ti.midpoint("close"),
        ti.midprice("high", "low"),
        ti.mom("close", length=2),
        ti.bop("open", "high", "low", "close"),
        ti.true_range("high", "low", "close"),
    )
    assert result["MOM_2"].is_nan().to_list() == [True, True, False]
    assert result["MOM_2"][2] == 1
    assert result["TRUERANGE_1"][1:].to_list() == [3.0, 3.0]
    assert result["BOP"].to_list() == pytest.approx([1 / 3] * 3)


@ACCELERATED
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int32, pl.Float32, pl.Float64])
def test_c_price_routes_and_shift_padding(monkeypatch: pytest.MonkeyPatch, dtype: pl.DataType) -> None:
    import talib

    calls: list[str] = []

    def spy(name: str, function: Callable[..., object]) -> Callable[..., object]:
        def call(*args: object, **kwargs: object) -> object:
            calls.append(name)
            return function(*args, **kwargs)

        return call

    for backend in ("MEDPRICE", "TYPPRICE", "AVGPRICE", "WCLPRICE", "MIDPOINT", "MIDPRICE", "MOM", "TRANGE", "BOP"):
        monkeypatch.setattr(talib, backend, spy(backend, getattr(talib, backend)))
    frame = pl.DataFrame({name: pl.Series([6, 7, 8, 9], dtype=dtype) for name in ("open", "high", "low", "close")})
    for indicator, columns, weights, name in OVERLAPS:
        output = frame.lazy().select(indicator(*columns, offset=1)).collect()[name]
        assert output.dtype == pl.Float64
        assert output[1:].to_list() == [6, 7, 8]
        assert math.isnan(output[0]) if name == "WCP" else output[0] is None
    for offset in (-5, -1, 1, 5):
        for indicator, cols in ((ti.midprice, ("high", "low")), (ti.wcp, ("high", "low", "close"))):
            output = frame.select(indicator(*cols, offset=offset)).to_series()
            assert output.null_count() == 0
            assert sum(output.is_nan()) >= min(abs(offset), len(frame))
            native = frame.select(indicator(*cols, offset=offset, talib=False)).to_series()
            assert native.null_count() >= min(abs(offset), len(frame))
    frame.select(
        ti.midpoint("close"),
        ti.mom("close", length=2),
        ti.true_range("high", "low", "close"),
        ti.bop("open", "high", "low", "close"),
    )
    assert set(calls) == {
        "MEDPRICE",
        "TYPPRICE",
        "AVGPRICE",
        "WCLPRICE",
        "MIDPOINT",
        "MIDPRICE",
        "MOM",
        "TRANGE",
        "BOP",
    }


@ACCELERATED
def test_empty_zero_lookback_stays_out_of_c(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    def fail(*args: object, **kwargs: object) -> None:
        pytest.fail("TA-Lib entered on an empty zero-lookback batch")

    for backend in ("MEDPRICE", "TYPPRICE", "AVGPRICE", "WCLPRICE", "BOP"):
        monkeypatch.setattr(talib, backend, fail)
    frame = pl.DataFrame(schema=dict.fromkeys(("open", "high", "low", "close"), pl.Float32))
    expressions = [indicator(*columns) for indicator, columns, _, _ in OVERLAPS]
    expressions.append(ti.bop("open", "high", "low", "close"))
    query = frame.lazy().select(*expressions)
    assert query.collect().schema == query.collect_schema()
    assert query.collect().shape == (0, 8)


@ACCELERATED
@pytest.mark.parametrize("length", [2, 3, 6, 22])
def test_wide_c_rolling_moves_preserve_available_rows(length: int) -> None:
    sequence = [None, 7, 4, None, 8, None, 9, 5, 3, None, 2, 1, 0, 9, None, 4, 5]
    frame = pl.DataFrame(
        {
            "high": pl.Series(sequence * 3, dtype=pl.Int64),
            "low": pl.Series(sequence[4:] * 3 + sequence[:4] * 3, dtype=pl.Int64),
            "close": pl.Series(sequence * 3, dtype=pl.Int64),
        }
    )
    expressions = (
        ti.midpoint("high", length=length),
        ti.midprice("high", "low", length=length, offset=-1),
        ti.mom("close", length=length, offset=1),
        ti.true_range("high", "low", "close"),
        ti.wcp("high", "low", "close"),
    )
    narrow = frame.select(*expressions)
    promoted = frame.cast(pl.Float64).select(*expressions)
    for column in narrow.columns:
        assert narrow[column].equals(promoted[column]), column


@ACCELERATED
def test_wide_prefix_with_uint128_preserves_c_conversion() -> None:
    upper = 2**63 - 1
    close = 2**127 + 5
    frame = pl.DataFrame(
        {
            "high": pl.Series([upper], dtype=pl.Int64),
            "low": pl.Series([upper], dtype=pl.Int64),
            "close": pl.Series([close], dtype=pl.UInt128),
        }
    )
    result = frame.select(ti.hlc3("high", "low", "close")).to_series()
    expected = (float(2 * upper) + float(close)) / 3
    assert result.to_list() == [expected]


@ACCELERATED
def test_wide_price_sum_prefixes_select_exact_route_inside_c_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    def fail(*args: object, **kwargs: object) -> None:
        pytest.fail("TA-Lib consumed wide prices in an eligible integral subexpression")

    monkeypatch.setattr(talib, "TYPPRICE", fail)
    monkeypatch.setattr(talib, "WCLPRICE", fail)
    frame = pl.DataFrame(
        {
            "high": pl.Series([-(2**63), -(2**63)], dtype=pl.Int64),
            "low": pl.Series([2**63 + 1, 2**63 + 1], dtype=pl.UInt64),
            "close": pl.Series([0.5, None], dtype=pl.Float32),
        }
    )
    query = frame.lazy().select(ti.hlc3("high", "low", "close"), ti.wcp("high", "low", "close"))
    assert query.collect_schema() == pl.Schema({"HLC3": pl.Float64, "WCP": pl.Float64})
    assert query.collect().row(0) == (0.5, 0.5)
    assert query.collect().select(pl.all().is_nan()).row(1) == (True, True)


@pytest.mark.parametrize("requested", [False, True])
def test_rolling_midprice_cancels_after_exact_extrema(requested: bool) -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([-(2**63)] * 3, dtype=pl.Int64),
            "low": pl.Series([2**63 + 2, 2**63 + 1, 2**63 + 3], dtype=pl.UInt64),
        }
    )
    result = frame.select(ti.midprice("high", "low", talib=requested)).to_series()
    assert result[1:].to_list() == [0.5, 0.5]
    assert math.isnan(result[0]) if requested and Imports["talib"] else result[0] is None


def test_mixed_bop_keeps_body_scaling_at_native_precision() -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([0.25, 0.5], dtype=pl.Float32),
            "close": pl.Series([0.6, 0.7], dtype=pl.Float32),
            "high": pl.Series([2.0, 3.0], dtype=pl.Float64),
            "low": pl.Series([0.0, -1.0], dtype=pl.Float64),
        }
    )
    legacy = 0.1 * (pl.col("close") - pl.col("open")) / (pl.col("high") - pl.col("low"))
    actual = frame.select(ti.bop("open", "high", "low", "close", scalar=0.1, talib=False)).to_series()
    expected = frame.select(legacy.alias("BOP")).to_series()
    assert actual.equals(expected)


@pytest.mark.parametrize("scalar", [1, 2])
def test_review_bop_integer_scalar_widens_body_and_scale(scalar: int) -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([127, 0, 0, None], dtype=pl.Int8),
            "high": pl.Series([127, 100, 0, 100], dtype=pl.Int8),
            "low": pl.Series([-128, 0, 0, 0], dtype=pl.Int8),
            "close": pl.Series([-128, 100, 0, 100], dtype=pl.Int8),
        }
    )
    for offset, expected in (
        (0, [-float(scalar), float(scalar), 0.0, None]),
        (1, [None, -float(scalar), float(scalar), 0.0]),
    ):
        indicator = ti.bop("open", "high", "low", "close", scalar=scalar, talib=False, offset=offset)
        expected_schema = pl.Schema({"BOP": pl.Float64})
        assert frame.lazy().select(indicator).collect_schema() == expected_schema
        for result in (frame.select(indicator), frame.lazy().select(indicator).collect()):
            assert result.schema == expected_schema
            assert result["BOP"].to_list() == expected


@pytest.mark.parametrize("excluded_type", [pl.Int128, pl.UInt128])
def test_review_native_exact_prefix_before_excluded_integer(excluded_type: pl.DataType) -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([127, 126], dtype=pl.Int8),
            "low": pl.Series([127, 126], dtype=pl.Int8),
            "close": pl.Series([0, 1], dtype=excluded_type),
        }
    )
    expressions = (
        ti.hlc3("high", "low", "close", talib=False),
        ti.wcp("high", "low", "close", talib=False),
    )
    query = frame.lazy().select(*expressions)
    assert query.collect_schema() == pl.Schema({"HLC3": pl.Float64, "WCP": pl.Float64})
    for result in (frame.select(*expressions), query.collect()):
        assert result["HLC3"].to_list() == pytest.approx([254 / 3, 253 / 3], rel=1e-15)
        assert result["WCP"].to_list() == [63.5, 63.5]


def test_review_decimal_native_prices_keep_historical_operations() -> None:
    frame = pl.DataFrame(
        {
            name: pl.Series([Decimal(value) for value in values], dtype=pl.Decimal(20, 2))
            for name, values in {
                "open": ("1.01", "1.03"),
                "high": ("1.01", "1.02"),
                "low": ("0", "0"),
                "close": ("1.01", "1.01"),
            }.items()
        }
    )
    opening, high, low, close = (pl.col(name) for name in ("open", "high", "low", "close"))
    all_prices = opening + high + low + close
    typical = high + low + close
    midpoint = high + low
    lag = high - high.shift(1)
    cases = (
        (ti.hl2(high, low, talib=False), midpoint / 2),
        (ti.medprice(high, low, talib=False), midpoint / pl.lit(2.0)),
        (ti.hlc3(high, low, close, talib=False), typical / pl.lit(3.0)),
        (ti.typprice(high, low, close, talib=False), typical / pl.lit(3.0)),
        (ti.avgprice(opening, high, low, close, talib=False), all_prices / pl.lit(4.0)),
        (ti.ohlc4(opening, high, low, close, talib=False), all_prices / 4),
        (ti.wcp(high, low, close, talib=False), (midpoint + 2 * close) / 4),
        (ti.mom(high, 1, talib=False), lag),
        (ti.slope(high, 1), lag / 1),
    )
    for actual, legacy in cases:
        alias = actual.meta.output_name()
        expected = frame.lazy().select(legacy.alias(alias))
        candidate = frame.lazy().select(actual)
        assert candidate.collect_schema() == expected.collect_schema(), alias
        assert candidate.collect().schema == expected.collect().schema, alias
        assert candidate.collect().equals(expected.collect()), alias
        assert frame.select(actual).equals(frame.select(legacy.alias(alias))), alias


@ACCELERATED
@pytest.mark.parametrize("shape", ["finite", "all_null", "empty"])
@pytest.mark.parametrize("length", [1, 2, 100_000, 100_001])
@pytest.mark.parametrize("indicator", ["mom", "accbands"])
def test_review_exact_c_period_constraints(shape: str, length: int, indicator: str) -> None:
    values = {"finite": [10, 11, 12, 13], "all_null": [None] * 4, "empty": []}[shape]
    frame = pl.DataFrame({name: pl.Series(values, dtype=pl.Int64) for name in ("high", "low", "close")})
    expression = (
        ti.mom("close", length=length) if indicator == "mom" else ti.accbands("high", "low", "close", length=length)
    )
    if indicator == "mom" and length == 1:
        expected = [None, 1.0, 1.0, 1.0] if shape == "finite" else [None] * len(frame)
        assert frame.select(expression).to_series().to_list() == expected
        return
    if length == 100_001 or length == 1:
        with pytest.raises(Exception, match="TA_BAD_PARAM") as direct:
            frame.cast(pl.Float64).select(expression)
        with pytest.raises(type(direct.value), match="TA_BAD_PARAM"):
            frame.select(expression)
        return
    assert frame.select(expression).equals(frame.cast(pl.Float64).select(expression))


@ACCELERATED
@pytest.mark.parametrize("indicator,default,period", [("midprice", 2, 14), ("accbands", 20, 20)])
@pytest.mark.parametrize("offset", [0, -1, 1, 40])
def test_review_exact_c_default_sentinel_and_pub_names(indicator: str, default: int, period: int, offset: int) -> None:
    sentinel = -(2**31)
    frame = pl.DataFrame(
        {
            name: pl.Series(range(base, base + 35), dtype=pl.Int64)
            for name, base in (("high", 30), ("low", 20), ("close", 25))
        }
    )
    function = ti.midprice if indicator == "midprice" else ti.accbands
    inputs = ("high", "low") if indicator == "midprice" else ("high", "low", "close")
    promoted = frame.cast(pl.Float64)
    expr = function(*inputs, length=sentinel, offset=offset)
    default_expr = function(*inputs, offset=offset)
    public = f"{indicator.upper()}_{sentinel}"
    assert frame.select(default_expr).equals(promoted.select(default_expr))
    assert frame.select(default_expr).columns == [f"{indicator.upper()}_{default}"]
    reference = promoted.select(expr)
    corrected = frame.lazy().select(expr)
    assert corrected.collect_schema() == reference.schema
    result = corrected.collect()
    assert result.columns == [public]
    assert result.equals(reference)
    if indicator == "accbands":
        assert result[public].struct.fields == [f"{field}_{sentinel}" for field in ("ACCBL", "ACCBM", "ACCBU")]
        value = result[public].struct[1]
    else:
        value = result[public]
    assert value.null_count() == 0
    if not offset:
        assert value.is_nan().to_list() == [True] * (period - 1) + [False] * (len(frame) - period + 1)


def test_review_excluded_wcp_weight_keeps_existing_uint128_arithmetic() -> None:
    high, low, close = (pl.col(name) for name in ("high", "low", "close"))
    frame = pl.DataFrame(
        {
            "high": pl.Series([10], dtype=pl.Int8),
            "low": pl.Series([9], dtype=pl.Int8),
            "close": pl.Series([2**127 + 5], dtype=pl.UInt128),
        }
    )
    actual = frame.select(ti.wcp(high, low, close, talib=False))
    legacy = frame.select(((high + low + 2 * close) / 4).alias("WCP"))
    assert actual.equals(legacy)
    assert actual["WCP"].null_count() == 0


@pytest.mark.parametrize(
    "scalar",
    [-(2**63), 2**63 - 1, (2**127 - 1) // (3 * 2**63 - 1), (2**127 - 1) // (3 * 2**63 - 1) + 1],
)
@pytest.mark.parametrize("reversed_body", [False, True])
def test_r3_bop_wide_mixed_scaling_bounds(scalar: int, reversed_body: bool) -> None:
    low, high = -(2**63), 2**64 - 1
    frame = pl.DataFrame({"low": pl.Series([low], dtype=pl.Int64), "high": pl.Series([high], dtype=pl.UInt64)})
    opening, closing = ("high", "low") if reversed_body else ("low", "high")
    body = low - high if reversed_body else high - low
    expected = float(Fraction(scalar * body, high - low))
    expr = ti.bop(opening, "high", "low", closing, scalar=scalar, talib=False)
    control = ti.bop(opening, "high", "low", closing, scalar=float(scalar), talib=False)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"BOP": pl.Float64})
    assert query.collect()["BOP"].to_list() == [expected]
    assert frame.select(expr).equals(query.collect())
    assert frame.select(control).equals(query.collect())
    if Imports["talib"]:
        assert frame.select(ti.bop(opening, "high", "low", closing, scalar=scalar)).equals(query.collect())


def test_r3_bop_integer_scalar_keeps_float32_body_precision() -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([0.25, 0.5], dtype=pl.Float32),
            "close": pl.Series([0.6, 0.7], dtype=pl.Float32),
            "high": pl.Series([2.0, 3.0], dtype=pl.Float64),
            "low": pl.Series([0.0, -1.0], dtype=pl.Float64),
        }
    )
    scaled_body = 3 * (pl.col("close") - pl.col("open"))
    legacy = (scaled_body / (pl.col("high") - pl.col("low"))).alias("BOP")
    result = frame.select(ti.bop("open", "high", "low", "close", scalar=3, talib=False))
    assert result.equals(frame.select(legacy))


type PriceFormula = tuple[Callable[..., pl.Expr], tuple[str, ...], tuple[int, ...], int | float]

_MIXED_FORMULAS: tuple[PriceFormula, ...] = (
    (ti.hlc3, ("high", "low", "close"), (1, 1, 1), 3.0),
    (ti.wcp, ("high", "low", "close"), (1, 1, 2), 4),
    (ti.avgprice, ("open", "high", "low", "close"), (1, 1, 1, 1), 4.0),
    (ti.ohlc4, ("open", "high", "low", "close"), (1, 1, 1, 1), 4),
)


def _left_associated_average(columns: list[pl.Expr], weights: tuple[int, ...], divisor: int | float) -> pl.Expr:
    total = columns[0]
    for column, weight in zip(columns[1:], weights[1:], strict=True):
        total = total + (column if weight == 1 else weight * column)
    return (total / pl.lit(divisor)).alias("average")


def _assert_same_average(actual: pl.DataFrame, expected: pl.DataFrame) -> None:
    assert_frame_equal(actual, expected, check_exact=True)
    assert actual.to_series().is_null().equals(expected.to_series().is_null())
    if actual.dtypes[0].is_float():
        binary_format = ">f" if actual.dtypes[0] == pl.Float32 else ">d"
        assert [pack(binary_format, value) for value in actual.to_series().drop_nulls()] == [
            pack(binary_format, value) for value in expected.to_series().drop_nulls()
        ]


@pytest.mark.parametrize(
    "formula,position",
    [
        pytest.param(formula, position, id=f"{formula[0].__name__}-{formula[1][position]}")
        for formula in _MIXED_FORMULAS
        for position in range(len(formula[1]))
    ],
)
@pytest.mark.parametrize("special", [pl.Decimal(20, 2), pl.Int128, pl.UInt128, pl.Float32])
@pytest.mark.parametrize("signed", [True, False])
def test_r3_mixed_formulas_widen_independent_nodes(
    formula: PriceFormula, position: int, special: pl.DataType, signed: bool
) -> None:
    indicator, names, weights, divisor = formula
    src_dtype, safe_dtype = (pl.Int8, pl.Int16) if signed else (pl.UInt8, pl.UInt16)
    narrow = [127, -128, 100, 12, None] if signed else [255, 0, 200, 12, None]
    special_values = [3, 0, 17, None, 2]
    if special.is_decimal():
        special_values = [None if value is None else Decimal(value) + Decimal("0.25") for value in special_values]
    frame = pl.DataFrame(
        {
            name: pl.Series(special_values, dtype=special) if index == position else pl.Series(narrow, dtype=src_dtype)
            for index, name in enumerate(names)
        }
    )
    raw_prices = [pl.col(name) for name in names]
    # Only the prefix before the mixed node and the independent weighted
    # operand can overflow on this corpus. Int16/UInt16 suffice as an oracle.
    operand_prices = [
        price.cast(safe_dtype)
        if index != position and ((index < position and position >= 2) or weights[index] > 1)
        else price
        for index, price in enumerate(raw_prices)
    ]
    historical = frame.lazy().select(_left_associated_average(raw_prices, weights, divisor))
    reference_expr = _left_associated_average(operand_prices, weights, divisor)
    reference = frame.lazy().select(reference_expr)
    indicator_expr = indicator(*names, talib=False).alias("average")
    query = frame.lazy().select(indicator_expr)
    assert query.collect_schema() == historical.collect_schema() == reference.collect_schema()
    if indicator is ti.hlc3:
        _assert_same_average(frame.select(indicator_expr), frame.select(reference_expr))
        for engine in ("in-memory", "auto", "streaming"):
            _assert_same_average(query.collect(engine=engine), reference.collect(engine=engine))
        return
    expected = reference.collect()
    assert query.collect().schema == historical.collect().schema == expected.schema
    for result in (query.collect(), frame.select(indicator_expr)):
        assert result.equals(expected)


def _check_hlc3_partition_boundary() -> None:
    assert pl.thread_pool_size() == 4
    narrow = pl.Series([127, -128, 100, 12, None], dtype=pl.Int8)
    columns = [pl.col(name) for name in ("high", "low", "close")]
    reference = _left_associated_average(columns, (1, 1, 1), 3.0)
    indicator = ti.hlc3("high", "low", "close", talib=False).alias("average")
    for dtype, memory_rounding, streaming_rounding in (
        (pl.Float32, 85.66667175292969, 85.66666412353516),
        (pl.Int128, 85.66666666666666, 85.66666666666667),
    ):
        high = pl.Series([3, 0, 17, None, 2], dtype=dtype)
        fixture = pl.DataFrame({"high": high, "low": narrow, "close": narrow})
        for height in (4, 5):
            frame = fixture.head(height)
            actual, expected = (frame.lazy().select(expr) for expr in (indicator, reference))
            assert actual.collect_schema() == expected.collect_schema()
            eager = frame.select(indicator)
            _assert_same_average(eager, frame.select(reference))
            assert eager.item(0, 0) == memory_rounding
            for engine in ("in-memory", "auto", "streaming"):
                outcome = actual.collect(engine=engine)
                _assert_same_average(outcome, expected.collect(engine=engine))
                streaming = engine == "streaming" or (engine == "auto" and POLARS_21)
                assert outcome.item(0, 0) == (streaming_rounding if height == 4 and streaming else memory_rounding)


def test_hlc3_rounding_at_streaming_partition_boundary() -> None:
    program = 'import runpy, sys; runpy.run_path(sys.argv[1])["_check_hlc3_partition_boundary"]()'
    subprocess.run(
        [sys.executable, "-c", program, __file__],
        env={**os.environ, "POLARS_MAX_THREADS": "4"},
        check=True,
    )


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128, pl.Decimal(20, 2)])
def test_r3_wcp_supported_weight_after_excluded_prefix(dtype: pl.DataType) -> None:
    high = [Decimal("100"), Decimal("0")] if dtype.is_decimal() else [100, 0]
    if dtype in (pl.Int128, pl.UInt128):
        first = pl.Series(high, dtype=dtype)
        paired = pl.Series([0, 0], dtype=dtype)
        pure = pl.DataFrame({"high": first, "low": paired, "close": pl.Series([100, 127], dtype=pl.Int8)})
        assert pure.select(ti.wcp("high", "low", "close", talib=False)).to_series().to_list() == [75.0, 63.5]
    frame = pl.DataFrame(
        {
            "high": pl.Series(high, dtype=dtype),
            "low": pl.Series([-128, 0], dtype=pl.Int8),
            "close": pl.Series([100, 127], dtype=pl.Int8),
        }
    )
    actual = frame.lazy().select(ti.wcp("high", "low", "close", talib=False))
    reference = frame.lazy().select(
        ((pl.col("high") + pl.col("low") + 2 * pl.col("close").cast(pl.Int16)) / 4).alias("WCP")
    )
    assert actual.collect_schema() == reference.collect_schema()
    assert actual.collect().equals(reference.collect())
    expected = [Decimal("43.00"), Decimal("63.50")] if dtype.is_decimal() else [43.0, 63.5]
    assert actual.collect().to_series().to_list() == expected


def test_r3_wide_mixed_price_boundaries_preserve_small_residuals() -> None:
    prefix = pl.DataFrame(
        {
            "high": pl.Series([-(2**63)], dtype=pl.Int64),
            "low": pl.Series([2**63 + 1], dtype=pl.UInt64),
            "close": pl.Series([Decimal("-0.50")], dtype=pl.Decimal(20, 2)),
        }
    )
    typical = prefix.lazy().select(ti.hlc3("high", "low", "close", talib=False))
    assert typical.collect_schema() == pl.Schema({"HLC3": pl.Float64})
    assert typical.collect().to_series().to_list() == [pytest.approx(1 / 6, rel=1e-15)]

    weight = pl.DataFrame(
        {
            "high": pl.Series([-(2**64)], dtype=pl.Int128),
            "low": pl.Series([0], dtype=pl.Int8),
            "close": pl.Series([2**63 + 1], dtype=pl.UInt64),
        }
    )
    weighted = weight.lazy().select(ti.wcp("high", "low", "close", talib=False))
    assert weighted.collect_schema() == pl.Schema({"WCP": pl.Float64})
    assert weighted.collect().to_series().to_list() == [0.5]


@pytest.mark.parametrize("scalar", [-(2**121), -(2**120), 2**120, 2**121])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_r4_bop_float32_range_divides_before_narrowing(scalar: int, offset: int) -> None:
    width = 2**125
    frame = pl.DataFrame(
        {
            "open": pl.Series([-128, 127, 0, None, 0], dtype=pl.Int8),
            "high": pl.Series([width, width, 0, width, None], dtype=pl.Float32),
            "low": pl.Series([0, 0, 0, 0, 0], dtype=pl.Float32),
            "close": pl.Series([127, -128, 0, 1, 1], dtype=pl.Int8),
        }
    )
    options = dict(talib=False, offset=offset)
    expr = ti.bop("open", "high", "low", "close", scalar=scalar, **options)
    float_scalar = ti.bop("open", "high", "low", "close", scalar=float(scalar), **options)
    exact = float(Fraction(scalar * 255, width))
    expected = pl.Series("BOP", [exact, -exact, 0.0, None, None], dtype=pl.Float32).shift(offset)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"BOP": pl.Float32})
    for result in (query.collect(), frame.select(expr)):
        assert result.schema == pl.Schema({"BOP": pl.Float32})
        assert result["BOP"].is_null().equals(expected.is_null())
        assert result["BOP"].equals(expected)
    floating = frame.select(float_scalar)["BOP"]
    assert floating.dtype == pl.Float64
    assert floating.to_list() == expected.to_list()


@pytest.mark.parametrize("scalar", [-65_795, 65_795])
def test_r4_bop_float32_rounds_the_integer_scaled_quotient_once(scalar: int) -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([-128, 127], dtype=pl.Int8),
            "high": pl.Series([172, 172], dtype=pl.Float32),
            "low": pl.Series([-128, -128], dtype=pl.Float32),
            "close": pl.Series([127, -128], dtype=pl.Int8),
        }
    )
    expected = float(Fraction(scalar * 255, 300))
    assert abs(expected) == 55_925.75
    expr = ti.bop("open", "high", "low", "close", scalar=scalar, talib=False)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"BOP": pl.Float32})
    for result in (query.collect(), frame.select(expr)):
        assert result.schema == pl.Schema({"BOP": pl.Float32})
        assert result["BOP"].to_list() == [expected, -expected]


@pytest.mark.parametrize("indicator", [ti.ohlc4, ti.avgprice])
def test_r4_boolean_boundary_keeps_original_integer_operation_availability(
    indicator: Callable[..., pl.Expr],
) -> None:
    rows = [
        (-64, 1, -66, True),
        (63, 64, 1, True),
        (-64, 1, -64, True),
        (63, 64, 1, None),
        (None, 1, -66, True),
    ]
    frame = pl.DataFrame(
        rows,
        schema={"open": pl.Int8, "high": pl.Int8, "low": pl.Int8, "close": pl.Boolean},
        orient="row",
    )
    prices = ("open", "high", "low", "close")
    expr = indicator(*prices, talib=False)
    name = expr.meta.output_name()
    opening, high, low, close = (pl.col(price) for price in prices)
    divisor = 4 if indicator is ti.ohlc4 else 4.0
    legacy = (((opening + high) + low) + close) / pl.lit(divisor)
    reference = frame.lazy().select(legacy.alias(name))
    expected = [-32.0, -31.75, -31.5, None, None]
    assert reference.collect().to_series().to_list() == expected
    query = frame.lazy().select(expr)
    assert query.collect_schema() == reference.collect_schema() == pl.Schema({name: pl.Float64})
    for result in (query.collect(), frame.select(expr)):
        assert result.schema == pl.Schema({name: pl.Float64})
        assert result[name].is_null().to_list() == [False, False, False, True, True]
        assert result[name].to_list() == expected


@pytest.mark.parametrize("indicator", [ti.ohlc4, ti.avgprice])
@pytest.mark.parametrize(
    "opening,low,early_dtype,low_dtype,legacy_value,corrected",
    [
        (100, 0, pl.Int8, pl.Int8, -13.75, -13.75),
        (250, 0, pl.UInt8, pl.UInt8, 61.25, 61.25),
        (127, 0, pl.Int8, pl.Int16, -0.25, 63.75),
    ],
    ids=["signed-residue", "unsigned-residue", "wide-enclosing-integer"],
)
def test_r4_boolean_boundary_retains_legacy_width_and_widens_the_eligible_prefix(
    indicator: Callable[..., pl.Expr],
    opening: int,
    low: int,
    early_dtype: pl.DataType,
    low_dtype: pl.DataType,
    legacy_value: float,
    corrected: float,
) -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([opening], dtype=early_dtype),
            "high": pl.Series([opening], dtype=early_dtype),
            "low": pl.Series([low], dtype=low_dtype),
            "close": pl.Series([True], dtype=pl.Boolean),
        }
    )
    prices = ("open", "high", "low", "close")
    open_price, high_price, low_price, close_price = (pl.col(price) for price in prices)
    divisor = 4 if indicator is ti.ohlc4 else 4.0
    legacy = (((open_price + high_price) + low_price) + close_price) / pl.lit(divisor)
    assert frame.select(legacy).item() == legacy_value
    expr = indicator(*prices, talib=False)
    name = expr.meta.output_name()
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({name: pl.Float64})
    for result in (query.collect(), frame.select(expr)):
        assert result.schema == pl.Schema({name: pl.Float64})
        assert result[name].is_null().to_list() == [False]
        assert result[name].to_list() == [corrected]


@pytest.mark.parametrize("scale", [-65795, 65795])
def test_bop_float32_range_rounds_nonrepresentable_quotient(scale: int) -> None:
    frame = pl.LazyFrame(
        {
            "o": pl.Series([-128, 127, None], dtype=pl.Int8),
            "c": pl.Series([127, -128, None], dtype=pl.Int8),
            "h": pl.Series([301] * 3, dtype=pl.Float32),
            "l": pl.Series([0] * 3, dtype=pl.Float32),
        }
    )
    value = float(Fraction(255 * scale, 301))
    expected = pl.Series("BOP", [value, -value, None], dtype=pl.Float32)
    assert expected[0] != value
    output = frame.select(ti.bop("o", "h", "l", "c", scalar=scale, talib=False))
    assert output.collect_schema() == {"BOP": pl.Float32}
    for engine in ("in-memory", "streaming"):
        result = output.collect(engine=engine).to_series()
        assert result.dtype == expected.dtype
        assert result.to_list() == expected.to_list()


@pytest.mark.parametrize("open_type,close_type", [(pl.UInt16, pl.UInt16), (pl.UInt8, pl.UInt16), (pl.UInt16, pl.UInt8)])
@pytest.mark.parametrize("scale", [-129, -128, -127, -2, -1, 0, 1, 127, 128])
def test_unsigned_bop_float32_scale_boundaries(open_type: pl.DataType, close_type: pl.DataType, scale: int) -> None:
    """The Float32 range fixes the final rounding across negative integer scale boundaries."""
    frame = pl.LazyFrame(
        {
            "o": pl.Series([11, 15, None], dtype=open_type),
            "c": pl.Series([15, 11, 15], dtype=close_type),
            "h": pl.Series([301] * 3, dtype=pl.Float32),
            "l": pl.Series([0] * 3, dtype=pl.Float32),
        }
    )
    value = float(Fraction(4 * scale, 301))
    expected = pl.Series("BOP", [value, -value, None], dtype=pl.Float32)
    query = frame.select(ti.bop("o", "h", "l", "c", scalar=scale, talib=False))
    assert query.collect_schema() == {"BOP": pl.Float32}
    for engine in ("in-memory", "streaming"):
        actual = query.collect(engine=engine).to_series()
        assert actual.dtype == expected.dtype
        assert actual.to_list() == expected.to_list()


@pytest.mark.parametrize("body_type", [pl.Int16, pl.UInt16, pl.Float32, pl.Float64])
@pytest.mark.parametrize("scale", [65795, -128, 1])
def test_bop_scale_preserves_compound_callback_order(body_type: pl.DataType, scale: int) -> None:
    """Keep scale inference from re-evaluating caller input callbacks."""
    frame = pl.LazyFrame(
        {
            "o": pl.Series([11], dtype=body_type),
            "c": pl.Series([15], dtype=body_type),
            "h": pl.Series([301], dtype=pl.Float32),
            "l": pl.Series([0], dtype=pl.Float32),
        }
    )
    events: list[str] = []

    def operand(name: str) -> pl.Expr:
        def observe(expr: pl.Expr, _dtype: pl.DataType) -> pl.Expr:
            events.append(name)
            return expr

        return pl.col(name).pipe_with_dtype(observe)

    query = frame.select(ti.bop(*(operand(name) for name in "ohlc"), scalar=scale, talib=False))
    expected = (
        "hlcohlhlcohlhlcohlhlhlcohlcohlcohlcohlcohlcohlcohlcohlhlcohl"
        "cohlcohlcohlhlcohlcohlcohlcohlcohlcohlcohlcohlhlcohlcohlcohlcohl"
    )
    for engine in (None, "in-memory", "streaming"):
        events.clear()
        if engine is None:
            query.collect_schema()
        else:
            query.collect(engine=engine)
        assert "".join(events) == expected


@pytest.mark.parametrize("computed", [False, True])
@pytest.mark.parametrize("range_type", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("scale", [-1, 1, 128, 65795])
def test_bop_declared_null_body_preserves_float_range(scale: int, range_type: pl.DataType, computed: bool) -> None:
    """A scaled pair of declared Null operands retains the floating range's carrier."""
    frame = pl.LazyFrame(
        {
            "o": pl.Series([None, None], dtype=pl.Null),
            "c": pl.Series([None, None], dtype=pl.Null),
            "h": pl.Series([301, 301], dtype=range_type),
            "l": pl.Series([0, 0], dtype=range_type),
        }
    )
    opened, closed = pl.col("o"), pl.col("c")
    if computed:
        opened, closed = opened.shift(1), closed.shift(-1)
    query = frame.select(ti.bop(opened, "h", "l", closed, scalar=scale, talib=False))
    assert query.collect_schema() == {"BOP": range_type}
    for engine in ("in-memory", "streaming"):
        observed = query.collect(engine=engine)
        assert observed.schema == {"BOP": range_type}
        assert observed.rows() == [(None,), (None,)]
