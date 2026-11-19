"""Independent price arithmetic oracles for composed indicators."""

import math
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from statistics import pstdev
from sys import float_info

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils import high_low_range, non_zero_range, real_body

PRICE_PATTERN = (
    (125, -102, 117, -75),
    (120, 76, 83, 110),
    (104, 53, 98, 71),
    (100, 4, 5, 85),
    (47, 23, 36, 45),
    (121, -123, -98, 42),
)
PRICE_NAMES = ("high", "low", "open", "close")


def _frame(rows: list[tuple[int, int, int, int]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=dict.fromkeys(PRICE_NAMES, pl.Int8), orient="row").with_columns(
        pl.lit(1, dtype=pl.Int64).alias("volume")
    )


def _fraction_mean(values: list[Fraction]) -> Fraction:
    return sum(values, Fraction(0)) / len(values)


def _ema(values: list[Fraction], length: int, alpha: Fraction) -> list[Fraction]:
    result = [_fraction_mean(values[:length])]
    for value in values[length:]:
        result.append(alpha * value + (1 - alpha) * result[-1])
    return result


@pytest.mark.parametrize(
    "indicator", ["ad", "cmf", "emv", "pdist", "accbands", "vortex", "rwi", "rvgi", "massi", "cvi", "atr", "vwap"]
)
def test_composed_price_operations(indicator: str, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = list((PRICE_PATTERN * 18)[:100])
    high, low, open_price, close = (list(values) for values in zip(*rows, strict=True))
    ranges = [Fraction(upper - lower) for upper, lower in zip(high, low, strict=True)]
    bodies = [Fraction(settle - opening) for opening, settle in zip(open_price, close, strict=True)]
    clv = [Fraction(2 * settle - upper - lower, upper - lower) for upper, lower, _, settle in rows]
    true_ranges = [
        Fraction(max(high[index] - low[index], abs(high[index] - close[index - 1]), abs(close[index - 1] - low[index])))
        for index in range(1, len(rows))
    ]
    wilder = _ema(true_ranges, 3, Fraction(1, 3))
    emas = _ema(ranges, 3, Fraction(1, 2))
    high_low_close = ("high", "low", "close")
    match indicator:
        case "ad":
            expression = ti.ad(*high_low_close, "volume", talib=False)
            start, expected = 0, sum(clv[:1])
        case "cmf":
            expression = ti.cmf(*high_low_close, "volume", length=3)
            start, expected = 2, _fraction_mean(clv[:3])
        case "emv":
            expression = ti.emv("high", "low", "volume")
            first, second = [Fraction(upper + lower, 2) for upper, lower, _, _ in rows[:2]]
            start, expected = 1, (second - first) * ranges[1] * 10_000
        case "pdist":
            expression = ti.pdist("open", *high_low_close)
            start, expected = 1, 2 * ranges[1] + abs(open_price[1] - close[0]) - abs(bodies[1])
        case "accbands":
            expression = ti.accbands(*high_low_close, length=3, talib=False).struct.field("ACCBL_3")
            start = 2
            expected = _fraction_mean(
                [lower * (1 - Fraction(4 * (upper - lower), upper + lower)) for upper, lower, _, _ in rows[:3]]
            )
        case "vortex":
            expression = ti.vortex(*high_low_close, length=3).struct.field("VTXP_3")
            start = 3
            expected = Fraction(sum(abs(high[index] - low[index - 1]) for index in range(1, 4)), sum(true_ranges[:3]))
        case "rwi":
            expression = ti.rwi(*high_low_close, length=3, talib=False).struct.field("RWIh_3")
            start, expected = 3, (high[3] - low[0]) / (float(wilder[0]) * math.sqrt(3))
        case "rvgi":
            expression = ti.rvgi("open", *high_low_close, length=3, swma_length=2).struct.field("RVGI_3_2")
            start = 3
            expected = sum(bodies[index - 1] + bodies[index] for index in range(1, 4)) / sum(
                ranges[index - 1] + ranges[index] for index in range(1, 4)
            )
        case "massi":
            expression = ti.massi("high", "low", fast=2, slow=3)
            first_ema = _ema(ranges, 2, Fraction(2, 3))
            second_ema = _ema(first_ema, 2, Fraction(2, 3))
            start, expected = (
                4,
                sum(
                    numerator / denominator
                    for numerator, denominator in zip(first_ema[1:4], second_ema[:3], strict=True)
                ),
            )
        case "cvi":
            expression = ti.cvi("high", "low", length=3)
            start, expected = 5, 100 * (emas[3] - emas[0]) / emas[0]
        case "atr":
            expression = ti.atr(*high_low_close, length=3, talib=False)
            start, expected = 3, wilder[0]
        case "vwap":
            monkeypatch.setitem(Imports, "talib", False)
            expression = ti.vwap(*high_low_close, "volume")[0]
            start, expected = 1, Fraction(sum(upper + lower + settle for upper, lower, _, settle in rows[:2]), 6)
        case _:
            raise AssertionError(indicator)
    result = _frame(rows).select(expression).to_series()
    assert result[start] == pytest.approx(float(expected))


def test_vfi_typical_price_cutoff_and_seed() -> None:
    rows = [(high, max(1, low), opening, max(2, close)) for high, low, opening, close in (PRICE_PATTERN * 18)[:100]]
    typical = [float(Fraction(high + low + close, 3)) for high, low, _, close in rows]
    log_changes = [math.log(right) - math.log(left) for left, right in zip(typical, typical[1:])]
    signed_volume = []
    for index in range(30, len(rows)):
        cutoff = 0.2 * pstdev(log_changes[index - 30 : index]) * rows[index][3]
        movement = typical[index] - typical[index - 1]
        signed_volume.append(1 if movement > cutoff else -1 if movement < -cutoff else 0)
    raw = [Fraction(sum(signed_volume[index - 2 : index + 1])) for index in range(2, len(signed_volume))]
    expected = _ema(raw, 3, Fraction(1, 2))
    result = _frame(rows).select(ti.vfi("close", "volume", length=3, high="high", low="low")).to_series()
    assert result[:34].null_count() == 34
    assert result[34:].to_list() == pytest.approx([float(value) for value in expected])


def test_expression_ranges_preserve_epsilon_and_original_float_dtype() -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([125, 9, None, 1], dtype=pl.Int8),
            "low": pl.Series([-102, 9, 5, -2], dtype=pl.Int8),
            "open": pl.Series([117, 12, None, 4], dtype=pl.Int8),
            "close": pl.Series([-75, 12, 5, 5], dtype=pl.Int8),
        }
    )
    expressions = (
        non_zero_range("high", "low").alias("range"),
        high_low_range("high", "low").alias("high_low"),
        real_body("open", "close").alias("body"),
    )
    expected = [
        [227, float_info.epsilon, None, 3],
        [227, float_info.epsilon, None, 3],
        [-192, float_info.epsilon, None, 1],
    ]
    for dtype, result_dtype in ((pl.Int8, pl.Float64), (pl.Float32, pl.Float32)):
        result = frame.cast(dtype).select(*expressions)
        assert result.dtypes == [result_dtype] * 3
        assert [column.to_list() for column in result] == expected
    mixed = frame.with_columns(pl.col("low").cast(pl.Float32)).select(*expressions)
    assert mixed["range"].dtype == pl.Float32
    assert mixed["range"].to_list() == expected[0]


def test_raw_keltner_range_and_lazybear_midpoint() -> None:
    frame = _frame([(63, 61, 62, 62), (66, 60, 64, 64), (67, 61, 66, 66), (68, 62, 66, 66)])
    upper = _frame([(127, -126, 0, 1), (126, -128, 0, 3)])
    band = upper.select(ti.kc("high", "low", "close", tr=False, mamode="sma", length=2, talib=False)).to_series()
    assert band.struct.field("kcu")[1] == 509
    momentum = frame.select(
        ti.squeeze("high", "low", "close", bb_length=2, kc_length=2, lazybear=True, use_tr=False)
    ).to_series()
    assert momentum.struct[0][-1] == pytest.approx(0.75)


@pytest.mark.skipif(not Imports["talib"], reason="requires a real TA-Lib installation")
def test_exact_ad_and_accbands_retain_c_backend_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    names = ("high", "low", "close", "volume")
    rows = [
        (None, 1, 2, 10),
        (7, 1, 3, 1),
        (4, 4, 3, None),
        (2, -2, 1, 2),
        (None, 1, 2, 5),
        (5, 1, 3, 1),
        (5, 1, None, 1),
        (5, 1, 4, 1),
    ]
    frame = pl.DataFrame(rows, schema=dict.fromkeys(names, pl.Int64), orient="row")
    expressions = [
        ti.ad(*names),
        ti.accbands(*names[:3], length=2, offset=-1),
    ]
    expected = frame.cast(pl.Float64).select(*expressions).unnest("ACCBANDS_2")

    def fail(*args: object, **kwargs: object) -> None:
        pytest.fail("TA-Lib consumed wide raw prices")

    for name in ("AD", "ACCBANDS"):
        monkeypatch.setattr(talib, name, fail)
    computed = frame.select(*expressions).unnest("ACCBANDS_2")
    for column in computed:
        assert column.equals(expected[column.name]), column.name

    base = 2**62
    wide = pl.DataFrame(
        [(base, base + 3, base + 1, 1), (base + 4, base, base + 3, 1)],
        schema=dict.fromkeys(names, pl.Int64),
        orient="row",
    )
    # TA-Lib skips nonpositive ranges, then accumulates the second row's flow.
    assert wide.select(ti.ad(*names)).to_series().to_list() == [0.0, 0.5]
    wide = pl.DataFrame(
        [(base + 3, base, base + 1, 1), (base + 3, base, base + 2, 1)],
        schema=dict.fromkeys(names, pl.Int64),
        orient="row",
    )
    assert wide.select(ti.ad(*names)).to_series().to_list() == pytest.approx([-1 / 3, 0])
    wide_band = wide.select(ti.accbands(*names[:3], length=2)).to_series()
    ratio = Fraction(12, 2 * base + 3)
    expected_band = (float(base * (1 - ratio)), float(Fraction(2 * base + 3, 2)), float((base + 3) * (1 + ratio)))
    assert tuple(wide_band[1].values()) == expected_band


def test_price_distance_keeps_small_residual_of_large_integer_terms() -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([0, 0], dtype=pl.UInt64),
            "high": pl.Series([2, 2], dtype=pl.UInt64),
            "low": pl.Series([1, 1], dtype=pl.UInt64),
            "close": pl.Series([2**63 + 2, 2**63 + 1], dtype=pl.UInt64),
        }
    )
    result = frame.lazy().select(ti.pdist("open", "high", "low", "close"))
    assert result.collect_schema() == pl.Schema({"PDIST": pl.Float64})
    assert result.collect().to_series().to_list() == [None, 3.0]


def test_mixed_price_distance_keeps_float32_at_first_mixed_operation() -> None:
    frame = pl.DataFrame(
        {
            "open": pl.Series([117, 100], dtype=pl.Int8),
            "close": pl.Series([-75, -100], dtype=pl.Int8),
            "high": pl.Series([127, 126.125], dtype=pl.Float32),
            "low": pl.Series([-127, -126], dtype=pl.Float32),
        }
    )
    selected = frame.lazy().select(ti.pdist("open", "high", "low", "close"))
    assert selected.collect_schema() == pl.Schema({"PDIST": pl.Float32})
    assert selected.collect().to_series().to_list() == [None, 2 * 252.125 + 175 - 200]


@pytest.mark.skipif(not Imports["talib"], reason="requires a real TA-Lib installation")
def test_c_ad_and_accbands_keep_normal_c_path_for_narrow_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    frame = pl.DataFrame(
        {
            "high": pl.Series([11, 12, 13], dtype=pl.Int8),
            "low": pl.Series([9, 10, 11], dtype=pl.Int8),
            "close": pl.Series([10, 11, 12], dtype=pl.Int8),
            "volume": pl.Series([3, 4, 5], dtype=pl.UInt64),
        }
    )
    indicators = (ti.ad("high", "low", "close", "volume"), ti.accbands("high", "low", "close", length=2))
    expected = frame.cast(pl.Float64).select(indicators)
    calls: list[str] = []

    type PriceArray = NDArray[np.float64]
    type BackendOutput = PriceArray | tuple[PriceArray, PriceArray, PriceArray]

    def spy(name: str, target: Callable[..., BackendOutput]) -> Callable[..., BackendOutput]:
        def compute(*prices: PriceArray, **kwargs: int) -> BackendOutput:
            calls.append(name)
            assert all(price.dtype.name == "float64" for price in prices)
            return target(*prices, **kwargs)

        return compute

    for backend in ("AD", "ACCBANDS"):
        monkeypatch.setattr(talib, backend, spy(backend, getattr(talib, backend)))
    assert frame.select(indicators).equals(expected)
    assert sorted(calls) == ["ACCBANDS", "AD"]

    def fail(*args: object, **kwargs: object) -> None:
        pytest.fail("TA-Lib AD entered on an empty zero-lookback batch")

    monkeypatch.setattr(talib, "AD", fail)
    result = frame.head(0).select(indicators[0]).to_series()
    assert result.dtype == pl.Float64
    assert result.is_empty()


@pytest.mark.skipif(not Imports["talib"], reason="requires a real TA-Lib installation")
@pytest.mark.parametrize("floating", ["high", "low"])
@pytest.mark.parametrize("missing", [None, math.nan])
@pytest.mark.parametrize("poison", ["close", "volume"])
def test_review_mixed_c_ad_nonpositive_and_missing_ranges(floating: str, missing: float | None, poison: str) -> None:
    values = {"high": [10] * 8, "low": [0] * 8, "close": [8] * 8, "volume": [10] * 8}
    values[floating][0] = values[floating][2] = missing
    values[floating][3] = 0 if floating == "high" else 10
    values[poison][5] = None
    frame = pl.DataFrame(
        {name: pl.Series(data, dtype=pl.Float64 if name == floating else pl.Int64) for name, data in values.items()}
    )
    expression = ti.ad("high", "low", "close", "volume")
    candidate = frame.lazy().select(expression).collect().to_series()
    expected = frame.cast(pl.Float64).select(expression).to_series()
    assert candidate.dtype == expected.dtype == pl.Float64
    assert candidate.null_count() == expected.null_count() == 0
    assert expected.is_nan().to_list() == [True, False, False, False, False, True, True, True]
    assert expected[1:5].to_list() == [6.0, 6.0, 6.0, 12.0]
    assert candidate.equals(expected)


@pytest.mark.skipif(not Imports["talib"], reason="requires a real TA-Lib installation")
def test_review_mixed_c_ad_positive_infinite_range_keeps_c_behavior() -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([10, 10, 10], dtype=pl.Int64),
            "low": [0.0, -math.inf, 0.0],
            "close": pl.Series([8, 8, 8], dtype=pl.Int64),
            "volume": [10, 10, 10],
        }
    )
    expression = ti.ad("high", "low", "close", "volume")
    observed = frame.select(expression).to_series()
    expected = frame.cast(pl.Float64).select(expression).to_series()
    assert expected.is_nan().to_list() == [False, True, True]
    assert observed.equals(expected)


def test_review_decimal_emv_keeps_historical_midpoint_precision() -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([Decimal("1.01"), Decimal("1.02")], dtype=pl.Decimal(20, 2)),
            "low": pl.Series([Decimal("0"), Decimal("0")], dtype=pl.Decimal(20, 2)),
            "volume": [1, 1],
        }
    )
    high, low, volume = (pl.col(name) for name in ("high", "low", "volume"))
    midpoint = (high + low) / pl.lit(2.0)
    width = high - low
    epsilon_range = pl.when(width == 0).then(width + float_info.epsilon).otherwise(width)
    legacy = ((midpoint - midpoint.shift()) / (volume / pl.lit(10_000) / epsilon_range)).alias("EMV")
    candidate = frame.lazy().select(ti.emv(high, low, volume))
    expected = frame.lazy().select(legacy)
    assert candidate.collect_schema() == expected.collect_schema()
    assert candidate.collect().schema == expected.collect().schema
    assert candidate.collect().to_series().to_list() == [None, pytest.approx(51.0)]
    assert candidate.collect().equals(expected.collect())


def test_review_decimal_vfi_uses_float_typical_price() -> None:
    prices = [Decimal(index) / 100 for index in range(101, 161)]
    frame = pl.DataFrame({name: pl.Series(prices, dtype=pl.Decimal(20, 2)) for name in ("high", "low", "close")})
    frame = frame.with_columns(pl.lit(1, dtype=pl.Int64).alias("volume"))
    actual = frame.select(ti.vfi("close", "volume", length=3, high="high", low="low")).to_series()
    expected = frame.cast(pl.Float64).select(ti.vfi("close", "volume", length=3, high="high", low="low")).to_series()
    assert actual.dtype == expected.dtype == pl.Float64
    assert actual.is_null().to_list() == expected.is_null().to_list() == [True] * 34 + [False] * 26
    assert actual[34:].to_list() == expected[34:].to_list() == [3.0] * 26


@pytest.mark.parametrize("high_decimal", [False, True])
def test_r3_decimal_money_flow_keeps_exact_eligible_terms(high_decimal: bool) -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([Decimal("100")] * 3, dtype=pl.Decimal(20, 2))
            if high_decimal
            else pl.Series([100] * 3, dtype=pl.Int8),
            "low": pl.Series([Decimal("0")] * 3, dtype=pl.Decimal(20, 2)),
            "close": pl.Series([100, 75, None], dtype=pl.Int8),
            "volume": pl.Series([1.0] * 3, dtype=pl.Float64),
        }
    )
    expressions = (
        ti.ad("high", "low", "close", "volume", talib=False),
        ti.cmf("high", "low", "close", "volume", length=1),
    )
    query = frame.lazy().select(*expressions)
    oracle = frame.with_columns(pl.col("close").cast(pl.Int16)).lazy().select(*expressions)
    assert query.collect_schema() == oracle.collect_schema()
    for result in (frame.select(*expressions), query.collect()):
        assert result.dtypes == [pl.Float64, pl.Float64]
        assert result["AD"].to_list() == [1.0, 1.5, None]
        assert result["CMF_1"].to_list() == [1.0, 0.5, None]
        assert result.equals(oracle.collect())


@pytest.mark.parametrize(
    "close,volume,accumulated,rolling",
    [
        ([20, 75], [0.0, 1.0], [0.0, 0.5], [None, 0.5]),
        ([75, 20, 75], [1.0, 0.0, 1.0], [0.5, 0.5, 1.0], [None, 0.5, 0.5]),
    ],
)
def test_r3_uint128_money_flow_keeps_zero_volume_observations(
    close: list[int], volume: list[float], accumulated: list[float], rolling: list[float | None]
) -> None:
    size = len(close)
    frame = pl.DataFrame(
        {
            "high": pl.Series([100] * size, dtype=pl.UInt64),
            "low": pl.Series([0] * size, dtype=pl.UInt128),
            "close": pl.Series(close, dtype=pl.UInt64),
            "volume": pl.Series(volume, dtype=pl.Float64),
        }
    )
    prices = ("high", "low", "close", "volume")
    expressions = (ti.ad(*prices, talib=False), ti.cmf(*prices, length=2))
    query = frame.lazy().select(*expressions)
    assert query.collect_schema() == pl.Schema({"AD": pl.Float64, "CMF_2": pl.Float64})
    for result in (query.collect(), frame.select(*expressions)):
        assert result["AD"].is_null().to_list() == [False] * size
        assert result["AD"].is_nan().to_list() == [False] * size
        assert result["CMF_2"].is_null().to_list() == [True, *([False] * (size - 1))]
        assert result["CMF_2"].is_nan().to_list() == [None, *([False] * (size - 1))]
        assert result["AD"].to_list() == accumulated
        assert result["CMF_2"].to_list() == rolling


@pytest.mark.parametrize(
    "high,low,close",
    [(40, 25, 30), (2**64 - 1, 2**64 - 101, 2**64 - 2), (100, 0, 20)],
)
def test_r3_uint128_money_flow_retains_outer_modular_subtraction(high: int, low: int, close: int) -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([high], dtype=pl.UInt64),
            "low": pl.Series([low], dtype=pl.UInt128),
            "close": pl.Series([close], dtype=pl.UInt64),
            "volume": [1.0],
        }
    )
    prices = ("high", "low", "close", "volume")
    expressions = (ti.ad(*prices, talib=False), ti.cmf(*prices, length=1))
    query = frame.lazy().select(*expressions)
    expected = float(Fraction((2 * close - high - low) % (2**128), high - low))
    assert query.collect_schema() == pl.Schema({"AD": pl.Float64, "CMF_1": pl.Float64})
    for result in (query.collect(), frame.select(*expressions)):
        assert result.select(pl.all().is_finite()).row(0) == (True, True)
        assert result.row(0) == pytest.approx((expected, expected), rel=1e-15, abs=0)
