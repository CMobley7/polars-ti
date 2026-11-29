"""Integer and mixed-source high, low, and close oscillator contracts."""

import math
import os
import re
import subprocess
import sys
import textwrap
from decimal import Decimal
from fractions import Fraction
from io import BytesIO, StringIO
from itertools import product
from typing import Literal

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils._movement import movement_integer, movement_result
from polars_ti.utils._polars import POLARS_2, POLARS_MAJOR_MINOR
from polars_ti.utils._price import declared_decimal_prices, finite_observation, integral_prices
from tests.test_indicator_price_consumers import PRICE_PATTERN, _frame

_NAN = math.nan
_A = 2**63
_NAMES = ("high", "low", "close")
_C = pytest.mark.skipif(not Imports["talib"], reason="requires installed TA-Lib")


def _prices(
    high: list[int | float | None],
    low: list[int | float | None],
    close: list[int | float | None],
    dtypes: tuple[pl.DataType, pl.DataType, pl.DataType],
) -> pl.DataFrame:
    return pl.DataFrame(
        [
            pl.Series(name, values, dtype=dtype)
            for name, values, dtype in zip(_NAMES, (high, low, close), dtypes, strict=True)
        ]
    )


def _check(frame: pl.DataFrame, expr: pl.Expr, name: str, *, dtype: pl.DataType = pl.Float64) -> pl.Series:
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({name: dtype})
    result = query.collect()
    assert result.schema == pl.Schema({name: dtype})
    assert frame.select(expr).equals(result)
    return result.to_series()


def _values(actual: pl.Series, expected: list[float | None]) -> None:
    assert actual.is_null().to_list() == [value is None for value in expected]
    assert actual.is_nan().fill_null(False).to_list() == [value is not None and math.isnan(value) for value in expected]
    np.testing.assert_allclose(
        actual.to_numpy(),
        [_NAN if value is None else value for value in expected],
        rtol=2e-7 if actual.dtype == pl.Float32 else 5e-15,
        atol=0.0,
    )
    assert [math.copysign(1, value) for value in actual if value == 0.0] == [
        math.copysign(1, value) for value in expected if value == 0.0
    ]


def _native_ultimate(
    highs: list[int],
    lows: list[int],
    closes: list[int],
    periods: tuple[int, int, int],
    *,
    drift: int = 1,
    weights: tuple[int, int, int] = (4, 2, 1),
) -> list[float | None]:
    previous = [None] * drift + closes[: len(closes) - drift]
    min_prices = [min(low, lag) if lag is not None else low for low, lag in zip(lows, previous, strict=True)]
    max_prices = [max(high, lag) if lag is not None else high for high, lag in zip(highs, previous, strict=True)]
    pressures = [close - low for close, low in zip(closes, min_prices, strict=True)]
    ranges = [high - low for high, low in zip(max_prices, min_prices, strict=True)]
    return [None] * (max(periods) - 1) + [
        float(
            100
            * sum(
                weight * Fraction(sum(pressures[end - period : end]), sum(ranges[end - period : end]))
                for period, weight in zip(periods, weights, strict=True)
            )
            / sum(weights)
        )
        for end in range(max(periods), len(closes) + 1)
    ]


def test_native_williams_matches_integer_audit_formula() -> None:
    prices = list(PRICE_PATTERN * 2)
    frame = _frame(prices)
    highs, lows, _, closes = [list(values) for values in zip(*prices, strict=True)]
    expected = [None, None] + [
        float(
            Fraction(
                100 * (closes[row] - max(highs[row - 2 : row + 1])),
                max(highs[row - 2 : row + 1]) - min(lows[row - 2 : row + 1]),
            )
        )
        for row in range(2, len(closes))
    ]
    _values(_check(frame, ti.willr(*_NAMES, 3, talib=False), "WILLR_3"), expected)


def test_native_ultimate_matches_integer_audit_formula() -> None:
    prices = list(PRICE_PATTERN * 2)
    frame = _frame(prices)
    highs, lows, _, closes = [list(values) for values in zip(*prices, strict=True)]
    _values(
        _check(frame, ti.uo(*_NAMES, 2, 3, 4, talib=False), "UO_2_3_4"),
        _native_ultimate(highs, lows, closes, (2, 3, 4)),
    )


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("low_dtype", [pl.Int64, pl.Float64])
def test_williams_retains_one_exact_tick_from_a_wide_peak(requested: bool, low_dtype: pl.DataType) -> None:
    high = 2**62 + 5
    frame = _prices([high] * 4, [0] * 4, [high - 1] * 3 + [high], (pl.Int64, low_dtype, pl.Int64))
    c_route = requested and Imports["talib"]
    warm, tie = (_NAN, -0.0) if c_route else (None, 0.0)
    tick = float(Fraction(-100, high))
    result = _check(frame, ti.willr(*_NAMES, 3, talib=requested), "WILLR_3")
    _values(result, [warm, warm, tick, tie])


@pytest.mark.parametrize("requested", [False, True])
def test_williams_widens_narrow_range_before_float32_division(requested: bool) -> None:
    c_route = requested and Imports["talib"]
    frame = _prices([127] * 3, [-128] * 3, [71.0] * 3, (pl.Int8, pl.Int8, pl.Float32))
    willr = _check(frame, ti.willr(*_NAMES, 2, talib=requested), "WILLR_2", dtype=pl.Float64 if c_route else pl.Float32)
    _values(willr, [_NAN if c_route else None, *[float(Fraction(-5600, 255))] * 2])


@pytest.mark.parametrize("requested", [False, True])
def test_ultimate_widens_narrow_pressure_before_real_division(requested: bool) -> None:
    c_route = requested and Imports["talib"]
    frame = _prices([127.0] * 3, [-128] * 3, [127] * 3, (pl.Float32, pl.Int8, pl.Int8))
    uo = _check(frame, ti.uo(*_NAMES, 1, 1, 1, talib=requested), "UO_1_1_1")
    _values(uo, [_NAN if c_route else 100.0, 100.0, 100.0])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("layout", ["integer", "real_high", "real_extrema"])
def test_ultimate_retains_the_selected_wide_pressure_leg(requested: bool, layout: str) -> None:
    offsets = [1, 2, 4, 3, 5, 1, 3, 2]
    closes = [_A + value for value in offsets]
    if layout == "integer":
        high, low, dtypes = _A + 6, _A, (pl.UInt64, pl.UInt64, pl.UInt64)
        pressures, width = offsets, 6
    elif layout == "real_high":
        high, low, dtypes = float(_A + 4096), _A, (pl.Float64, pl.UInt64, pl.UInt64)
        pressures, width = offsets, 4096
    else:
        high, low, dtypes = float(_A + 4096), float(_A + 2048), (pl.Float64, pl.Float64, pl.UInt64)
        pressures, width = [-2048, *[right - left for left, right in zip(offsets[:-1], offsets[1:], strict=True)]], 4096
    frame = _prices([high] * len(closes), [low] * len(closes), closes, dtypes)
    periods = 2, 3, 4
    c_route = requested and Imports["talib"]
    expected: list[float | None] = [_NAN] * 4 if c_route else [None] * 3
    for end in range(len(expected) + 1, len(closes) + 1):
        ratios = [
            weight
            * Fraction(
                sum(pressures[end - period : end]),
                width * period - (2048 if layout == "real_extrema" and end == period else 0),
            )
            for weight, period in zip((4, 2, 1), periods, strict=True)
        ]
        expected.append(float(100 * sum(ratios) / 7))
    _values(_check(frame, ti.uo(*_NAMES, *periods, talib=requested), "UO_2_3_4"), expected)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("width", [6, 184467, 184468])
def test_williams_exact_width_uses_c_level_relative_flat_band(requested: bool, width: int) -> None:
    frame = _prices([_A + width] * 3, [_A] * 3, [_A] * 3, (pl.UInt64, pl.UInt64, pl.UInt64))
    c_route = requested and Imports["talib"]
    warm = _NAN if c_route else None
    value = 0.0 if c_route and width <= 184467 else -100.0
    _values(_check(frame, ti.willr(*_NAMES, 3, talib=requested), "WILLR_3"), [warm, warm, value])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("low", [math.inf, -math.inf, _NAN, None, 0.0])
def test_williams_mixed_real_exceptional_range_keeps_ieee_order(low: float | None, requested: bool) -> None:
    frame = _prices([6] * 3, [low] * 3, [5] * 3, (pl.Int64, pl.Float64, pl.Int64))
    c_route = requested and Imports["talib"]
    if low == 0.0:
        expected = [_NAN if c_route else None, -100 / 6, -100 / 6]
    elif c_route:
        expected = [_NAN, 0.0, 0.0] if low in (math.inf, -math.inf) else [_NAN] * 3
    elif low is None:
        expected = [None] * 3
    else:
        expected = [None, _NAN, _NAN]
    _values(_check(frame, ti.willr(*_NAMES, 2, talib=requested), "WILLR_2"), expected)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(
    "first,expected",
    [
        (math.inf, [math.inf, _NAN, 40.0]),
        (-math.inf, [-math.inf, _NAN, 40.0]),
        (_NAN, [_NAN, _NAN, 40.0]),
        (None, [None, None, 40.0]),
        (6.0, [100.0, -math.inf, 40.0]),
    ],
)
def test_ultimate_mixed_previous_close_self_difference_keeps_ieee_and_nulls(
    first: float | None, expected: list[float | None], requested: bool
) -> None:
    frame = _prices([6, None, 6], [2, None, 2], [first, 1.0, 3.0], (pl.Int64, pl.Int64, pl.Float64))
    if requested and Imports["talib"]:
        expected = [_NAN, 0.0, 0.0] if first in (math.inf, -math.inf, 6.0) else [_NAN] * 3
    _values(_check(frame, ti.uo(*_NAMES, 1, 1, 1, talib=requested), "UO_1_1_1"), expected)


def test_williams_only_widens_the_eligible_close_low_pair() -> None:
    frame = _prices([255.0] * 3, [-128] * 3, [127] * 3, (pl.Float32, pl.Int8, pl.Int8))
    rate = float(Fraction(-12800, 383))
    _values(_check(frame, ti.willr(*_NAMES, 2, talib=False), "WILLR_2", dtype=pl.Float32), [None, rate, rate])


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
def test_native_williams_keeps_excluded_low_operand_arithmetic(dtype: pl.DataType) -> None:
    low = 2**100
    frame = _prices([10] * 3, [low] * 3, [5] * 3, (pl.Int64, dtype, pl.Int64))
    _values(_check(frame, ti.willr(*_NAMES, 2, talib=False), "WILLR_2"), [None, 0.0, 0.0])


@_C
@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
def test_accelerated_excluded_operands_retain_conversion_and_validation_precedence(dtype: pl.DataType) -> None:
    import talib

    high = 2**62 + 5
    frame = _prices([high] * 3, [0] * 3, [high - 1] * 3, (pl.Int64, dtype, pl.Int64))
    incomplete = _prices([high] * 3, [0, 0, None], [high - 1] * 3, (pl.Int64, dtype, pl.Int64))
    with pytest.raises((pl.exceptions.PanicException, pl.exceptions.InvalidOperationError)) as conversion:
        frame["low"].to_numpy()
    for expression in (ti.willr(*_NAMES, 1), ti.uo(*_NAMES, 0, 1, 2)):
        with pytest.raises(type(conversion.value)) as accelerated:
            frame.select(expression)
        assert str(accelerated.value).splitlines()[0] == str(conversion.value).splitlines()[0]
        with pytest.raises(Exception, match="TA_BAD_PARAM"):
            incomplete.select(expression)

    arrays = tuple(incomplete[name].cast(pl.Float64).to_numpy() for name in _NAMES)
    duration = np.timedelta64(-(2**31), "us")
    expression = ti.willr(*_NAMES, duration, talib=True)
    with pytest.raises(type(conversion.value)) as accelerated:
        frame.select(expression)
    assert str(accelerated.value).splitlines()[0] == str(conversion.value).splitlines()[0]
    with pytest.raises(TypeError) as direct:
        talib.WILLR(*arrays, duration)
    with pytest.raises(TypeError) as actual:
        incomplete.select(expression)
    assert str(actual.value).splitlines()[0] == str(direct.value)

    result = _check(incomplete, ti.willr(*_NAMES, 2), "WILLR_2")
    _values(pl.Series(talib.WILLR(*arrays, 2)), [_NAN, -0.0, -0.0])
    _values(result, [_NAN, *[float(Fraction(-100, high))] * 2])
    _values(_check(incomplete, ti.uo(*_NAMES, 1, 1, 1), "UO_1_1_1"), talib.ULTOSC(*arrays, 1, 1, 1).tolist())


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(
    "high,low,closes,native,c_values",
    [
        (6, 2, [3, 7, 1, 6], [None, 25.0, -125.0, 0.0], [_NAN, 0.0, -100.0, -0.0]),
        (2, 6, [4, 2, 7, 1], [None, 0.0, -125.0, 25.0], [_NAN, 0.0, -100.0, 0.0]),
        (4, 4, [3, 5, 4, 3], [None, math.inf, _NAN, -math.inf], [_NAN, 0.0, 0.0, 0.0]),
    ],
)
def test_williams_native_ieee_and_c_clipping_on_malformed_or_flat_bars(
    high: int, low: int, closes: list[int], native: list[float | None], c_values: list[float], requested: bool
) -> None:
    frame = _prices([high] * 4, [low] * 4, closes, (pl.Int64,) * 3)
    expected = c_values if requested and Imports["talib"] else native
    _values(_check(frame, ti.willr(*_NAMES, 2, talib=requested), "WILLR_2"), expected)


@pytest.mark.parametrize("dtype,peak", [(pl.Int8, 127), (pl.UInt8, 255)])
@pytest.mark.parametrize("computed", ["named", "computed_high", "computed_low"])
def test_williams_native_uses_legacy_formula_when_a_finite_float16_range_overflows(
    dtype: pl.DataType, peak: int, computed: str
) -> None:
    frame = _prices([peak, peak, peak, 1], [-65_504.0] * 4, [peak, peak - 1, 0, 1], (dtype, pl.Float16, dtype)).lazy()
    high, low = pl.col("high"), pl.col("low")
    if computed == "computed_high":
        high += pl.lit(0, dtype)
    elif computed == "computed_low":
        low = low.shift(0)
    query = frame.select(ti.willr(high, low, "close", 2, talib=False))
    schema = pl.Schema({"WILLR_2": pl.Float16})
    assert query.collect_schema() == schema
    for engine in ("in-memory", "streaming"):
        result = query.collect(engine=engine)
        assert result.schema == schema
        _values(result.to_series(), [None, _NAN, -100.0, -100.0])


@_C
@pytest.mark.parametrize("missing", [None, *_NAMES])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int64])
def test_actual_c_oscillators_keep_distinct_gap_and_flat_recovery_rules(
    missing: str | None, dtype: pl.DataType
) -> None:
    import talib

    close = [3, 4, 5, 3, 5, 4, 3, 4, 5, 3]
    values: dict[str, list[int | None]] = {
        "high": [6] * 10 + [3] * 6 + [6],
        "low": [2] * 10 + [3] * 6 + [2],
        "close": [*close, *[3] * 6, 5],
    }
    if missing:
        values[missing][5] = None
    frame = _prices(*(values[name] for name in _NAMES), (dtype,) * 3)
    arrays = tuple(frame[name].cast(pl.Float64).to_numpy() for name in _NAMES)
    with_gaps = _check(frame, ti.willr(*_NAMES, 3), "WILLR_3")
    _values(with_gaps, talib.WILLR(*arrays, 3).tolist())
    if missing is None:
        _values(with_gaps[:10], [_NAN, _NAN, -25.0, -75.0, -25.0, -50.0, -75.0, -50.0, -25.0, -75.0])
    else:
        assert with_gaps[:10].is_nan().arg_true().to_list() == [0, 1, *(range(5, 8) if missing != "close" else [5])]

    ultimate = _check(frame, ti.uo(*_NAMES, 2, 3, 4), "UO_2_3_4")
    _values(ultimate, talib.ULTOSC(*arrays, 2, 3, 4).tolist())
    if missing:
        _values(ultimate[5:10], [_NAN if missing == "close" else 0.0] * 5)
    _values(ultimate[13:17], [0.0, 0.0, 0.0, 75.0])


@_C
def test_actual_c_ultimate_real_state_survives_rollout_without_joint_flat_reset() -> None:
    import talib

    frame = _prices([100] * 6, [0.0, -(2.0**60), 1.5, 2.5, 3.5, 4.5], list(range(6)), (pl.Int64, pl.Float64, pl.Int64))
    reference = talib.ULTOSC(*(frame[name].cast(pl.Float64).to_numpy() for name in _NAMES), 2, 2, 2)
    result = _check(frame, ti.uo(*_NAMES, 2, 2, 2), "UO_2_2_2")
    _values(result, reference.tolist())
    assert result[3] == pytest.approx(100 / 98)


@_C
def test_actual_c_ultimate_joint_flat_reset_allows_new_exact_integer_ranges() -> None:
    wide = 2**61
    frame = _prices(
        [0, 0, 0, wide, 3, 4],
        [0.0, 0.0, 0.0, 4096.0, 2.0, 3.0],
        [0, 0, 0, 1, 2, 3],
        (pl.Int64, pl.Float64, pl.Int64),
    )
    result = _check(frame, ti.uo(*_NAMES, 2, 2, 2), "UO_2_2_2")
    _values(result, [_NAN, _NAN, 0.0, float(Fraction(100, wide)), float(Fraction(200, wide + 2)), 50.0])


@pytest.mark.parametrize("compound", ["all", "close", "low"])
@pytest.mark.parametrize("indicator", ["WILLR", "UO"])
def test_native_compound_decimal_inputs_keep_legacy_planned_and_materialized_schemas(
    compound: str, indicator: str
) -> None:
    frame = pl.DataFrame(
        {"high": [8, 6, 7, None, 7, 9, 2, 7], "low": [2, 2, 2, 4, 1, None, 1, 3], "close": [4, 7, 1, 4, None, 9, 1, 2]}
    )
    names = _NAMES if compound == "all" else (compound,)
    frame = frame.with_columns(pl.col(*names).cast(pl.Decimal(38, 37)))
    high, low, close = operands = [pl.col(name) / 2.0 if name in names else pl.col(name) for name in _NAMES]
    rolling_low, rolling_high = low.rolling_min(2), high.rolling_max(2)
    original_willr = 100 * ((close - rolling_low) / (rolling_high - rolling_low) - 1)
    previous = close.shift(1)
    true_low = pl.min_horizontal(low, previous)
    pressure = close - true_low
    price_range = pl.max_horizontal(high, previous) - true_low
    fast, medium, slow = (pressure.rolling_sum(period) / price_range.rolling_sum(period) for period in (1, 2, 3))
    original_ultimate = 100 * (4.0 * fast + 2.0 * medium + 1.0 * slow) / 7.0
    if indicator == "WILLR":
        name, actual, original = "WILLR_2", ti.willr(*operands, 2, talib=False), original_willr
    else:
        name, actual, original = "UO_1_2_3", ti.uo(*operands, 1, 2, 3, talib=False), original_ultimate
    reference = frame.lazy().select(original.alias(name))
    lazy = frame.lazy().select(actual)
    assert lazy.collect_schema() == reference.collect_schema()
    expected = reference.collect().to_series().to_list()
    for result in (frame.select(actual), lazy.collect()):
        assert result.schema == pl.Schema({name: pl.Float64})
        _values(result.to_series(), expected)


def test_native_declared_decimal_preserves_its_own_arithmetic_order() -> None:
    frame = pl.DataFrame(
        [
            pl.Series("high", [8, 8], dtype=pl.Int8),
            pl.Series("low", [2, 2], dtype=pl.Int8),
            pl.Series("close", [Decimal("0.33")] * 2, dtype=pl.Decimal(20, 2)),
        ]
    )
    high, low, close = (pl.col(name) for name in _NAMES)
    lowest, highest = low.rolling_min(2), high.rolling_max(2)
    reference = 100 * ((close - lowest) / (highest - lowest) - 1)
    expected = frame.select(reference.alias("WILLR_2")).to_series()
    result = _check(frame, ti.willr(*_NAMES, 2, talib=False), "WILLR_2", dtype=pl.Decimal(38, 2))
    assert result.equals(expected)


@pytest.mark.parametrize("high,low", [(127, -128), (8, 2)])
@pytest.mark.parametrize("compound", [False, True])
@pytest.mark.parametrize("requested", [False, True])
def test_mixed_decimal_willr_publishes_native_or_binding_result(
    high: int, low: int, compound: bool, requested: bool
) -> None:
    frame = _prices([high] * 4, [low] * 4, [0] * 4, (pl.Int8,) * 3).with_columns(
        pl.Series("close", [Decimal("0.70")] * 4, pl.Decimal(20, 2))
    )
    close = pl.col("close") / 2.0 if compound else pl.col("close")
    expr = ti.willr("high", "low", close, 2, talib=requested)
    c_route = requested and Imports["talib"]
    decimal_close = frame.lazy().select(close).collect_schema()["close"].is_decimal()
    if c_route:
        from talib import WILLR

        prices = frame.select(pl.col("high", "low").cast(pl.Float64), close.cast(pl.Float64))
        expected = WILLR(*(series.to_numpy() for series in prices), 2)
        result = _check(frame, expr, "WILLR_2")
        np.testing.assert_array_equal(result.to_numpy(), expected)
        assert result.null_count() == 0
    elif decimal_close:
        value = Decimal("-50.00" if high == 127 else "-127.00" if compound else "-122.00")
        result = _check(frame, expr, "WILLR_2", dtype=pl.Decimal(38, 2))
        assert result.to_list() == [None, value, value, value]
    else:
        result = _check(frame, expr, "WILLR_2")
        value = -49.66666666666667 if high == 127 else -127.49999999999999
        assert [number.hex() if number is not None else None for number in result] == [None, *[value.hex()] * 3]


@pytest.mark.parametrize("form", ["direct", "aliased", "computed", "compact", "selector"])
@pytest.mark.parametrize("decimal_close", [False, True], ids=["ordinary", "decimal"])
@pytest.mark.parametrize("requested", [False, True], ids=["native", "fallback"])
@pytest.mark.parametrize("format", ["binary", "json"])
@pytest.mark.parametrize("target", ["expression", "lazyframe"])
def test_mixed_decimal_willr_round_trips_without_cloudpickle(
    form: str,
    decimal_close: bool,
    requested: bool,
    format: Literal["binary", "json"],
    target: Literal["expression", "lazyframe"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if requested and Imports["talib"]:
        pytest.skip("requires native fallback with TA-Lib absent")
    monkeypatch.setitem(sys.modules, "cloudpickle", None)
    if decimal_close:
        frame = _prices([127] * 4, [-128] * 4, [0] * 4, (pl.Int8,) * 3).with_columns(
            pl.Series("close", [Decimal("0.70")] * 4, pl.Decimal(20, 2))
        )
        expected = pl.Series("WILLR_2", [None, *[Decimal("-50.00")] * 3], pl.Decimal(38, 2))
    else:
        frame = _prices([12] * 4, [4] * 4, [7] * 4, (pl.Int64,) * 3)
        expected = pl.Series("WILLR_2", [None, -62.5, -62.5, -62.5], pl.Float64)
    high, low, close = map(pl.col, _NAMES)
    if form == "aliased":
        high, low, close = high.alias("hh"), low.alias("ll"), close.alias("cc")
    elif form == "compact":
        low = low.shift(0)
    elif form == "selector":
        high = pl.col("^high$")
    elif form == "computed":
        high = high + pl.lit(0, frame.schema["high"])
        low = low + pl.lit(0, frame.schema["low"])
        close = close.shift(0)
    expression = ti.willr(high, low, close, 2, talib=requested)
    assert expression is not None
    query = frame.lazy().select(expression)
    original = expression.meta if target == "expression" else query
    payload = original.serialize(format=format)
    source = BytesIO(payload) if isinstance(payload, bytes) else StringIO(payload)
    if target == "expression":
        restored = frame.lazy().select(pl.Expr.deserialize(source, format=format))
    else:
        restored = pl.LazyFrame.deserialize(source, format=format)
    schema = pl.Schema({expected.name: expected.dtype})
    assert restored.collect_schema() == query.collect_schema() == schema
    for engine in ("in-memory", "streaming"):
        result = restored.collect(engine=engine)
        assert result.schema == schema
        assert result.to_series().equals(expected)
        assert result.equals(query.collect(engine=engine))


def _williams_projection(
    frame: pl.LazyFrame, expr: pl.Expr | None, layout: Literal["flat", "window", "group"]
) -> pl.LazyFrame:
    assert expr is not None
    if layout == "window":
        return frame.select(expr.over("g"))
    if layout == "group":
        return frame.group_by("g", maintain_order=True).agg(expr)
    return frame.select(expr)


@pytest.mark.parametrize(
    "dtype,carrier,high,low,scale,close,value",
    [
        (pl.Int64, pl.Int128, _A - 1, -_A, 2, "0.70", "-50.00"),
        (pl.Int64, pl.Int128, -_A, _A - 1, 2, "0.70", "-50.00"),
        (pl.UInt64, pl.Int128, 0, 2 * _A - 1, 2, f"{_A}.70", "-50.00"),
        (pl.Int8, pl.Int16, 127, -128, 0, str(10**38 - 129), "39215686274509803921568627450980392100"),
        (pl.Int8, pl.Int16, -128, 127, 2, "-" + "9" * 33 + "872.00", "392156862745098039215686274509803821.00"),
        (pl.Int8, pl.Int16, 127, -128, 35, "871.99", "292.15294117647058823529411764705882400"),
        (pl.Int64, pl.Int128, _A - 1, -_A, 19, str(10**19 - 1 - _A), "-45.7898913757247783000"),
    ],
)
@pytest.mark.parametrize("layout", ["flat", "window", "group"])
def test_mixed_decimal_willr_matches_external_exact_width(
    dtype: pl.DataType,
    carrier: pl.DataType,
    high: int,
    low: int,
    scale: int,
    close: str,
    value: str,
    layout: Literal["flat", "window", "group"],
) -> None:
    start = 1 if layout == "flat" else 2
    frame = pl.DataFrame(
        [
            pl.Series("high", [high] * 6, dtype),
            pl.Series("low", [low] * 6, dtype),
            pl.Series("close", [Decimal(close)] * 6, pl.Decimal(38, scale)),
            pl.Series("width", [None] * start + [high - low] * (6 - start), carrier),
            pl.Series("g", [1, 0] * 3),
        ]
    ).lazy()
    high_expr, low_expr, close_expr = map(pl.col, _NAMES)
    name = "WILLR_2"
    expr = ti.willr(high_expr.alias("hh"), low_expr.alias("ll"), close_expr, 2, talib=False)
    reference = (100 * ((close_expr - low_expr.rolling_min(2)) / pl.col("width") - 1)).alias(name)
    oracle = _williams_projection(frame, reference, layout)
    query = _williams_projection(frame, expr, layout)
    assert query.collect_schema() == oracle.collect_schema()
    for engine in ("in-memory", "streaming"):
        result = query.collect(engine=engine)
        truth = oracle.collect(engine=engine)
        assert result.schema == truth.schema
        assert result.equals(truth)
        if layout == "group":
            assert result["g"].to_list() == [1, 0]
        if scale == 19 and pl.__version__ not in ("1.41.1", "2.1.0"):
            continue
        expected = None if scale == 19 and not POLARS_2 else Decimal(value)
        expected_values = (
            [[None, expected, expected]] * 2 if layout == "group" else ([None] * start + [expected] * (6 - start))
        )
        assert result[name].to_list() == expected_values


@pytest.mark.parametrize(
    "low,close,scale,operation", [(-128, "999.99", 35, "subtraction"), (-98, "-99", 36, "multiplication")]
)
def test_mixed_decimal_willr_matches_checked_arithmetic_error(low: int, close: str, scale: int, operation: str) -> None:
    decimal = pl.Decimal(38, scale)
    frame = (
        _prices([127] * 4, [low] * 4, [0] * 4, (pl.Int8,) * 3)
        .with_columns(
            pl.Series("close", [Decimal(close)] * 4, decimal),
            pl.Series("width", [None, *[127 - low] * 3], pl.Int16),
        )
        .lazy()
    )
    high_expr, low_expr, close_expr = map(pl.col, _NAMES)

    def query() -> pl.LazyFrame:
        return frame.select(ti.willr(high_expr.alias("hh"), low_expr.alias("ll"), close_expr, 2, talib=False))

    reference = frame.select((100 * ((close_expr - low_expr.rolling_min(2)) / pl.col("width") - 1)).alias("WILLR_2"))
    assert query().collect_schema() == reference.collect_schema() == pl.Schema({"WILLR_2": decimal})
    for engine in ("in-memory", "streaming"):
        try:
            truth = reference.collect(engine=engine)
        except pl.exceptions.ComputeError as oracle_error:
            assert operation == "subtraction" or pl.__version__ != "1.41.1"
            assert f"overflow in decimal {operation}" in str(oracle_error)
            with pytest.raises(pl.exceptions.ComputeError) as actual_error:
                query().collect(engine=engine)
            assert str(actual_error.value).splitlines()[0] == str(oracle_error).splitlines()[0]
        else:
            assert operation == "multiplication" and pl.__version__ != "2.1.0"
            actual = query().collect(engine=engine)
            assert actual.schema == truth.schema
            assert actual.equals(truth)
            if pl.__version__ == "1.41.1":
                assert actual["WILLR_2"].to_list() == [None] * 4


@pytest.mark.parametrize("low,high", [(0, 8), (-100, 100)])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_mixed_decimal_willr_retains_half_even_rounding_in_chunked_windows(low: int, high: int, offset: int) -> None:
    ratios = [Fraction(1, 8), Fraction(3, 8), Fraction(-1, 8), Fraction(-3, 8)] * 3
    # The second group moves from a narrow range to the wide range and back within one window partition.
    highs = [high, 8, high, 8, high, high, high, 8, high, 8, high, 8]
    lows = [low, 0, low, 0, low, low, low, 0, low, 0, low, 0]
    groups = [1, 0] * 6
    seen: dict[int, tuple[int, int]] = {}
    expected: list[Decimal | None] = []
    closes: list[Decimal] = []
    for group, peak, trough, ratio in zip(groups, highs, lows, ratios, strict=True):
        prior = seen.get(group)
        seen[group] = (peak, trough)
        if prior is None:
            closes.append(Decimal(0))
            expected.append(None)
            continue
        highest, lowest = max(peak, prior[0]), min(trough, prior[1])
        price = lowest + ratio * (highest - lowest)
        closes.append(Decimal(price.numerator) / Decimal(price.denominator))
        expected.append(Decimal(round(100 * ratio) - 100).quantize(Decimal("0.00")))
    frame = _prices(highs, lows, [0] * len(groups), (pl.Int8,) * 3).with_columns(
        pl.Series("g", groups), pl.Series("close", closes, pl.Decimal(20, 2))
    )
    frame = pl.concat([frame[:3], frame[3:5], frame[5:]], rechunk=False)
    close = pl.col("close").shift(0).alias("cc")
    expr = ti.willr(pl.col("high").alias("hh"), "low", close, 2, talib=False, offset=offset)
    query = frame.lazy().select(expr.over("g"))
    expected_output = [
        expected[index - 2 * offset] if 0 <= index - 2 * offset < len(expected) else None
        for index in range(len(expected))
    ]
    assert query.collect_schema() == pl.Schema({"WILLR_2": pl.Decimal(38, 2)})
    for engine in ("in-memory", "streaming"):
        result = query.collect(engine=engine)
        assert result.schema == pl.Schema({"WILLR_2": pl.Decimal(38, 2)})
        assert result["WILLR_2"].to_list() == expected_output


@pytest.mark.parametrize("count", range(4))
@pytest.mark.parametrize("layout", ["flat", "group"])
@pytest.mark.parametrize("family", ["regex", "selector", "positional", "computed"])
@pytest.mark.parametrize("position", range(3), ids=_NAMES)
def test_mixed_decimal_willr_preserves_selector_expansion(
    count: int, layout: Literal["flat", "group"], family: str, position: int
) -> None:
    decimal_input = pl.Decimal(20, 2)
    source_types = (pl.Int8, pl.Int8, decimal_input)
    values = (127, -128, Decimal("0.70"))
    selected_columns = [
        pl.Series(f"price_{index}", [value] * 4, dtype)
        for index, (value, dtype) in enumerate(
            ((values[position], source_types[position]), (0, pl.Int16), (0.0, pl.Float32))[:count]
        )
    ]
    frame = pl.DataFrame(
        [
            *(
                pl.Series(name, [value] * 4, dtype)
                for name, value, dtype in zip(_NAMES, values, source_types, strict=True)
            ),
            pl.Series("g", [1, 0] * 2),
            *selected_columns,
        ]
    ).lazy()
    selector = {
        "regex": pl.col("^price_.*$"),
        "selector": cs.starts_with("price_"),
        "positional": pl.nth(list(range(4, 4 + count))) if count else pl.col([]),
        "computed": cs.starts_with("price_") + pl.lit(0, pl.Int8),
    }[family]
    inputs: list[str | pl.Expr] = list(_NAMES)
    inputs[position] = selector
    if count > 1:
        message = "DataType expression are not allowed to expand to more than 1 expression"
        expanded = [tuple(inputs)]
        if position == 1:
            expanded.extend([(selector, selector, "close"), (selector,) * 3])
        for prices in expanded:
            query = _williams_projection(frame, ti.willr(*prices, 2, talib=False), layout)
            with pytest.raises(pl.exceptions.InvalidOperationError, match=message):
                query.collect_schema()
            for engine in ("in-memory", "streaming"):
                with pytest.raises(pl.exceptions.InvalidOperationError, match=message):
                    query.collect(engine=engine)
        return
    expr = ti.willr(*inputs, 2, talib=False)
    assert expr is not None
    value = Decimal("-50.00")
    if layout == "group":
        rows = [(1, [None, value]), (0, [None, value])] if count else [(1,), (0,)]
    else:
        rows = [(None,), (value,), (value,), (value,)] if count else []
    decimal = pl.Decimal(38, 2)
    for name, projection in (
        ("WILLR_2", expr),
        ("price_0" if position == 2 else "close", expr.name.keep()),
        ("out_WILLR_2", expr.name.prefix("out_")),
        ("renamed", expr.alias("renamed")),
    ):
        schema = {"g": pl.Int64} if layout == "group" else {}
        if count:
            schema[name] = pl.List(decimal) if layout == "group" else decimal
        query = _williams_projection(frame, projection, layout)
        assert query.collect_schema() == pl.Schema(schema)
        for engine in ("in-memory", "streaming"):
            result = query.collect(engine=engine)
            assert result.schema == pl.Schema(schema)
            assert result.rows() == rows


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Date,
        *[pl.Datetime(unit, zone) for unit, zone in product(("ms", "us", "ns"), (None, "UTC", "America/New_York"))],
    ],
)
@pytest.mark.parametrize("layout", ["flat", "window", "group"])
@pytest.mark.parametrize("empty", [False, True])
def test_mixed_decimal_willr_preserves_temporal_projections(
    dtype: pl.DataType, layout: Literal["flat", "window", "group"], empty: bool
) -> None:
    frame = pl.DataFrame({"g": [1, 0] * 2, "d": pl.Series([1, 2, 3, 4], dtype=pl.Date).cast(dtype)})
    if empty:
        frame = frame.clear()
    date = pl.col("d")

    def identity(series: pl.Series) -> pl.Series:
        assert series.dtype == dtype
        return series

    batch = date.map_batches(identity, return_dtype=dtype, is_elementwise=True)
    shifted = date + pl.duration(days=1)
    operands = [
        (date,) * 3,
        (date.alias("hh"), date.alias("ll"), date),
        (shifted,) * 3,
        (batch, batch, date),
        (pl.nth(1),) * 3,
        (pl.col("^d$"), date, date),
        (cs.by_name("d"), date, date),
    ]
    schema = pl.Schema(
        {"g": pl.Int64, "WILLR_2": pl.List(pl.Float64)} if layout == "group" else {"WILLR_2": pl.Float64}
    )
    values = {
        "flat": [(None,), (0.0,), (0.0,), (0.0,)],
        "window": [(None,), (None,), (0.0,), (0.0,)],
        "group": [(1, [None, 0.0]), (0, [None, 0.0])],
    }
    for prices in operands:
        for requested in (False,) if Imports["talib"] else (False, True):
            query = _williams_projection(frame.lazy(), ti.willr(*prices, 2, talib=requested), layout)
            assert query.collect_schema() == schema
            for engine in ("in-memory", "streaming"):
                result = query.collect(engine=engine)
                assert result.schema == schema
                assert result.rows() == ([] if empty else values[layout])


def _historical_willr_layout(high: pl.Expr, low: pl.Expr, close: pl.Expr, length: int) -> pl.Expr:
    """Build the pre-repair expression for same-runtime schema, geometry and error controls."""
    highest = high.rolling_max(window_size=length, min_samples=length)
    lowest = low.rolling_min(window_size=length, min_samples=length)
    old = (close - lowest) / (highest - lowest) - 1
    target = pl.dtype_of(old)
    allowed = ~declared_decimal_prices(high, low, close)
    high_low = allowed & integral_prices(high, low)
    close_low = allowed & integral_prices(close, low)
    high_close = allowed & integral_prices(high, close) & (integral_prices(low) | pl.dtype_of(low).matches(cs.float()))

    def difference(left: pl.Expr, right: pl.Expr, active: pl.Expr) -> pl.Expr:
        wide = movement_integer(left, active) - movement_integer(right, active)
        historical = pl.when(allowed).then(left - right).cast(target, strict=False)
        return movement_result(active, wide, historical)

    width = difference(highest, lowest, high_low)
    from_low = difference(close, lowest, close_low) / width - 1
    difference_high = movement_integer(close, high_close) - movement_integer(highest, high_close)
    from_high = (
        pl.when((difference_high == 0) & (width != 0))
        .then(0)
        .otherwise(difference_high.cast(target, strict=False) / width)
    )
    ordinary = (
        pl.when(high_close & finite_observation(lowest) & finite_observation(width)).then(from_high).otherwise(from_low)
    )
    return (100 * movement_result(high_low | close_low | high_close, ordinary, old)).alias(f"WILLR_{length}")


def _compare_serial_willr_streaming(historical: pl.LazyFrame, public: pl.LazyFrame) -> None:
    """Compare the first streaming fault on native graphs with independently invalid siblings."""
    program = textwrap.dedent("""
        import sys
        from io import BytesIO

        import polars as pl

        assert pl.thread_pool_size() == 1
        def terminal():
            length = int.from_bytes(sys.stdin.buffer.read(8), "big")
            payload = sys.stdin.buffer.read(length)
            query = pl.LazyFrame.deserialize(BytesIO(payload))
            try:
                result = query.collect(engine="streaming")
            except pl.exceptions.PolarsError as error:
                return type(error), str(error).splitlines()[0]
            return result.schema, result.rows()

        reference, actual = terminal(), terminal()
        assert reference == actual, (reference, actual)
    """)
    payloads = (historical.serialize(), public.serialize())
    data = b"".join(len(payload).to_bytes(8, "big") + payload for payload in payloads)
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "POLARS_MAX_THREADS": "1"},
        input=data,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode()


def _match_untouched_willr(
    frame: pl.LazyFrame,
    high: pl.Expr,
    low: pl.Expr,
    close: pl.Expr,
    layout: Literal["flat", "window", "group"],
    *,
    prime: bool = False,
    competing_stream_errors: bool = False,
) -> None:
    """Match the same-engine historical schema, first diagnostic, physical values and null children."""

    def plan(historical: bool) -> pl.LazyFrame:
        expr = (
            _historical_willr_layout(high, low, close, 2) if historical else ti.willr(high, low, close, 2, talib=False)
        )
        return _williams_projection(frame, expr, layout)

    for phase in ("schema", "in-memory", "streaming"):
        if (
            competing_stream_errors
            and phase == "streaming"
            and layout == "flat"
            and POLARS_MAJOR_MINOR == (2, 2)
            and pl.thread_pool_size() > 1
        ):
            # On 2.2 either invalid sibling can finish first in the flat streaming plan.
            _compare_serial_willr_streaming(plan(True), plan(False))
            continue

        def terminal(historical: bool) -> pl.Schema | pl.DataFrame:
            query = plan(historical)
            if phase == "schema":
                return query.collect_schema()
            if prime:
                query.collect_schema()
            return query.collect(engine=phase)

        try:
            expected = terminal(True)
        except pl.exceptions.PolarsError as error:
            with pytest.raises(type(error)) as diagnostic:
                terminal(False)
            assert type(diagnostic.value) is type(error)
            # Internal physical column numbers differ between separately built plans.
            pattern = r"(_POLARS_TMP_(?:PHYS_)?)\d+"
            actual_message = re.sub(pattern, r"\1N", str(diagnostic.value).splitlines()[0])
            reference_message = re.sub(pattern, r"\1N", str(error).splitlines()[0])
            assert actual_message == reference_message
        else:
            actual = terminal(False)
            if isinstance(expected, pl.DataFrame):
                assert isinstance(actual, pl.DataFrame)
                assert actual.schema == expected.schema
                assert repr(actual.rows()) == repr(expected.rows())
            else:
                assert actual == expected


@pytest.mark.parametrize("invalid_price", ["high", "close"])
def test_willr_competing_unknown_and_temporal_operands_preserve_first_error(invalid_price: str) -> None:
    frame = pl.LazyFrame(schema={"high": pl.Int8, "low": pl.Date, "close": pl.Decimal(20, 2), "binary": pl.Binary})
    unknown = pl.col("binary") * 1
    high = unknown if invalid_price == "high" else pl.col("high")
    close = unknown if invalid_price == "close" else pl.col("close")
    _match_untouched_willr(frame, high, pl.col("low"), close, "flat")


@pytest.mark.parametrize("layout", ["group", "window"])
@pytest.mark.parametrize("prime", [False, True])
@pytest.mark.parametrize(
    ("prices", "close_kind", "computed"),
    [
        ("large-high", "struct", "low"),
        ("large-low", "struct", "low"),
        ("large-high", "struct", "high"),
        ("large-high", "decimal-array", "low"),
        ("large-high", "numeric", "close"),
        ("inverted", "list", "low"),
        ("inverted", "numeric", "low"),
        ("small", "array", "high"),
        ("small", "list", "close"),
        ("bool-low", "array", "high"),
        ("bool-high", "list", "low"),
    ],
)
def test_willr_excluded_width_keeps_grouped_arithmetic(
    prices: str,
    close_kind: str,
    computed: str,
    prime: bool,
    layout: Literal["group", "window"],
) -> None:
    if prices == "bool-low":
        high = pl.Series("high", [8, 6] * 4, pl.Int8)
        low = pl.Series("low", [True, False] * 4, pl.Boolean)
    elif prices == "bool-high":
        high = pl.Series("high", [True, False] * 4, pl.Boolean)
        low = pl.Series("low", [1, 2] * 4, pl.UInt8)
    elif prices == "large-low":
        high = pl.Series("high", [8, 6] * 4, pl.UInt8)
        low = pl.Series("low", [2**127 + 8, 2**127 + 6] * 4, pl.UInt128)
    elif prices == "large-high":
        high = pl.Series("high", [2**127 + 10, 2**127 + 20] * 4, pl.UInt128)
        low = pl.Series("low", [1, 2] * 4, pl.UInt64)
    else:
        high = pl.Series("high", ([1, 2] if prices == "inverted" else [10, 20]) * 4, pl.UInt128)
        low = pl.Series("low", ([10, 20] if prices == "inverted" else [1, 2]) * 4, pl.UInt128)
    if close_kind == "struct":
        close = pl.Series("close", [{"a": 1.0}] * 8, pl.Struct({"a": pl.Float32}))
    elif close_kind == "decimal-array":
        close = pl.Series("close", [[Decimal("1.50"), None]] * 8, pl.Array(pl.Decimal(20, 2), 2))
    elif close_kind == "list":
        close = pl.Series("close", [[1.0, 2.0]] * 8, pl.List(pl.Float32))
    elif close_kind == "array":
        close = pl.Series("close", [[1.0, 2.0]] * 8, pl.Array(pl.Float32, 2))
    else:
        close = pl.Series("close", [1.0, 2.0] * 4, pl.Float64)
    frame = pl.DataFrame([pl.Series("g", [0] * 4 + [1] * 4), high, low, close]).lazy()
    args = [pl.col(name).shift(0) if name == computed else pl.col(name) for name in ("high", "low", "close")]
    _match_untouched_willr(frame, args[0], args[1], args[2], layout, prime=prime)


@pytest.mark.parametrize("layout", ["group", "window"])
@pytest.mark.parametrize("extremum", ["high", "low"])
@pytest.mark.parametrize("container", ["array", "list"])
@pytest.mark.parametrize("prime", [False, True])
def test_willr_reduced_extrema_preserve_first_nested_diagnostic(
    layout: Literal["group", "window"], extremum: str, container: str, prime: bool
) -> None:
    close = (
        pl.Series("close", [[[1.37, None], [-0.0, 5.7]]] * 8, pl.Array(pl.Float32, (2, 2)))
        if container == "array"
        else pl.Series("close", [[1.37, None, -0.0]] * 8, pl.List(pl.Float32))
    )
    frame = pl.DataFrame(
        [
            pl.Series("g", [0, 1] * 4),
            pl.Series("high", [8.0] * 8, pl.Float32),
            pl.Series("low", [2.0] * 8, pl.Float32),
            close,
        ]
    ).lazy()
    high, low = pl.col("high"), pl.col("low")
    if extremum == "high":
        high = high.max()
    else:
        low = low.min()
    _match_untouched_willr(frame, high, low, pl.col("close"), layout, prime=prime)


@pytest.mark.parametrize("extremum", ["high", "low"])
@pytest.mark.parametrize("case", ["null", "sparse", "reduced", "singleton"])
def test_willr_integral_extrema_preserve_null_container_rows(extremum: str, case: str) -> None:
    samples: list[int | None] = [7, 5] * 4
    if case == "null":
        samples = [None] * 8
    elif case == "sparse":
        samples = [2, None, 1, None] * 2
    frame = pl.DataFrame(
        [
            pl.Series("high", samples if extremum == "high" else [8, 6] * 4, pl.Int8),
            pl.Series("low", samples if extremum == "low" else [3, 1] * 4, pl.Int8),
            pl.Series("close", [[[1.25, None], [-0.0, 5.0]]] * 8, pl.Array(pl.Float32, (2, 2))),
        ]
    ).lazy()
    price = pl.col(extremum)
    if case == "reduced":
        price = price.first()
    elif case == "singleton":
        price = price.map_batches(lambda values: values.head(1), return_dtype=pl.Int8)
    else:
        price = price.shift(0)
    high = price if extremum == "high" else pl.col("high")
    low = price if extremum == "low" else pl.col("low")
    _match_untouched_willr(frame, high, low, pl.col("close"), "flat")
    if pl.__version__ == "2.1.0":
        result = frame.select(ti.willr(high, low, "close", 2, talib=False)).collect(engine="in-memory")
        assert result.shape == (8, 1)
        assert result.to_series().null_count() == 8


@pytest.mark.parametrize("extremum", ["high", "low"])
@pytest.mark.parametrize("kind", ["decimal-array", "list", "struct"])
@pytest.mark.parametrize("layout", ["flat", "group", "window"])
def test_willr_integral_extrema_preserve_nested_first_error(
    extremum: str, kind: str, layout: Literal["flat", "group", "window"]
) -> None:
    if kind == "decimal-array":
        close = pl.Series("close", [[Decimal("2.75"), None]] * 8, pl.Array(pl.Decimal(20, 2), 2))
    elif kind == "list":
        close = pl.Series("close", [[-1, None, 3]] * 8, pl.List(pl.Int8))
    else:
        close = pl.Series(
            "close", [{"a": -3, "b": Decimal("2.75")}] * 8, pl.Struct({"a": pl.Int8, "b": pl.Decimal(20, 2)})
        )
    frame = pl.DataFrame(
        [
            pl.Series("g", [0, 1] * 4),
            pl.Series("high", [6, 9] * 4, pl.Int8),
            pl.Series("low", [3, 1] * 4, pl.Int8),
            close,
        ]
    ).lazy()
    high, low = pl.col("high"), pl.col("low")
    if extremum == "high":
        high = high.max()
    else:
        low = low.min()
    _match_untouched_willr(frame, high, low, pl.col("close"), layout, prime=True)


@pytest.mark.parametrize("dtype", [pl.Int8, pl.UInt64])
def test_willr_computed_low_keeps_positive_zero_at_inverted_upper_endpoint(dtype: type[pl.DataType]) -> None:
    frame = pl.DataFrame(
        [pl.Series(name, [value] * 4, dtype) for name, value in (("high", 2), ("low", 6), ("close", 2))]
    ).lazy()
    for engine in ("in-memory", "streaming"):
        result = frame.select(ti.willr("high", pl.col("low").cast(dtype), "close", 2, talib=False)).collect(
            engine=engine
        )
        assert [None if value is None else value.hex() for value in result.to_series()] == [None] + ["0x0.0p+0"] * 3


def test_willr_computed_extremum_preserves_wide_unsigned_lower_ratio() -> None:
    frame = pl.DataFrame(
        [
            pl.Series("high", [2**127 + 3, 7, 2**128 - 1, 4] * 2, pl.UInt128),
            pl.Series("low", [2**63, 2, 2**64 - 1, 4] * 2, pl.UInt64),
            pl.Series("close", [3, 3, None, 3] * 2, pl.Int8),
        ]
    ).lazy()
    _match_untouched_willr(frame, pl.col("high").shift(0), pl.col("low"), pl.col("close"), "flat")


@pytest.mark.parametrize("extremum", ["high", "low"])
@pytest.mark.parametrize("prime", [False, True])
def test_willr_length_changing_extremum_preserves_first_shape_error(extremum: str, prime: bool) -> None:
    frame = pl.DataFrame(
        [
            pl.Series("high", [9] * 8, pl.Int8),
            pl.Series("low", [3] * 8, pl.UInt16),
            pl.Series("close", [4] * 8, pl.Int64),
        ]
    ).lazy()
    high, low = pl.col("high"), pl.col("low")
    if extremum == "high":
        high = high.map_batches(lambda values: values.head(2), return_dtype=pl.Int8)
    else:
        low = low.map_batches(lambda values: values.head(2), return_dtype=pl.UInt16)
    _match_untouched_willr(frame, high, low, pl.col("close"), "flat", prime=prime)


@pytest.mark.parametrize("layout", ["group", "window"])
@pytest.mark.parametrize("extremum", ["high", "low"])
def test_willr_grouped_singleton_batch_preserves_numeric_output(
    layout: Literal["group", "window"], extremum: str
) -> None:
    # A singleton Series still has vector semantics when the caller omits returns_scalar.
    frame = pl.DataFrame(
        [
            pl.Series("g", [0, 1] * 4),
            pl.Series("high", [8.0, 6.0, 10.0, 7.0] * 2, pl.Float32),
            pl.Series("low", [2.0, 1.0, -1.0, 3.0] * 2, pl.Float32),
            pl.Series("close", [4.0, 4.0, None, 4.0] * 2, pl.Float64),
        ]
    ).lazy()
    high, low = pl.col("high"), pl.col("low")
    singleton = pl.col(extremum).map_batches(lambda values: values.head(1), return_dtype=pl.Float32)
    _match_untouched_willr(
        frame,
        singleton if extremum == "high" else high,
        singleton if extremum == "low" else low,
        pl.col("close"),
        layout,
    )


@pytest.mark.parametrize("layout", ["flat", "group", "window"])
@pytest.mark.parametrize("compound", [False, True], ids=["batch-high", "compound-close"])
def test_mixed_decimal_willr_preserves_repaired_division_at_materialization(
    layout: Literal["flat", "group", "window"], compound: bool
) -> None:
    high_value, low_value = 127, -128
    close_type = pl.Decimal(38, 0 if compound else 35)
    value = Decimal(0) if compound else Decimal("871.99")
    frame = pl.DataFrame(
        [
            pl.Series("g", [0, 1] * 3),
            pl.Series("high", [high_value] * 6, pl.Int8),
            pl.Series("low", [low_value] * 6, pl.Int8),
            pl.Series("close", [value] * 6, close_type),
            pl.Series("exact", [high_value - low_value] * 6, pl.Int16),
        ]
    ).lazy()
    high, low, close = map(pl.col, _NAMES)
    if compound:
        close = close / 2.0
    else:
        high = high.map_batches(lambda values: values, return_dtype=pl.Int8, is_elementwise=True)
    if frame.select(close).collect_schema().dtypes()[0].is_decimal():
        floor = low.rolling_min(2)
        expected = (100 * ((close - floor) / pl.col("exact") - 1)).alias("WILLR_2")
        reference = _williams_projection(frame, expected, layout)
        public = _williams_projection(frame, ti.willr(high, low, close, 2, talib=False), layout)
        assert public.collect_schema() == reference.collect_schema()
        for engine in ("in-memory", "streaming"):
            actual, wanted = public.collect(engine=engine), reference.collect(engine=engine)
            assert actual.schema == wanted.schema
            assert actual.equals(wanted)
    else:
        _match_untouched_willr(frame, high, low, close, layout)


@pytest.mark.parametrize("layout", ["flat", "group", "window"])
@pytest.mark.parametrize("nested", [False, True])
def test_willr_preserves_decimal_array_type_with_computed_extrema(
    layout: Literal["flat", "group", "window"], nested: bool
) -> None:
    values = [Decimal("1.25"), None]
    close = (
        pl.Series("close", [[values, values]] * 8, pl.Array(pl.Decimal(20, 2), (2, 2)))
        if nested
        else pl.Series("close", [values] * 8, pl.Array(pl.Decimal(20, 2), 2))
    )
    frame = pl.DataFrame(
        [pl.Series("high", [8] * 8, pl.Int8), pl.Series("low", [2] * 8, pl.Int8), close, pl.Series("g", [0, 1] * 4)]
    ).lazy()
    _match_untouched_willr(
        frame, pl.col("high").shift(0), pl.col("low"), pl.col("close"), layout, competing_stream_errors=True
    )
    _match_untouched_willr(
        frame, pl.col("^high$"), pl.col("low"), pl.col("close"), layout, competing_stream_errors=True
    )


@pytest.mark.parametrize("layout", ["flat", "group", "window"])
@pytest.mark.parametrize("close_type", [pl.Float16, pl.Float32, pl.Decimal(20, 2)])
def test_willr_preserves_declared_and_physical_types_for_delayed_decimal_extrema(
    layout: Literal["flat", "group", "window"], close_type: pl.DataType
) -> None:
    close = Decimal("1.25") if isinstance(close_type, pl.Decimal) else 1.25
    frame = pl.DataFrame(
        [
            pl.Series("g", [0, 1] * 4),
            pl.Series("high", [Decimal("8.00")] * 8, pl.Decimal(20, 2)),
            pl.Series("low", [2] * 8, pl.Int8),
            pl.Series("close", [close, close, None, close] * 2, close_type),
        ]
    ).lazy()
    _match_untouched_willr(frame, pl.col("high") / 2.0, pl.col("low"), pl.col("close"), layout)


@pytest.mark.parametrize("layout", ["flat", "group", "window"])
@pytest.mark.parametrize("close_type", [pl.Float32, pl.Int8])
def test_willr_preserves_multifield_struct_low_first_error(
    layout: Literal["flat", "group", "window"], close_type: pl.DataType
) -> None:
    frame = pl.DataFrame(
        [
            pl.Series("g", [0, 1] * 4),
            pl.Series("high", [8] * 8, pl.Int8),
            pl.Series("low", [{"a": 2.0, "b": 3}] * 8, pl.Struct({"a": pl.Float32, "b": pl.Int8})),
            pl.Series("close", [4] * 8, close_type),
        ]
    ).lazy()
    _match_untouched_willr(frame, pl.col("high").shift(0), pl.col("low"), pl.col("close"), layout)


@pytest.mark.parametrize("high_type,low_type", [(pl.Float32, pl.Int8), (pl.Int64, pl.UInt64), (pl.UInt64, pl.Int8)])
@pytest.mark.parametrize("scale", [36, 37])
@pytest.mark.parametrize("layout", ["flat", "window", "group"])
def test_mixed_decimal_willr_keeps_high_scale_real_division(
    high_type: pl.DataType, low_type: pl.DataType, scale: int, layout: Literal["flat", "window", "group"]
) -> None:
    frame = pl.DataFrame(
        [
            pl.Series("high", [100] * 8, high_type),
            pl.Series("low", [0] * 8, low_type),
            pl.Series("close", [Decimal(".70"), Decimal("0"), None, Decimal("-.50")] * 2, pl.Decimal(38, scale)),
            pl.Series("g", [1, 0] * 4),
        ]
    ).lazy()
    high, low, close = map(pl.col, _NAMES)
    _match_untouched_willr(frame, high, low, close, layout)
    _match_untouched_willr(frame, high.alias("hh"), low.alias("ll"), close.alias("cc"), layout)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Array(pl.Float16, (2, 2)),
        pl.Array(pl.Float32, (2, 2)),
        pl.Array(pl.Float32, (1, 2, 2)),
        pl.Struct({"a": pl.Float32, "b": pl.Float32}),
        pl.Struct({"a": pl.Float32, "b": pl.Float64}),
    ],
)
def test_mixed_decimal_willr_preserves_narrow_nested_children(dtype: pl.DataType) -> None:
    if isinstance(dtype, pl.Array):
        tile = [[-0.0, 1.3], [None, 5.7]]
        value = [tile] if len(dtype.shape) == 3 else tile
    else:
        value = {"a": 1.3, "b": -0.0}
    frame = pl.DataFrame(
        [
            pl.Series("high", [8] * 8, pl.Float32),
            pl.Series("low", [2] * 8, pl.Float32),
            pl.Series("close", [value, value, None, value] * 2, dtype),
        ]
    ).lazy()
    high, low, close = map(pl.col, _NAMES)
    for prices in [
        (high.shift(0), low, close),
        (high, low.shift(0), close),
        (high.shift(0), low.shift(0), close.shift(0)),
    ]:
        _match_untouched_willr(frame, *prices, "flat")


@pytest.mark.parametrize("low_type", [pl.Int8, pl.UInt128])
def test_mixed_decimal_willr_preserves_float_first_struct_with_decimal_child(low_type: pl.DataType) -> None:
    frame = pl.DataFrame(
        [
            pl.Series("high", [8] * 8, pl.Int8),
            pl.Series("low", [2] * 8, low_type),
            pl.Series(
                "close",
                [{"a": 1.37, "b": Decimal(".1234")}, None] * 4,
                pl.Struct({"a": pl.Float32, "b": pl.Decimal(30, 4)}),
            ),
        ]
    ).lazy()
    high, low, close = map(pl.col, _NAMES)
    for prices in [
        (high.shift(0), low, close),
        (high, low.shift(0), close),
        (high.shift(0), low.shift(0), close.shift(0)),
    ]:
        _match_untouched_willr(frame, *prices, "flat", competing_stream_errors=(low_type == pl.Int8))


@pytest.mark.parametrize("low_type", [pl.Int8, pl.UInt128])
@pytest.mark.parametrize("computed", ["high", "low"])
def test_mixed_decimal_willr_preserves_struct_decimal_planning_error(low_type: pl.DataType, computed: str) -> None:
    dtype = pl.Struct({"a": pl.Decimal(20, 2), "b": pl.Int8})
    frame = pl.DataFrame(
        [
            pl.Series("high", [8] * 4, pl.Int8),
            pl.Series("low", [2] * 4, low_type),
            pl.Series("close", [{"a": Decimal(".70"), "b": 2}, None] * 2, dtype),
        ]
    ).lazy()
    high, low, close = map(pl.col, _NAMES)
    if computed == "high":
        high = high.shift(0)
    else:
        low = low.shift(0)
    _match_untouched_willr(frame, high, low, close, "flat")


def _nested_willr_result(
    frame: pl.LazyFrame,
    layout: Literal["flat", "window", "group"],
    engine: Literal["in-memory", "streaming"],
    *,
    prime: bool,
) -> tuple[pl.Schema, pl.DataFrame | tuple[type[pl.exceptions.PolarsError], str]]:
    """Compare the original terminal's phase, first diagnostic or complete physical output."""

    def projection(historical: bool) -> pl.LazyFrame:
        high, low, close = pl.col("high").alias("hh"), pl.col("low").alias("ll"), pl.col("close")
        expr = (
            _historical_willr_layout(high, low, close, 2) if historical else ti.willr(high, low, close, 2, talib=False)
        )
        return _williams_projection(frame, expr, layout)

    # The schema observation must never prime a query designated for direct collection.
    schema = projection(True).collect_schema()
    assert projection(False).collect_schema() == schema
    reference, query = projection(True), projection(False)
    if prime:
        assert reference.collect_schema() == query.collect_schema() == schema
    try:
        expected = reference.collect(engine=engine)
    except pl.exceptions.PolarsError as error:
        with pytest.raises(type(error)) as diagnostic:
            query.collect(engine=engine)
        first_line = str(error).splitlines()[0]
        assert type(diagnostic.value) is type(error)
        assert str(diagnostic.value).splitlines()[0] == first_line
        return schema, (type(error), first_line)

    result = query.collect(engine=engine)
    assert result.schema == expected.schema
    assert result.equals(expected)
    return schema, result


@pytest.mark.parametrize("array", [False, True])
def test_mixed_decimal_willr_preserves_nested_outer_nulls_and_children(array: bool) -> None:
    input_dtype = pl.Array(pl.Int8, 2) if array else pl.List(pl.Int8)
    output_dtype = pl.Array(pl.Float64, 2) if array else pl.List(pl.Float64)
    # Keep nested streaming morsels wider than one row even on high-worker hosts.
    repeats = max(32, pl.thread_pool_size())
    frame = pl.DataFrame(
        [
            pl.Series("g", [1, 0] * (2 * repeats)),
            pl.Series("high", [8] * (4 * repeats), pl.Int8),
            pl.Series("low", [2, 3, 4, 5] * repeats, pl.UInt128),
            pl.Series("close", [[1, 2], [2, 3], None, [4, None]] * repeats, input_dtype),
        ]
    ).lazy()
    if array:
        message = (
            'casting from Int128 to FixedSizeList(Field { name: "item", dtype: Float64, '
            "is_nullable: true, metadata: None }, 2) not supported"
        )
    else:
        message = (
            "casting from Int128 to list type is not supported"
            if POLARS_2
            else "cannot cast List type (inner: 'Float64', to: 'Float64')"
        )
    column = "WILLR_2"
    for layout in ("flat", "window", "group"):
        schema = pl.Schema(
            {"g": pl.Int64, column: pl.List(output_dtype)} if layout == "group" else {column: output_dtype}
        )
        for engine, prime in product(("in-memory", "streaming"), (False, True)):
            planned, result = _nested_willr_result(frame, layout, engine, prime=prime)
            assert planned == schema
            if pl.__version__ in ("1.41.1", "2.1.0"):
                if pl.__version__ == "1.41.1" or layout != "flat":
                    assert result == (pl.exceptions.InvalidOperationError, message)
                else:
                    assert isinstance(result, pl.DataFrame)
            if isinstance(result, pl.DataFrame) and layout == "flat":
                assert result.schema == schema
                assert result[column].is_null().to_list() == [False, False, True, False] * repeats
                assert result[column].to_list() == [
                    [None, None],
                    [-100.0, -83.33333333333334],
                    None,
                    [-100.0, None],
                    *(
                        [[-116.66666666666667, -100.0], [-100.0, -83.33333333333334], None, [-100.0, None]]
                        * (repeats - 1)
                    ),
                ]


@pytest.mark.parametrize("shape", ["struct", "array-2d"])
def test_mixed_decimal_willr_preserves_struct_and_multidimensional_array(shape: str) -> None:
    children = [(None, None), (1, None), None, (4, 0), (0, 0), (3, 4)]
    expected_children = [(None, None), (None, None), None, (math.inf, -math.inf), (-300.0, -300.0), (0.0, 100.0)]
    if shape == "struct":
        dtype = pl.Struct({"a": pl.Int8, "b": pl.Int16})
        result_dtype = pl.Struct({"a": pl.Float64, "b": pl.Float64})
        rows = [None if row is None else dict(zip(("a", "b"), row, strict=True)) for row in children]
        expected = [None if row is None else dict(zip(("a", "b"), row, strict=True)) for row in expected_children]
        errors = {
            "1.41.1": (pl.exceptions.InvalidOperationError, "must specify one field in the struct"),
            "1.44.1": (pl.exceptions.DuplicateError, "multiple fields with name 'a' found"),
            "1.44.2": (pl.exceptions.DuplicateError, "multiple fields with name 'a' found"),
        }
    else:
        dtype = pl.Array(pl.Int8, (2, 2))
        result_dtype = pl.Array(pl.Float64, (2, 2))
        rows = [None if row is None else [list(row), list(row)] for row in children]
        expected = [None if row is None else [list(row), list(row)] for row in expected_children]
        errors = {
            "1.41.1": (
                pl.exceptions.InvalidOperationError,
                'casting from Int128 to FixedSizeList(Field { name: "item", dtype: FixedSizeList(Field { '
                'name: "item", dtype: Float64, is_nullable: true, metadata: None }, 2), '
                "is_nullable: true, metadata: None }, 2) not supported",
            )
        }
    repeats = max(22, pl.thread_pool_size())
    frame = pl.DataFrame(
        [
            pl.Series("high", [4, None, 3, 3, 2, 3] * repeats, pl.Int8),
            pl.Series("low", [4, 4, 3, 3, 2, 3] * repeats, pl.UInt128),
            pl.Series("close", rows * repeats, dtype),
        ]
    ).lazy()
    for engine, prime in product(("in-memory", "streaming"), (False, True)):
        schema, result = _nested_willr_result(frame, "flat", engine, prime=prime)
        anchor = errors.get(pl.__version__)
        if anchor is not None:
            assert schema == pl.Schema({"WILLR_2": pl.Float64 if shape == "struct" else result_dtype})
            assert result == anchor
        if pl.__version__ == "2.1.0":
            assert isinstance(result, pl.DataFrame)
        if isinstance(result, pl.DataFrame):
            assert schema == result.schema == pl.Schema({"WILLR_2": result_dtype})
            assert result["WILLR_2"].is_null().to_list() == [False, False, True, False, False, False] * repeats
            assert result["WILLR_2"].to_list() == expected * repeats


def test_mixed_decimal_willr_keeps_the_first_competing_nested_extrema_error() -> None:
    frame = pl.DataFrame({"price": [[1, 2], [2, 3], [3, 4], [4, 5]]}, schema={"price": pl.List(pl.Int8)}).lazy()
    isolated = frame.with_columns(
        pl.Series("high_num", [4.0, 5.0, 6.0, 7.0], dtype=pl.Float64),
        pl.Series("low_num", [0.0, 1.0, 2.0, 3.0], dtype=pl.Float64),
        pl.Series("close_num", [2.0, 3.0, 4.0, 5.0], dtype=pl.Float64),
    )
    price = pl.col("price")
    high_error = "rolling_max operation not supported for dtype `list[i8]`"
    low_error = "rolling_min operation not supported for dtype `list[i8]`"

    def projection(source: pl.LazyFrame, operands: tuple[pl.Expr, pl.Expr, pl.Expr]) -> pl.LazyFrame:
        return source.select(ti.willr(*operands, 2, talib=False))

    cases = (
        ("combined", frame, (price.alias("hh"), price.alias("ll"), price), low_error),
        ("high-only", isolated, (price.alias("hh"), pl.col("low_num").alias("ll"), pl.col("close_num")), high_error),
        ("low-only", isolated, (pl.col("high_num").alias("hh"), price.alias("ll"), pl.col("close_num")), low_error),
    )
    for case, source, operands, expected in cases:
        assert projection(source, operands).collect_schema() == pl.Schema({"WILLR_2": pl.List(pl.Float64)})
        for engine in ("in-memory", "streaming"):
            query = projection(source, operands)
            with pytest.raises(pl.exceptions.InvalidOperationError) as diagnostic:
                query.collect(engine=engine)
            assert type(diagnostic.value) is pl.exceptions.InvalidOperationError
            header = str(diagnostic.value).splitlines()
            assert header
            # Polars 2.2 streaming can schedule either competing extrema leg first.
            if case == "combined" and pl.__version__ == "2.2.0" and engine == "streaming":
                assert header[0] in (high_error, low_error)
            else:
                assert header[0] == expected


@pytest.mark.parametrize("domain", ["date", "duration", "binary", "object-low", "object-close"])
@pytest.mark.parametrize("terminal", ["schema", "in-memory", "streaming"])
def test_mixed_decimal_willr_keeps_first_invalid_price_diagnostic(domain: str, terminal: str) -> None:
    frame = pl.LazyFrame(schema={"high": pl.Int8, "low": pl.Int8, "close": pl.Decimal(20, 2), "obj": pl.Object})
    high, low, close = map(pl.col, _NAMES)
    error: type[pl.exceptions.PolarsError] = pl.exceptions.SchemaError
    if domain == "object-close":
        close, message = pl.col("obj"), "failed to determine supertype of object and i8"
    elif domain == "object-low":
        low, message = pl.col("obj"), "failed to determine supertype of decimal[20,2] and object"
    elif domain == "binary":
        low, message = low.cast(pl.String).cast(pl.Binary), "failed to determine supertype of decimal[20,2] and binary"
    else:
        error = pl.exceptions.InvalidOperationError
        low = low.cast(pl.Int32).cast(pl.Date) if domain == "date" else low.cast(pl.Int64).cast(pl.Duration("ms"))
        message = f"- not allowed on decimal[20,2] and {'date' if domain == 'date' else 'duration[ms]'}"
    query = frame.select(ti.willr(high.alias("hh"), low.alias("ll"), close, 2, talib=False))
    with pytest.raises(error) as diagnostic:
        if terminal == "schema":
            query.collect_schema()
        else:
            query.collect(engine=terminal)
    assert str(diagnostic.value).splitlines()[0] == message


def test_mixed_decimal_willr_keeps_delayed_decimal_schema_and_float_materialization() -> None:
    frame = (
        _prices([8] * 4, [2] * 4, [0] * 4, (pl.Int8,) * 3)
        .with_columns(pl.Series("close", [Decimal("0.70")] * 4, pl.Decimal(38, 37)))
        .lazy()
    )
    high, low, close = map(pl.col, _NAMES)
    close /= 2.0
    result = frame.select(ti.willr(high.alias("hh"), low.alias("ll"), close, 2, talib=False))
    expected = frame.select(
        (100 * ((close - low.rolling_min(2)) / (high.rolling_max(2) - low.rolling_min(2)) - 1)).alias("WILLR_2")
    )
    assert result.collect_schema() == expected.collect_schema()
    if frame.select(close).collect_schema()["close"].is_decimal():
        assert result.collect_schema()["WILLR_2"] == pl.Decimal(38, 37)
    for engine in ("in-memory", "streaming"):
        actual = result.collect(engine=engine)
        assert actual.schema == pl.Schema({"WILLR_2": pl.Float64})
        assert actual.equals(expected.collect(engine=engine))


def test_mixed_decimal_willr_keeps_delayed_decimal_extrema_with_integer_close() -> None:
    dtype = pl.Decimal(38, 37)
    frame = pl.DataFrame(
        [
            pl.Series("high", [Decimal(value) for value in ("2.1", "2", "3", "1", "2", "3")], dtype),
            pl.Series("low", [Decimal(value) for value in ("0.1", "1", "0", "1", "2", "1")], dtype),
            pl.Series("close", [1, 2, 3, 4, 5, 6], pl.Int8),
        ]
    ).lazy()
    high, low, close = map(pl.col, _NAMES)
    high, low = high / 2.0, low / 2.0
    highest, lowest = high.rolling_max(2), low.rolling_min(2)
    formula = (100 * ((close - lowest) / (highest - lowest) - 1)).alias("WILLR_2")
    expected = frame.select(formula)
    query = frame.select(ti.willr(high, low, close, 2, talib=False))
    assert query.collect_schema() == expected.collect_schema()
    if pl.__version__ in ("1.41.1", "2.1.0"):
        assert query.collect_schema()["WILLR_2"] == (pl.Float64 if POLARS_2 else dtype)
    for engine in ("in-memory", "streaming"):
        actual = query.collect(engine=engine)
        assert actual.schema == pl.Schema({"WILLR_2": pl.Float64})
        assert actual.equals(expected.collect(engine=engine))
        assert actual["WILLR_2"][1].hex() == (95.0).hex()


@pytest.mark.parametrize("shape", ["singleton", "short", "reduced", "typed-literal"])
def test_mixed_decimal_willr_preserves_scalar_geometry(shape: str) -> None:
    decimal = pl.Decimal(20, 2)
    opening = Decimal("0.70")
    rows = 1 if shape in ("singleton", "short") else 3
    frame = _prices([127] * rows, [-128] * rows, [0] * rows, (pl.Int8,) * 3).with_columns(
        pl.Series("close", [opening] * rows, decimal)
    )
    high, low, close = map(pl.col, _NAMES)
    if shape == "reduced":
        high, low, close = high.max(), low.min(), close.first()
    elif shape == "typed-literal":
        high, low, close = pl.lit(127, pl.Int8), pl.lit(-128, pl.Int8), pl.lit(opening, decimal)
    length = 2 if shape == "short" else 1
    name = f"WILLR_{length}"
    schema = pl.Schema({name: pl.Decimal(38, 2)})
    for engine, prime in product(("in-memory", "streaming"), (False, True)):
        reference = frame.lazy().select(_historical_willr_layout(high, low, close, length))
        query = frame.lazy().select(ti.willr(high, low, close, length, talib=False))
        if prime:
            assert reference.collect_schema() == query.collect_schema() == schema
        original = reference.collect(engine=engine)
        result = query.collect(engine=engine)
        assert result.schema == original.schema == schema
        assert result.shape == original.shape
        if pl.__version__ in ("1.41.1", "1.41.2", "2.1.0"):
            # On these two 1.x runtimes schema planning broadcasts the streaming scalar.
            broadcast = pl.__version__ != "2.1.0" and engine == "streaming" and prime
            assert result.height == (rows if broadcast else 1)
        # Only geometry comes from the parent. Its historically wrapped denominator is incorrect.
        assert result[name].to_list() == [None if length == 2 else Decimal("-50.00")] * result.height


def test_mixed_decimal_willr_preserves_zero_width_diagnostic() -> None:
    frame = (
        _prices([8] * 4, [8] * 4, [0] * 4, (pl.Int8,) * 3)
        .with_columns(pl.Series("close", [Decimal("0.70")] * 4, pl.Decimal(20, 2)))
        .lazy()
    )
    expr = ti.willr(pl.col("high").alias("hh"), pl.col("low").alias("ll"), "close", 2, talib=False)
    assert frame.select(expr).collect_schema() == pl.Schema({"WILLR_2": pl.Decimal(38, 2)})
    for engine in ("in-memory", "streaming"):
        with pytest.raises(pl.exceptions.ComputeError) as diagnostic:
            frame.select(expr).collect(engine=engine)
        assert str(diagnostic.value).splitlines()[0] == "division by zero Decimal"


def test_mixed_decimal_willr_keeps_a_representable_mixed_sign_range() -> None:
    frame = (
        _prices([-2] * 4, [8] * 4, [0] * 4, (pl.Int8, pl.UInt8, pl.Int8))
        .with_columns(
            pl.Series("close", [Decimal("0.70")] * 4, pl.Decimal(None, 2)),
            pl.Series("width", [None, -10, -10, -10], pl.Int16),
        )
        .lazy()
    )
    numerator = pl.col("close") - pl.col("low").rolling_min(2)
    oracle = frame.select((100 * (numerator / pl.col("width") - 1)).alias("WILLR_2"))
    query = frame.select(ti.willr(*_NAMES, 2, talib=False))
    assert query.collect_schema() == oracle.collect_schema()
    for engine in ("in-memory", "streaming"):
        actual = query.collect(engine=engine)
        expected = oracle.collect(engine=engine)
        assert actual.schema == expected.schema
        assert actual.equals(expected)
        assert actual["WILLR_2"].to_list() == [None, *[Decimal("-27.00")] * 3]


def test_mixed_decimal_willr_preserves_the_first_streaming_callback_failure() -> None:
    # The historical streaming scheduler's order is deterministic with one worker.
    program = textwrap.dedent("""\
        from decimal import Decimal

        import polars as pl
        import pytest

        import polars_ti as ti

        traces = []
        def price(name, dtype):
            def batch(series):
                traces.append((series.name, series.dtype))
                if name != "low":
                    raise ValueError(f"bad-{name}")
                return series
            return pl.col(name).map_batches(batch, return_dtype=dtype, is_elementwise=True)

        decimal = pl.Decimal(20, 2)
        frame = pl.DataFrame([
            pl.Series("high", [127] * 6, pl.Int8),
            pl.Series("low", [-128] * 6, pl.Int8),
            pl.Series("close", [Decimal("0.70")] * 6, decimal),
        ]).lazy()
        def query():
            return frame.select(ti.willr(
                price("high", pl.Int8), price("low", pl.Int8), price("close", decimal), 2, talib=False
            ))

        assert pl.thread_pool_size() == 1
        planned = query()
        assert traces == []
        assert planned.collect_schema() == pl.Schema({"WILLR_2": pl.Decimal(38, 2)})
        assert traces == []
        with pytest.raises(ValueError) as diagnostic:
            query().collect(engine="streaming")
        assert str(diagnostic.value).splitlines()[0] == "bad-close"
        assert traces == [("close", decimal)]
        """)
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "POLARS_MAX_THREADS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "decimal_position,price,decimal_price,close,precision,rows,expected",
    [
        ("low", 10, "2", 4, 20, 1, [33.333333333333336]),
        ("low", 1, "2", 2, 20, 1, [math.inf]),
        ("high", 1, "2", 2, 20, 1, [math.inf]),
        ("low", 4, "0.70", 3, 8, 4, [72.6027397260274] * 4),
        ("high", 4, "0.70", 3, 8, 4, [27.3972602739726, _NAN, _NAN, _NAN]),
    ],
)
def test_native_ultimate_keeps_declared_decimal_values_and_errors(
    decimal_position: str,
    price: int,
    decimal_price: str,
    close: int,
    precision: int,
    rows: int,
    expected: list[float],
) -> None:
    frame = pl.DataFrame(
        [
            pl.Series("price", [price] * rows, dtype=pl.Int8),
            pl.Series("decimal", [Decimal(decimal_price)] * rows, dtype=pl.Decimal(precision, 2)),
            pl.Series("close", [close] * rows, dtype=pl.Int8),
        ]
    )
    compound = pl.col("decimal") / 2.0
    other = pl.col("price")
    high, low = (compound, other) if decimal_position == "high" else (other, compound)
    expr = ti.uo(high, low, "close", 1, 1, 1, talib=False)
    query = frame.lazy().select(expr)
    schema = pl.Schema({"UO_1_1_1": pl.Float64})
    assert query.collect_schema() == schema
    declared_decimal = frame.lazy().select(compound).collect_schema()["decimal"].is_decimal()
    for execute in (lambda: frame.select(expr), query.collect, lambda: query.collect(engine="streaming")):
        if declared_decimal and decimal_position == "high":
            with pytest.raises(pl.exceptions.ComputeError, match="division by zero Decimal"):
                execute()
        else:
            result = execute()
            assert result.schema == schema
            _values(result.to_series(), expected)


@pytest.mark.parametrize("second_low", [9, 10])
def test_native_ultimate_keeps_no_eligible_pair_128_bit_nulls(second_low: int) -> None:
    frame = _prices([20, 8], [0, second_low], [10, 1], (pl.Int128, pl.UInt128, pl.UInt128))
    expr = ti.uo(*_NAMES, 1, 1, 1, talib=False)
    _values(_check(frame, expr, "UO_1_1_1"), [50.0, None])
    streaming = frame.lazy().select(expr).collect(engine="streaming")
    assert streaming.schema == pl.Schema({"UO_1_1_1": pl.Float64})
    _values(streaming.to_series(), [50.0, None])


@pytest.mark.parametrize("high_dtype,close_dtype", [(pl.Int8, pl.UInt8), (pl.Int128, pl.UInt64)])
@pytest.mark.parametrize("slow", [1, 2])
def test_native_ultimate_keeps_128_bit_nulls_when_no_selected_pair_qualifies(
    high_dtype: pl.DataType, close_dtype: pl.DataType, slow: int
) -> None:
    frame = _prices([20, 8], [0, 9], [10, 1], (high_dtype, pl.UInt128, close_dtype))
    expr = ti.uo(*_NAMES, 1, 1, slow, talib=False)
    expected = [50.0 if slow == 1 else None, None]
    _values(_check(frame, expr, f"UO_1_1_{slow}"), expected)
    streaming = frame.lazy().select(expr).collect(engine="streaming")
    assert streaming.schema == pl.Schema({f"UO_1_1_{slow}": pl.Float64})
    _values(streaming.to_series(), expected)


def test_native_ultimate_keeps_exact_buying_pressure_with_excluded_high() -> None:
    frame = _prices([127, 127, 127], [-128, -128, -128], [127, 126, 127], (pl.Int128, pl.Int8, pl.Int8))
    expr = ti.uo(*_NAMES, 1, 1, 1, talib=False)
    _values(_check(frame, expr, "UO_1_1_1"), [100.0, float(Fraction(25400, 255)), 100.0])


def test_native_ultimate_keeps_declared_decimal_precision_error_path() -> None:
    frame = pl.DataFrame(
        [
            pl.Series("high", [Decimal(0)] * 2, dtype=pl.Decimal(38, 37)),
            pl.Series("low", [Decimal(0), Decimal(2)], dtype=pl.Decimal(20, 2)),
            pl.Series("close", [127, 3], dtype=pl.Int8),
        ]
    )
    low = pl.col("low") / 2.0
    expr = ti.uo("high", low, "close", 1, 1, 1, talib=False)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"UO_1_1_1": pl.Float64})
    declared_decimal = frame.lazy().select(low).collect_schema()["low"].is_decimal()
    for execute in (lambda: frame.select(expr), query.collect):
        if declared_decimal:
            with pytest.raises(
                pl.exceptions.ComputeError, match="decimal precision 38 can't fit values with 39 digits"
            ):
                execute()
        else:
            with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion from.*127"):
                execute()
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion from.*127"):
        query.collect(engine="streaming")


@pytest.mark.parametrize(
    "highs,lows,closes,dtypes,length,expected",
    [
        ([2**127 + 3] * 2, [0, 0], [10, 10], (pl.UInt128, pl.UInt8, pl.UInt8), 1, [None, None]),
        (
            [2**127 + 3] * 3,
            [0] * 3,
            [10] * 3,
            (pl.UInt128, pl.UInt8, pl.UInt8),
            2,
            [None, float(Fraction(2000, 6)), float(Fraction(2000, 6))],
        ),
        ([1, 1], [7, 7], [10, 10], (pl.UInt128, pl.UInt8, pl.UInt8), 1, [None, 100.0]),
        ([20] * 3, [10, 9, 9], [10, 1, 1], (pl.Int8, pl.UInt128, pl.UInt8), 2, [None] * 3),
        (
            [20] * 3,
            [10, 9, 9],
            [10, 1, 1],
            (pl.Float64, pl.UInt128, pl.UInt8),
            2,
            [None, float(Fraction(100 * (2**128 - 8), 21)), float(Fraction(100 * (2**128 - 8), 30))],
        ),
    ],
)
def test_native_ultimate_keeps_excluded_leg_nulls_with_an_independent_exact_leg(
    highs: list[int],
    lows: list[int],
    closes: list[int],
    dtypes: tuple[pl.DataType, pl.DataType, pl.DataType],
    length: int,
    expected: list[float | None],
) -> None:
    frame = _prices(highs, lows, closes, dtypes)
    expr = ti.uo(*_NAMES, length, length, length, talib=False)
    name = f"UO_{length}_{length}_{length}"
    _values(_check(frame, expr, name), expected)
    streaming = frame.lazy().select(expr).collect(engine="streaming")
    assert streaming.schema == pl.Schema({name: pl.Float64})
    _values(streaming.to_series(), expected)


@pytest.mark.parametrize("second_low", [9, 12])
@pytest.mark.parametrize("high_dtype", [pl.Int8, pl.Float64])
def test_native_ultimate_keeps_signed_eligible_pressure_in_a_mixed_128_bit_window(
    second_low: int, high_dtype: pl.DataType
) -> None:
    frame = _prices([20] * 4, [10, 8, second_low, 10], [10, 9, 1, 1], (high_dtype, pl.UInt128, pl.UInt8))
    expr = ti.uo(*_NAMES, 2, 2, 2, talib=False)
    expected = [None, float(Fraction(100, 22)), float(Fraction(-700, 23)), float(Fraction(-800, 30))]
    _values(_check(frame, expr, "UO_2_2_2"), expected)
    streaming = frame.lazy().select(expr).collect(engine="streaming")
    assert streaming.schema == pl.Schema({"UO_2_2_2": pl.Float64})
    _values(streaming.to_series(), expected)


@pytest.mark.parametrize("aliased", [False, True])
@pytest.mark.parametrize(
    "highs,lows,closes,dtypes,last",
    [
        ([2**128 - 8, 7], [0, 0], [9, 7], (pl.UInt128, pl.UInt8, pl.UInt8), 1600.0),
        ([2**128 - 9, 7], [0, 0], [9, 7], (pl.UInt128, pl.UInt8, pl.UInt8), math.inf),
        ([2**128 - 10, 7], [0, 0], [9, 7], (pl.UInt128, pl.UInt8, pl.UInt8), None),
        ([20, 20], [9, 9], [1, 10], (pl.Int8, pl.UInt128, pl.UInt8), float(Fraction(100, 30))),
        ([20, 20], [9, 9], [1, 10], (pl.Float64, pl.UInt128, pl.UInt8), float(Fraction(100, 30))),
        ([20] * 3, [9, 9, 15], [1, 10, 2], (pl.Int8, pl.UInt128, pl.UInt8), -17.5),
        ([20] * 3, [9, 9, 15], [1, 10, 2], (pl.Float64, pl.UInt128, pl.UInt8), -17.5),
    ],
)
def test_native_ultimate_keeps_modular_128_bit_carry_at_window_boundary(
    highs: list[int],
    lows: list[int],
    closes: list[int],
    dtypes: tuple[pl.DataType, pl.DataType, pl.DataType],
    last: float | None,
    aliased: bool,
) -> None:
    frame = _prices(highs, lows, closes, dtypes)
    operands = tuple(pl.col(name).alias(name) for name in _NAMES) if aliased else _NAMES
    length = len(highs)
    periods = (length,) * 3
    expr = ti.uo(*operands, *periods, talib=False)
    name = f"UO_{length}_{length}_{length}"
    expected = [None] * (length - 1) + [last]
    _values(_check(frame, expr, name), expected)
    streaming = frame.lazy().select(expr).collect(engine="streaming")
    assert streaming.schema == pl.Schema({name: pl.Float64})
    _values(streaming.to_series(), expected)


def test_native_ultimate_keeps_mixed_real_arithmetic_in_the_selected_engine() -> None:
    # The floor streaming kernel uses a different NaN order with two threads.
    program = textwrap.dedent("""\
        import math

        import polars as pl

        import polars_ti as ti
        from tests.test_integer_ohlc_oscillators import _NAMES, _prices, _values

        assert pl.thread_pool_size() == 2
        frame = _prices([0.0, 0.0, 0.0, math.nan], [0] * 4, [0, 0, 0, 1], (pl.Float64, pl.UInt8, pl.UInt8))
        for periods, warmup in (((1, 1, 1), 0), ((1, 2, 1), 1), ((2, 2, 2), 1)):
            name = f"UO_{'_'.join(map(str, periods))}"
            expected_prefix = [None] * warmup + [math.nan] * (3 - warmup)
            for operands in (tuple(pl.col(name).alias(name) for name in _NAMES), _NAMES):
                expr = ti.uo(*operands, *periods, talib=False, drift=2)
                query = frame.lazy().select(expr)
                assert query.collect_schema() == pl.Schema({name: pl.Float64})
                default_last = math.nan if pl.__version__ == "1.41.1" else math.inf
                for result, last in (
                    (frame.select(expr), default_last),
                    (query.collect(), default_last),
                    (query.collect(engine="streaming"), math.inf),
                ):
                    assert result.schema == pl.Schema({name: pl.Float64})
                    _values(result.to_series(), [*expected_prefix, last])
        """)
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "POLARS_MAX_THREADS": "2"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("offset", [-1, 1])
def test_native_ultimate_mixed_uint128_windows_align_across_groups_and_chunks(offset: int) -> None:
    frame = _prices(
        [20, 30] * 4,
        [10, 10, 8, 8, 12, 9, 10, 10],
        [10, 10, 9, 9, 1, 1, 1, 1],
        (pl.Int8, pl.UInt128, pl.UInt8),
    ).with_columns(pl.Series("market", ["A", "B"] * 4))
    chunked = pl.concat([frame[:3], frame[3:5], frame[5:]], rechunk=False)
    expression = ti.uo(*_NAMES, 2, 2, 2, talib=False, offset=offset).over("market")
    query = chunked.lazy().with_columns(expression)
    result = query.collect(engine="streaming")
    assert result.equals(query.collect())
    assert result.equals(chunked.with_columns(expression))
    for market, denominators in (("A", (22, 23, 30)), ("B", (42, 43, 50))):
        expected = [
            None,
            *[
                float(Fraction(pressure, width))
                for pressure, width in zip((100, -700, -800), denominators, strict=True)
            ],
        ]
        shifted = [
            expected[row - offset] if 0 <= row - offset < len(expected) else None for row in range(len(expected))
        ]
        _values(result.filter(pl.col("market") == market)["UO_2_2_2"], shifted)


def test_native_ultimate_keeps_scalar_close_alignment_and_float32_output() -> None:
    frame = pl.DataFrame({"high": [10.0] * 3, "low": [8.0] * 3}).cast(pl.Float32)
    expr = ti.uo("high", "low", pl.lit(12, dtype=pl.Int8), 1, 1, 1, talib=False)
    result = _check(frame, expr, "UO_1_1_1", dtype=pl.Float32)
    _values(result, [200.0] * 3)
    streaming = frame.lazy().select(expr).collect(engine="streaming")
    assert streaming.schema == pl.Schema({"UO_1_1_1": pl.Float32})
    _values(streaming.to_series(), [200.0] * 3)


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Int8])
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(
    "slow_weight,expected",
    [
        (-1e16, [None, None, -math.inf, math.inf]),
        (-1e16 + 2.0, [None, None, -4.16666666666666e16, 4.16666666666667e16]),
    ],
)
def test_native_ultimate_preserves_custom_weight_addition_order(
    dtype: pl.DataType, requested: bool, slow_weight: float, expected: list[float | None]
) -> None:
    frame = _prices([5] * 4, [1] * 4, [2, 3, 2, 3], (dtype,) * 3)
    expr = ti.uo(*_NAMES, 1, 2, 3, 1e16, 1.0, slow_weight, talib=requested)
    _values(_check(frame, expr, "UO_1_2_3"), expected)


@_C
@pytest.mark.parametrize("shape", ["empty", "missing", "leading", "present"])
def test_accelerated_binding_resolves_period_group_before_observation_availability(shape: str) -> None:
    import talib

    size = 33
    prices: list[int | None] = [5] * size
    if shape == "empty":
        prices = []
    elif shape == "missing":
        prices = [None] * size
    elif shape == "leading":
        prices[:2] = [None, None]
    frame = _prices(prices, [1] * len(prices), [3] * len(prices), (pl.Int64,) * 3)
    arrays = tuple(frame[name].to_numpy().astype(np.float64) for name in _NAMES)

    def compare(direct: NDArray[np.float64], expr: pl.Expr, name: str) -> None:
        _values(_check(frame, expr, name), direct.tolist())

    sentinel = -(2**31)
    for period in (2, 100_000, sentinel):
        compare(talib.WILLR(*arrays, period), ti.willr(*_NAMES, period), f"WILLR_{period}")
    for periods in ((1, 1, 1), (4, 2, 3), (1, 100_000, 2), (sentinel,) * 3):
        compare(talib.ULTOSC(*arrays, *periods), ti.uo(*_NAMES, *periods), f"UO_{'_'.join(map(str, periods))}")

    for period in (1, 100_001, 2**31):
        with pytest.raises(Exception) as direct:
            talib.WILLR(*(np.ones(1),) * 3, period)
        with pytest.raises(type(direct.value)) as actual:
            frame.lazy().select(ti.willr(*_NAMES, period)).collect()
        assert str(actual.value).splitlines()[0] == str(direct.value)
    for periods in ((0, 1, 2), (100_001, 2, 2**31), (100_001, 2, 2)):
        with pytest.raises(Exception) as direct:
            talib.ULTOSC(*(np.ones(1),) * 3, *periods)
        with pytest.raises(type(direct.value)) as actual:
            frame.lazy().select(ti.uo(*_NAMES, *periods)).collect()
        assert str(actual.value).splitlines()[0] == str(direct.value)


@_C
@pytest.mark.parametrize("unit", ["us", "ms", "s"])
@pytest.mark.parametrize("shape", ["observed", "short", "missing", "empty"])
def test_accelerated_williams_rejects_duration_sentinels_that_the_binding_rejects(unit: str, shape: str) -> None:
    import talib

    size = {"observed": 17, "short": 3, "missing": 17, "empty": 0}[shape]
    columns = [[6] * size, [2] * size, [4] * size] if shape != "missing" else [[None] * size] * 3
    frame = _prices(*columns, (pl.Int64,) * 3)
    arrays = tuple(frame[name].to_numpy().astype(np.float64) for name in _NAMES)
    duration = np.timedelta64(-(2**31), unit)
    with pytest.raises(TypeError) as direct:
        talib.WILLR(*arrays, duration)

    expression = ti.willr(*_NAMES, duration, talib=True)
    query = frame.lazy().select(expression)
    assert query.collect_schema() == pl.Schema({f"WILLR_{duration}": pl.Float64})
    for execute in (lambda: frame.select(expression), query.collect, lambda: query.collect(engine="streaming")):
        with pytest.raises(TypeError) as actual:
            execute()
        assert str(actual.value).splitlines()[0] == str(direct.value)


@_C
@pytest.mark.parametrize(
    "period,warmup",
    [
        pytest.param(-(2**31), 13, id="python-sentinel"),
        pytest.param(np.int32(-(2**31)), 13, id="int32-sentinel"),
        pytest.param(np.int64(-(2**31)), 13, id="int64-sentinel"),
        pytest.param(np.timedelta64(-(2**31), "ns"), 13, id="ns-sentinel"),
        pytest.param(np.timedelta64(-(2**31), "ps"), 13, id="ps-sentinel"),
        pytest.param(14, 13, id="fourteen"),
        pytest.param(np.timedelta64(2, "ns"), 1, id="ns-two"),
    ],
)
def test_accelerated_williams_preserves_accepted_binding_periods(
    period: int | np.integer | np.timedelta64, warmup: int
) -> None:
    import talib

    frame = _prices([6] * 17, [2] * 17, [3 + row % 3 for row in range(17)], (pl.Int64,) * 3)
    arrays = tuple(frame[name].to_numpy().astype(np.float64) for name in _NAMES)
    direct = talib.WILLR(*arrays, period).tolist()
    assert sum(math.isnan(value) for value in direct) == warmup
    expression = ti.willr(*_NAMES, period, talib=True)
    name = f"WILLR_{period}"
    _values(_check(frame, expression, name), direct)
    observed = frame.lazy().select(expression).collect(engine="streaming")
    assert observed.schema == pl.Schema({name: pl.Float64})
    _values(observed.to_series(), direct)


@_C
def test_williams_declared_decimal_preserves_compiled_route_for_compound_operand() -> None:
    import talib

    origin = 2**60
    frame = pl.DataFrame(
        [
            pl.Series("high", [origin + 100_001] * 3, dtype=pl.Int64),
            pl.Series("low", [origin + 1] * 3, dtype=pl.Int64),
            pl.Series("close", [Decimal(2 * (origin + 50_000))] * 3, dtype=pl.Decimal(24, 2)),
        ]
    )
    close = pl.col("close") / 2.0
    actual = _check(frame, ti.willr("high", "low", close, 2), "WILLR_2")
    binary_close = frame.select(close).to_series().to_numpy()
    if frame.lazy().select(close).collect_schema()["close"].is_decimal():
        binary_prices = [frame[name].cast(pl.Float64).to_numpy() for name in ("high", "low")]
        expected = talib.WILLR(*binary_prices, binary_close, 2).tolist()
    else:
        difference = float(origin + 100_001) - binary_close[-1]
        expected = [_NAN, -100 * difference / 100_000, -100 * difference / 100_000]
    _values(actual, expected)


@pytest.mark.parametrize("offset", [-1, 1])
@pytest.mark.parametrize("requested", [False, True])
def test_mixed_integer_native_oscillators_keep_order_drift_weights_and_group_alignment(
    offset: int, requested: bool
) -> None:
    periods, weights = (4, 1, 2), (3, 5, 2)
    highs = [_A + 17 + index for index in range(14)]
    lows = [-_A + 29 + index for index in range(14)]
    closes = [high - (index % 4 + 1) for index, high in enumerate(highs)]
    groups = ["A", "B"] * 7
    frame = _prices(highs, lows, closes, (pl.UInt64, pl.Int64, pl.UInt64)).with_columns(pl.Series("market", groups))
    chunked = pl.concat([frame[:3], frame[3:10], frame[10:]], rechunk=False)
    willr = ti.willr(*_NAMES, 3, talib=False, offset=offset)
    uo = ti.uo(*_NAMES, *periods, *weights, talib=requested, drift=2, offset=offset)
    query = chunked.lazy().with_columns(willr.over("market"), uo.over("market"))
    actual = query.collect(engine="streaming")
    assert actual.equals(query.collect())
    for group in ("A", "B"):
        group_rows = [index for index, name in enumerate(groups) if name == group]
        gh, gl, gc = ([values[index] for index in group_rows] for values in (highs, lows, closes))
        expected = [
            [None, None]
            + [
                float(
                    Fraction(
                        100 * (gc[row] - max(gh[row - 2 : row + 1])),
                        max(gh[row - 2 : row + 1]) - min(gl[row - 2 : row + 1]),
                    )
                )
                for row in range(2, len(gc))
            ],
            _native_ultimate(gh, gl, gc, periods, drift=2, weights=weights),
        ]
        outputs = actual.filter(pl.col("market") == group)
        for name, values in zip(("WILLR_3", "UO_4_1_2"), expected, strict=True):
            shifted = [values[row - offset] if 0 <= row - offset < len(values) else None for row in range(len(values))]
            _values(outputs[name], shifted)


@pytest.mark.parametrize("size", [0, 1, 2])
def test_native_oscillators_keep_typed_empty_and_short_output(size: int) -> None:
    frame = _prices([6] * size, [2] * size, [3] * size, (pl.Int64,) * 3)
    _values(_check(frame, ti.willr(*_NAMES, 3, talib=False, offset=1), "WILLR_3"), [None] * size)
    _values(_check(frame, ti.uo(*_NAMES, 2, 3, 4, talib=False, offset=-1), "UO_2_3_4"), [None] * size)


def test_native_ultimate_keeps_null_schema_and_invalid_input_error() -> None:
    frame = pl.DataFrame({column: [None] * 3 for column in _NAMES}).lazy()
    direct = frame.select(ti.uo(*_NAMES, 1, 1, 1, talib=False))
    assert direct.collect_schema() == {"UO_1_1_1": pl.Float64}
    with pytest.raises(pl.exceptions.InvalidOperationError):
        direct.collect(engine="in-memory")

    computed = tuple(pl.col(column) / 2.0 for column in _NAMES)
    query = frame.select(ti.uo(*computed, 1, 1, 1, talib=False))
    assert query.collect_schema() == {"UO_1_1_1": pl.Float64}
    _values(query.collect(engine="in-memory")["UO_1_1_1"], [None] * 3)


@pytest.mark.parametrize("position", [0, 1, 2], ids=["high", "low", "close"])
@pytest.mark.parametrize("layout", ["group_last", "window_last", "group_slice"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["ordinary", "wrapped"])
@pytest.mark.parametrize("prime", [False, True], ids=["direct", "schema_first"])
def test_willr_streaming_reduction_preserves_values(position: int, layout: str, wrapped: bool, prime: bool) -> None:
    groups = [0] * 4 + [1] * 4
    if wrapped:
        frame = pl.DataFrame(
            {
                "g": groups,
                "h": pl.Series([127, 10, 10, 127] * 2, dtype=pl.Int8),
                "l": pl.Series([-128, 2, 2, -128] * 2, dtype=pl.Int8),
                "c": pl.Series([Decimal("1.27")] * 8, dtype=pl.Decimal(20, 2)),
            }
        )
    else:
        frame = pl.DataFrame(
            {
                "g": groups,
                "h": [10.0, 12.0, 11.0, 15.0] * 2,
                "l": [8.0, 9.0, 7.0, 10.0] * 2,
                "c": [9.0, 11.0, 9.0, 14.0] * 2,
            }
        )
    # Materialize both rolling extrema independently so a wrapped integer subtraction
    # or a grouped slice pushed into the rolling window cannot validate its own result.
    peaks = frame["h"].to_list()
    lows = frame["l"].to_list()
    floors = [None if i % 4 == 0 else min(lows[i - 1 : i + 1]) for i in range(frame.height)]
    widths = [None if floor is None else max(peaks[i - 1 : i + 1]) - floor for i, floor in enumerate(floors)]
    with_width = frame.with_columns(
        pl.Series("width", widths, dtype=pl.Int128 if wrapped else pl.Float64),
        pl.Series("floor", floors, dtype=frame.schema["l"]),
    )
    reference = 100 * ((pl.col("c") - pl.col("floor")) / pl.col("width") - 1)
    prices = [pl.col(name) for name in ("h", "l", "c")]
    prices[position] = prices[position].shift(0)
    indicator = ti.willr(*prices, length=2, talib=not Imports["talib"])

    def query(data: pl.DataFrame, value: pl.Expr) -> pl.LazyFrame:
        if layout == "window_last":
            return data.lazy().select(value.last().over("g").alias("w"))
        reduction = value.last() if layout == "group_last" else value.slice(1, 2)
        return data.lazy().group_by("g", maintain_order=True).agg(reduction.alias("w"))

    expected = query(with_width, reference)
    actual = query(frame, indicator)
    if prime:
        assert actual.collect_schema() == expected.collect_schema()
    observed = actual.collect(engine="streaming")
    wanted = expected.collect(engine="streaming")
    assert observed.schema == wanted.schema
    assert observed.rows() == wanted.rows()


@pytest.mark.parametrize("position", [0, 1, 2], ids=["high", "low", "close"])
@pytest.mark.parametrize("layout", ["group_last", "window_last"])
@pytest.mark.parametrize("prime", [False, True], ids=["direct", "schema_first"])
def test_willr_streaming_reduction_preserves_caller_error(position: int, layout: str, prime: bool) -> None:
    frame = pl.DataFrame({"g": [0, 0, 1, 1], "h": [3.0] * 4, "l": [1.0] * 4, "c": [2.0] * 4})

    def fail(_price: pl.Series) -> pl.Series:
        raise ValueError("caller price failed")

    def observe(historical: bool) -> tuple[str, str, str]:
        prices = [pl.col(name) for name in ("h", "l", "c")]
        prices[position] = prices[position].map_batches(fail, return_dtype=pl.Float64)
        value = (
            _historical_willr_layout(*prices, 2)
            if historical
            else ti.willr(*prices, length=2, talib=not Imports["talib"])
        )
        phase = "schema" if prime else "collection"
        try:
            query = (
                frame.lazy().select(value.last().over("g").alias("w"))
                if layout == "window_last"
                else frame.lazy().group_by("g", maintain_order=True).agg(value.last().alias("w"))
            )
            if prime:
                query.collect_schema()
            phase = "collection"
            query.collect(engine="streaming")
        except (ValueError, pl.exceptions.PolarsError) as exc:
            return phase, type(exc).__name__, str(exc).splitlines()[0]
        pytest.fail("expected the price callback to raise")

    reference = observe(True)
    assert reference == ("collection", "ValueError", "caller price failed")
    assert observe(False) == reference


@pytest.mark.parametrize("size", [0, 2], ids=["empty", "singleton_groups"])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_willr_streaming_reduction_retains_empty_or_singleton_group_slice(size: int, engine: str) -> None:
    frame = pl.DataFrame(
        {
            "g": pl.Series([0, 1][:size], dtype=pl.Int64),
            "h": pl.Series([127] * size, dtype=pl.Int8),
            "l": pl.Series([-128] * size, dtype=pl.Int8),
            "c": pl.Series([Decimal("1.27")] * size, dtype=pl.Decimal(20, 2)),
            "width": pl.Series([None] * size, dtype=pl.Int128),
        }
    )
    value = ti.willr(pl.col("h").shift(0), "l", "c", length=2, talib=False)
    reference = 100 * ((pl.col("c") - pl.col("l").rolling_min(2)) / pl.col("width") - 1)

    def query(expr: pl.Expr) -> pl.LazyFrame:
        return frame.lazy().group_by("g", maintain_order=True).agg(expr.slice(1, 2).alias("w"))

    actual = query(value)
    expected = query(reference)
    assert actual.collect_schema() == expected.collect_schema()
    got = actual.collect(engine=engine)
    want = expected.collect(engine=engine)
    assert got.schema == want.schema and got.rows() == want.rows()


@pytest.mark.parametrize("geometry", ["direct", "predicate", "alias", "dynamic", "rolling"])
@pytest.mark.parametrize("group_price", ["high", "low", "close"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_willr_grouping_price_remains_available(geometry: str, group_price: str, wrapped: bool) -> None:
    high_value, low_value = (127, -128) if wrapped else (12, 8)
    frame = pl.DataFrame(
        {
            "high": pl.Series([high_value] * 4, dtype=pl.Int8 if wrapped else pl.Float64),
            "low": pl.Series([low_value] * 4, dtype=pl.Int8 if wrapped else pl.Float64),
            "close": pl.Series([Decimal("1.27")] * 4, dtype=pl.Decimal(20, 2)) if wrapped else [11.0] * 4,
            "idx": [0, 1, 2, 3],
            "partition": [0, 0, 0, 0],
        }
    )
    high, low, close = map(pl.col, _NAMES)
    public = ti.willr(high.alias("source_high"), low, close, 2, talib=False)
    # The equal prices within each group give an independent exact width on every complete window.
    exact_width = pl.when(low.rolling_min(2).is_not_null()).then(pl.lit(high_value - low_value, dtype=pl.Int16))
    reference = 100 * ((close - low.rolling_min(2)) / exact_width - 1)

    def query(value: pl.Expr) -> pl.LazyFrame:
        data = frame.lazy()
        if geometry == "dynamic":
            return data.group_by_dynamic("idx", every="2i", group_by=group_price).agg(value.last().alias("w"))
        if geometry == "rolling":
            return data.rolling("idx", period="2i", group_by=group_price).agg(value.last().alias("w"))
        key = pl.col(group_price)
        if geometry == "predicate":
            key = key.is_not_null()
        elif geometry == "alias":
            key = pl.col("partition").alias(group_price)
        return data.group_by(key, maintain_order=True).agg(value.last().alias("w"))

    assert query(public).collect_schema() == query(reference).collect_schema()
    for engine in ("in-memory", "streaming"):
        observed = query(public).collect(engine=engine)
        expected = query(reference).collect(engine=engine)
        assert observed.schema == expected.schema
        assert observed.rows() == expected.rows()
        assert expected["w"].drop_nulls().to_list()[-1] == (Decimal("-49.00") if wrapped else -25.0)


@pytest.mark.parametrize("nested", ["array", "list", "list_array", "decimal"])
@pytest.mark.parametrize("size", [0, 4])
@pytest.mark.parametrize("computed", ["high", "close"])
def test_willr_computed_nested_width_keeps_type_and_first_error(nested: str, size: int, computed: str) -> None:
    if nested == "decimal":
        high = pl.Series("high", [[Decimal("1.25"), None]] * size, dtype=pl.List(pl.Decimal(20, 2)))
        low = pl.Series("low", [2] * size, dtype=pl.Int8)
        close = pl.Series("close", [Decimal("1.25")] * size, dtype=pl.Decimal(20, 2))
    else:
        if nested == "list_array":
            high = pl.Series("high", [[[1.25, None]]] * size, dtype=pl.List(pl.Array(pl.Float32, 2)))
        else:
            dtype = pl.Array(pl.Float32, 2) if nested == "array" else pl.List(pl.Float32)
            high = pl.Series("high", [[1.25, None]] * size, dtype=dtype)
        low, close = high.rename("low"), high.rename("close")
    frame = pl.DataFrame([high, low, close, pl.Series("g", [0, 0, 1, 1][:size], dtype=pl.Int8)]).lazy()
    prices = [pl.col(name).shift(0) if name == computed else pl.col(name) for name in _NAMES]
    for layout in ("flat", "window", "group"):
        _match_untouched_willr(frame, *prices, layout, competing_stream_errors=(nested != "decimal" and size > 0))


def _excluded_willr_frame(domain: str, size: int) -> pl.LazyFrame:
    if domain == "struct_high":
        high = pl.Series("high", [[{"value": 1.0}]] * size, dtype=pl.List(pl.Struct({"value": pl.Float64})))
        low = pl.Series("low", [1.0] * size, dtype=pl.Float64)
        close = low.rename("close")
    elif domain == "nested_high":
        high = pl.Series("high", [[[1, 2]]] * size, dtype=pl.List(pl.Array(pl.Int8, 2)))
        low = pl.Series("low", [1] * size, dtype=pl.Int8)
        close = pl.Series("close", [Decimal("1.25")] * size, dtype=pl.Decimal(20, 2))
    elif domain == "array_struct":
        high = pl.Series(
            "high", [[{"value": 1.0}, {"value": 2.0}]] * size, dtype=pl.Array(pl.Struct({"value": pl.Float32}), 2)
        )
        low, close = high.rename("low"), high.rename("close")
    else:
        high = (
            pl.Series("high", [True] * size, dtype=pl.Boolean)
            if domain == "bool_float"
            else pl.Series("high", [None] * size, dtype=pl.Null)
        )
        low = high.rename("low")
        close = (
            pl.Series("close", [2.0] * size, dtype=pl.Float32)
            if domain == "bool_float"
            else pl.Series("close", [True] * size, dtype=pl.Boolean)
        )
    return pl.DataFrame([high, low, close, pl.Series("g", [0, 0, 1, 1][:size], dtype=pl.Int8)]).lazy()


@pytest.mark.parametrize("computed", [False, True])
@pytest.mark.parametrize("size", [0, 4])
@pytest.mark.parametrize("domain", ["struct_high", "nested_high", "bool_float", "null_bool", "array_struct"])
def test_willr_excluded_width_keeps_historical_quotient(domain: str, size: int, computed: bool) -> None:
    data = _excluded_willr_frame(domain, size)
    high = pl.col("high").shift(0) if computed else pl.col("high")
    for layout in ("flat", "window", "group"):
        if layout == "flat" and domain in ("null_bool", "array_struct"):
            # Two invalid rolling siblings can race in a parallel streaming projection.
            # The serial test below checks their exact first error on each fresh query.
            continue
        _match_untouched_willr(data, high, pl.col("low"), pl.col("close"), layout)


def test_willr_flat_competing_excluded_extrema_match_serial_first_error() -> None:
    program = textwrap.dedent("""
        from itertools import product
        import polars as pl
        from tests.test_integer_ohlc_oscillators import _excluded_willr_frame, _match_untouched_willr

        assert pl.thread_pool_size() == 1
        for domain, size, computed in product(("null_bool", "array_struct"), (0, 4), (False, True)):
            frame = _excluded_willr_frame(domain, size)
            high = pl.col("high").shift(0) if computed else pl.col("high")
            _match_untouched_willr(frame, high, pl.col("low"), pl.col("close"), "flat")
    """)
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={**os.environ, "POLARS_MAX_THREADS": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("domain", ["null_bool", "array_struct"])
@pytest.mark.parametrize("invalid_price", ["high", "low"])
def test_willr_isolated_invalid_extremum_keeps_parallel_diagnostic(domain: str, invalid_price: str) -> None:
    data = _excluded_willr_frame(domain, 4)
    high = pl.col("high") if invalid_price == "high" else pl.lit(3, pl.Int8)
    low = pl.col("low") if invalid_price == "low" else pl.lit(1, pl.Int8)
    _match_untouched_willr(data, high, low, pl.col("close"), "flat")


@pytest.mark.parametrize("dtype", [pl.Float16, pl.Float32])
@pytest.mark.parametrize("layout", ["flat", "window", "group"])
def test_willr_string_width_preserves_original_division_diagnostic(
    dtype: type[pl.Float16] | type[pl.Float32], layout: Literal["flat", "window", "group"]
) -> None:
    """Invalid mixed arithmetic keeps the original first operation and operand expressions."""
    frame = pl.LazyFrame(schema={"high": pl.String, "low": pl.Boolean, "close": dtype, "g": pl.Int8})
    _match_untouched_willr(frame, pl.col("high"), pl.col("low"), pl.col("close"), layout)
