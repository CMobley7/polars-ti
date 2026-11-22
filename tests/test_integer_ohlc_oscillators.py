"""Integer and mixed-source high, low, and close oscillator contracts."""

import math
import os
import subprocess
import sys
import textwrap
from decimal import Decimal
from fractions import Fraction

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.maps import Imports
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
            talib.WILLR(*arrays, period)
        with pytest.raises(type(direct.value)) as actual:
            frame.lazy().select(ti.willr(*_NAMES, period)).collect()
        assert str(actual.value).splitlines()[0] == str(direct.value)
    for periods in ((0, 1, 2), (100_001, 2, 2**31), (100_001, 2, 2)):
        with pytest.raises(Exception) as direct:
            talib.ULTOSC(*arrays, *periods)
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
