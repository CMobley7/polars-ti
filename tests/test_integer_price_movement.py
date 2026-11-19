"""Public exact movement arithmetic on integral prices."""

import math
from fractions import Fraction

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.maps import Imports
from tests.test_indicator_price_consumers import PRICE_PATTERN, _frame

_A = 2**63
_NAN = math.nan


def _assert_values(series: pl.Series, expected: list[float | None], *, dtype: pl.DataType = pl.Float64) -> None:
    assert series.dtype == dtype
    assert series.is_null().to_list() == [value is None for value in expected]
    assert series.is_nan().fill_null(False).to_list() == [value is not None and math.isnan(value) for value in expected]
    np.testing.assert_allclose(
        series.to_numpy(), [_NAN if value is None else value for value in expected], rtol=5e-15, atol=0
    )


def _movement_windows(prices: list[int], length: int, drift: int) -> tuple[list[float | None], list[float | None]]:
    er: list[float | None] = []
    vhf: list[float | None] = []
    for row, value in enumerate(prices):
        if row < length + drift - 1:
            er.append(None)
            vhf.append(None)
            continue
        trailing = prices[row - length + 1 : row + 1]
        steps = sum(abs(prices[index] - prices[index - drift]) for index in range(row - length + 1, row + 1))
        er.append(float(Fraction(abs(value - prices[row - length]), steps)) if steps else _NAN)
        vhf.append(float(Fraction(max(trailing) - min(trailing), steps)) if steps else _NAN)
    return er, vhf


@pytest.mark.parametrize(
    "dtype,prices",
    [
        (pl.Int8, [-75, 110, 71, 97, -70, -62]),
        (pl.UInt8, [240, 3, 200, 21, 21, 24]),
        (pl.Int16, [32767, -32768, 4, -32767, -32767, -32767]),
        (pl.UInt16, [65535, 1, 32000, 3, 65534, 0]),
        (pl.Int32, [2**31 - 1, -(2**31), 30, 10, -1, 1]),
        (pl.UInt32, [2**32 - 1, 1, 2**32 - 1, 0, 5, 0]),
        (pl.Int64, [-_A, _A - 1, -_A + 1, _A - 2, 0, _A - 3]),
        (pl.UInt64, [_A + 1, _A + 4, _A + 2, 0, 2**64 - 1, 0]),
    ],
)
@pytest.mark.parametrize("drift,offset", [(1, 0), (2, -1), (1, 1)])
def test_native_movement_ratios_keep_exact_ranges_and_window_sums(
    dtype: pl.DataType, prices: list[int], drift: int, offset: int
) -> None:
    frame = pl.Series("close", prices, dtype=dtype).to_frame()
    expressions = [ti.er("close", 2, drift, offset), ti.vhf("close", 2, drift, offset)]
    query = frame.lazy().select(expressions)
    assert query.collect_schema() == pl.Schema({"ER_2": pl.Float64, "VHF_2": pl.Float64})
    result = query.collect()
    assert frame.select(expressions).equals(result)
    for output, expected in zip(result, _movement_windows(prices, 2, drift), strict=True):
        shifted = [expected[row - offset] if 0 <= row - offset < len(prices) else None for row in range(len(prices))]
        _assert_values(output, shifted)


def test_imi_widens_mixed_signedness_before_ordering_and_window_sums() -> None:
    opens = [-_A, _A - 1, None, 0]
    closes = [2**64 - 1, 0, 6, None]
    frame = pl.DataFrame([pl.Series("open", opens, dtype=pl.Int64), pl.Series("close", closes, dtype=pl.UInt64)])
    query = frame.lazy().select(ti.imi("open", "close", 2))
    assert query.collect_schema() == pl.Schema({"IMI_2": pl.Float64})
    exact = float(Fraction(100 * (3 * _A - 1), 4 * _A - 2))
    _assert_values(query.collect().to_series(), [None, exact, 0.0, _NAN])


def test_imi_audit_bodies_and_missing_comparisons_keep_known_zero() -> None:
    source = _frame(list(PRICE_PATTERN * 2))
    frame = source.with_columns(pl.when(pl.int_range(pl.len()) == 2).then(None).otherwise(pl.col("open")).alias("open"))
    expr = ti.imi("open", "close", 2)
    result = frame.select(expr).to_series()
    assert result.name == "IMI_2"
    _assert_values(result[:3], [None, float(Fraction(2700, 219)), 100.0])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("ln", [False, True])
def test_chop_uses_exact_range_between_original_integer_rolling_extrema(requested: bool, ln: bool) -> None:
    prices = list(PRICE_PATTERN * 5)
    frame = _frame(prices)
    highs, lows, _, closes = [list(column) for column in zip(*prices, strict=True)]
    expected = []
    for row in range(4, len(prices)):
        start = row - 2
        ranges = [
            max(highs[index] - lows[index], abs(highs[index] - closes[index - 1]), abs(lows[index] - closes[index - 1]))
            for index in range(start, row + 1)
        ]
        span = max(highs[start : row + 1]) - min(lows[start : row + 1])
        expected.append(100 * math.log(sum(ranges) / span) / math.log(3))
    query = frame.lazy().select(ti.chop("high", "low", "close", 3, ln=ln, talib=requested))
    assert query.collect_schema() == pl.Schema({f"CHOP{'ln' if ln else ''}_3_1_100.0": pl.Float64})
    result = query.collect().to_series()
    _assert_values(result[4:], expected)


@pytest.mark.parametrize("everget", [False, True])
def test_ulcer_index_widens_drawdown_and_keeps_rms_scaling(everget: bool) -> None:
    frame = pl.Series("close", [127, -128, -128, 127], dtype=pl.Int8).to_frame()
    result = frame.lazy().select(ti.ui("close", 2, scalar=-100.0, everget=everget)).collect().to_series()
    assert result.name == ("UIe_2" if everget else "UI_2")
    warmup = [_NAN, _NAN] if everget and Imports["talib"] else [None, None]
    value = 25500 / 127 / (2 if everget else math.sqrt(2))
    _assert_values(result, [*warmup, value, 0.0])


def test_ulcer_index_large_finite_scale_after_rms_stays_finite() -> None:
    frame = pl.Series("close", [2, 1, 1], dtype=pl.Int8).to_frame()
    result = frame.select(ti.ui("close", 2, scalar=1e308)).to_series()
    _assert_values(result, [None, None, 1e308 / (2 * math.sqrt(2))])


@pytest.mark.parametrize("scale", [100.0, -100.0, math.ldexp(100.0, -408), math.ldexp(100.0, 395)])
@pytest.mark.parametrize("everget", [False, True])
def test_ulcer_index_keeps_finite_ordered_rolling_results(scale: float, everget: bool) -> None:
    if everget:
        frame = pl.Series("close", [7, 3, 1, 2, 3], dtype=pl.Int8).to_frame()
        expected = [
            float.fromhex("0x1.5f38827f4c9c4p+5"),
            float.fromhex("0x1.0aaaaaaaaaaabp+5"),
            0.0,
        ]
        first = 2
    else:
        frame = pl.Series("close", [1, 3, -7, -(2**28), -7, -(2**30), 1, 1, 2, 1], dtype=pl.Int32).to_frame()
        expected = [
            float.fromhex("0x1.089e33f38d846p+33"),
            float.fromhex("0x1.c924921724927p+32"),
            float.fromhex("0x1.c924921724925p+32"),
            25.0,
        ]
        first = 6
    warmup = _NAN if everget and Imports["talib"] else None
    values = [warmup] * first + [value * (abs(scale) / 100.0) for value in expected]
    _assert_ulcer_public_routes(frame, scale, 2 if everget else 4, everget, values)


def _assert_ulcer_public_routes(
    frame: pl.DataFrame, scale: float, length: int, everget: bool, expected: list[float | None]
) -> None:
    expr = ti.ui("close", length, scalar=scale, everget=everget)
    schema = pl.Schema({f"UI{'e' if everget else ''}_{length}": pl.Float64})
    query = frame.lazy().select(expr)
    assert query.collect_schema() == schema
    for result in [frame.select(expr), query.collect()]:
        assert result.schema == schema
        assert [value.hex() if value is not None else None for value in result.to_series()] == [
            value.hex() if value is not None else None for value in expected
        ]


@pytest.mark.parametrize("scale", [1e-300, -1e-300, math.ldexp(1.0, -1021), math.ulp(0.0)])
@pytest.mark.parametrize("everget", [False, True])
def test_ulcer_index_keeps_small_scale_square_underflow(scale: float, everget: bool) -> None:
    frame = pl.Series("close", [2, 1, 1], dtype=pl.Int8).to_frame()
    warmup = _NAN if everget and Imports["talib"] else None
    _assert_ulcer_public_routes(frame, scale, 2, everget, [warmup, warmup, 0.0])


@pytest.mark.parametrize("everget", [False, True])
def test_ulcer_index_large_scale_keeps_singular_and_missing_masks(everget: bool) -> None:
    frame = pl.Series("close", [0, -1, 1, 1, 1, None, 2, 2, 2], dtype=pl.Int8).to_frame()
    expected = (
        [_NAN, _NAN, math.inf, *([_NAN] * 6)]
        if everget and Imports["talib"]
        else [None, None, math.inf, 0.0, 0.0, None, None, None, 0.0]
    )
    _assert_ulcer_public_routes(frame, 1e308, 2, everget, expected)


@pytest.mark.parametrize("scale", [-0.0, 0.0])
def test_everget_ulcer_index_zero_scale_retains_singular_recovery(scale: float) -> None:
    frame = pl.Series("close", [0, -1, 1, 1, 1, 1], dtype=pl.Int8).to_frame()
    result = frame.select(ti.ui("close", 2, scalar=scale, everget=True)).to_series()
    expected = [_NAN, _NAN, _NAN, 0.0, 0.0, 0.0] if Imports["talib"] else [None, None, _NAN, 0.0, 0.0, 0.0]
    _assert_values(result, expected)
    assert all(value.hex() == (0.0).hex() for value in result[-3:])


@pytest.mark.parametrize("dtype,prices", [(pl.Int8, [-75, 110, 71]), (pl.Int64, [-_A, 0, _A - 1])])
@pytest.mark.parametrize("offset,signal_offset", [(0, 0), (1, -1), (-1, 0)])
def test_inverse_fisher_exact_center_and_shifted_fields(
    dtype: pl.DataType, prices: list[int], offset: int, signal_offset: int
) -> None:
    frame = pl.Series("close", prices, dtype=dtype).to_frame()
    expr = ti.ifisher("close", signal_offset=signal_offset, offset=offset)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"INVFISHER_1.0": pl.Float64, "INVFISHERs_1.0": pl.Float64})
    mn, mx = min(prices), max(prices)
    expected = [math.tanh(float(Fraction(2 * price - mn - mx, 2 * (mx - mn)))) for price in prices]
    for shift in (offset, signal_offset):
        expected = [expected[row - shift] if 0 <= row - shift < len(prices) else None for row in range(len(prices))]
    for output in query.collect():
        _assert_values(output, expected)


@pytest.mark.parametrize(
    "amp,expected", [(1000.0, [-1.0, 0.0, _NAN]), (math.inf, [-1.0, _NAN, _NAN]), (-0.0, [0.0] * 3)]
)
def test_inverse_fisher_preserves_exp_overflow_and_exact_positive_zero(amp: float, expected: list[float]) -> None:
    frame = pl.Series("close", [0, 1, 2], dtype=pl.Int8).to_frame()
    result = frame.select(ti.ifisher("close", amp=amp, signal_offset=0))
    for column in result:
        _assert_values(column, expected)
        assert not any(math.copysign(1, value) < 0 for value in column if value == 0)


@pytest.mark.parametrize("scale", [100.0, -100.0, math.inf, -math.inf, _NAN])
@pytest.mark.parametrize("everget", [False, True])
def test_ulcer_index_keeps_peak_zero_exceptional_order_for_nonzero_scales(scale: float, everget: bool) -> None:
    frame = pl.Series("close", [0, -1, 1, 1, 1, 1, 1], dtype=pl.Int8).to_frame()
    expr = ti.ui("close", 2, scalar=scale, everget=everget)
    result = frame.select(expr).to_series()
    reference = frame.cast(pl.Float64).select(expr).to_series()
    _assert_values(result, reference.to_list())
