"""Public Wilder RSI and legacy RSI consumer coverage."""

import math
from decimal import Decimal
from fractions import Fraction
from random import Random
from sys import float_info

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.maps import Imports
from tests._talib_reference import flat_rsi_reference

_NAN = math.nan
_TINY = math.ulp(0.0)
_MAX = float_info.max
_HAND = [10, 12, 11, 14, 14, 13, 16]
_HAND_RSI = [_NAN, _NAN, _NAN, 250 / 3, 250 / 3, 2000 / 33, 12100 / 147]
_CONSUMER_PRICES = [*map(float, _HAND), 12.0, 15.0, 11.0, 15.0, 13.0, 17.0, 12.0, 19.0, 13.0, 17.0, 15.0]
_QQE_FIELDS = ("QQE_3_2_4.236", "QQE_3_2_4.236_RSIMA", "QQEl_3_2_4.236", "QQEs_3_2_4.236")
_STOCH_FIELDS = ("STOCHRSIk_3_3_2_2", "STOCHRSId_3_3_2_2")


def _assert_values(result: pl.Series, expected: list[float | None], *, rtol: float = 2e-14) -> None:
    assert result.dtype == pl.Float64
    assert result.is_null().to_list() == [value is None for value in expected]
    assert result.is_nan().fill_null(False).to_list() == [value is not None and math.isnan(value) for value in expected]
    np.testing.assert_allclose(
        result.to_numpy(), [math.nan if value is None else value for value in expected], rtol=rtol, atol=0
    )


def _explicit_weights(prices: list[int | float | None], length: int, scalar: float) -> list[float]:
    """Evaluate each finite run independently with rational geometric weights."""
    history: list[Fraction] = []
    result: list[float] = []
    decay = Fraction(length - 1, length)
    for price in prices:
        if price is None or not math.isfinite(price):
            history.clear()
        else:
            history.append(Fraction(price))
        if len(history) <= length:
            result.append(math.nan)
            continue

        changes = [price - previous for price, previous in zip(history[1:], history[:-1], strict=True)]
        age = len(changes) - length
        weights = [decay**age] * length + [decay**remaining for remaining in range(age - 1, -1, -1)]
        gains = sum(max(change, 0) * weight for change, weight in zip(changes, weights, strict=True))
        losses = sum(max(-change, 0) * weight for change, weight in zip(changes, weights, strict=True))
        result.append(float(Fraction(scalar) * gains / (gains + losses)) if gains or losses else scalar / 2)
    return result


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("flag", [True, np.bool_(True)])
def test_wilder_hand_seed_and_recursive_values(requested: bool, flag: bool | np.bool_) -> None:
    frame = pl.DataFrame({"close": _HAND})
    expr = ti.rsi("close", np.int64(3), 100, "RMa", requested, 0, wilder=flag)
    result = frame.select(expr).to_series()
    assert result.name == "RSI_3_wilder"
    _assert_values(result, _HAND_RSI)
    assert _HAND_RSI[3:] == _explicit_weights(_HAND, 3, 100.0)[3:]
    assert frame.lazy().select(expr).collect_schema() == pl.Schema({"RSI_3_wilder": pl.Float64})
    assert frame.lazy().select(expr).collect().to_series().equals(result)


@pytest.mark.parametrize("requested", [False, True])
def test_legacy_seed_flat_values_and_explicit_false_keep_positional_contract(requested: bool) -> None:
    frame = pl.DataFrame({"close": _HAND, "flat": [4.0] * len(_HAND)})
    result = frame.select(ti.rsi("close", 3, 100.0, "rma", requested, 0)).to_series()
    flat = frame.select(ti.rsi("flat", 3, talib=requested)).to_series()
    assert result.name == flat.name == "RSI_3"
    if requested and Imports["talib"]:
        _assert_values(result, _HAND_RSI)
        _assert_values(flat, [_NAN] * 3 + [flat_rsi_reference()] * 4)
    else:
        _assert_values(result, [_NAN, 100.0, 400 / 7, 3500 / 41, 3500 / 41, 400 / 7, 100900 / 1219])
        _assert_values(flat, [_NAN] * 7)

    shifted = frame.select(ti.rsi("close", 3, 25.0, "rma", requested, -1)).to_series()
    for flag in (False, np.bool_(False)):
        explicit = frame.select(ti.rsi("close", 3, 25.0, "rma", requested, -1, wilder=flag)).to_series()
        assert explicit.equals(shifted)
    assert shifted.name == "RSI_3" and shifted[-1] is None


def test_wilder_flag_is_keyword_only() -> None:
    with pytest.raises(TypeError, match="positional"):
        ti.rsi("close", 3, 100.0, "rma", False, 0, True)


@pytest.mark.parametrize("flag", [0, 1, np.int64(1), "true", None])
def test_wilder_flag_rejects_nonbooleans(flag: int | np.integer | str | None) -> None:
    with pytest.raises(TypeError, match="wilder.*boolean"):
        ti.rsi("close", wilder=flag)


@pytest.mark.parametrize("mode", ["ema", "sma", "rma "])
def test_wilder_rejects_conflicting_smoothers(mode: str) -> None:
    with pytest.raises(ValueError, match="mamode.*rma"):
        ti.rsi("close", mamode=mode, wilder=True)


@pytest.mark.parametrize("mode", [None, 1, True])
def test_wilder_rejects_nonstring_smoothers(mode: int | None) -> None:
    with pytest.raises(TypeError, match="mamode"):
        ti.rsi("close", mamode=mode, wilder=True)


@pytest.mark.parametrize(
    "length",
    [-1, np.int32(0), True, np.bool_(True), 1.0, "3", np.timedelta64(3, "ns"), np.timedelta64("NaT", "ns")],
)
def test_wilder_length_requires_a_positive_count(length: int | np.generic | float | str) -> None:
    with pytest.raises(ValueError, match="length"):
        ti.rsi("close", length=length, wilder=True)


@pytest.mark.parametrize(
    "scalar",
    [True, np.bool_(False), np.timedelta64(1, "ns"), 1 + 0j, "2", Decimal("2"), math.nan, math.inf, -math.inf, 10**400],
)
def test_wilder_scalar_requires_a_finite_float64_real(
    scalar: int | float | complex | str | np.generic | Decimal,
) -> None:
    with pytest.raises((TypeError, ValueError), match="scalar"):
        ti.rsi("close", scalar=scalar, wilder=True)


@pytest.mark.parametrize("gap", [None, _NAN, math.inf, -math.inf])
def test_wilder_restarts_after_unavailable_rows_without_bridging(gap: float | None) -> None:
    prices = [gap, 10.0, 12.0, 11.0, gap, 14.0, 14.0, 13.0, 16.0, gap, gap, 1.0, 1.0, 1.0, 1.0, gap]
    expected = [_NAN] * len(prices)
    expected[8] = 75.0
    expected[14] = 50.0
    result = pl.DataFrame({"close": prices}).select(ti.rsi("close", length=3, wilder=True)).to_series()
    _assert_values(result, expected)


@pytest.mark.parametrize("offset", [-20, -1, 0, 1, 20])
def test_wilder_offsets_pad_true_nulls_after_numeric_nan_warmup(offset: int) -> None:
    frame = pl.DataFrame({"close": _HAND})
    result = frame.select(ti.rsi("close", length=3, offset=offset, wilder=True)).to_series()
    expected = [_HAND_RSI[row - offset] if 0 <= row - offset < len(_HAND) else None for row in range(len(_HAND))]
    assert result.name == "RSI_3_wilder"
    _assert_values(result, expected)


@pytest.mark.parametrize(
    "prices,length,scalar,expected",
    [
        ([0, 1, 1, 0, 0], 1, 100.0, [_NAN, 100.0, 50.0, 0.0, 50.0]),
        ([1, 1, 1, 1, 2, 2, 2, None, 5, 5, 5, 5], 3, 10.0, [_NAN] * 3 + [5.0, 10.0, 10.0, 10.0] + [_NAN] * 4 + [5.0]),
        ([1, 2, 3, 4, 4, 4], 3, -10.0, [_NAN] * 3 + [-10.0] * 3),
        ([4, 3, 2, 1, 1, 1], 3, -10.0, [_NAN] * 3 + [0.0] * 3),
        (_HAND, 3, 0.0, [_NAN] * 3 + [0.0] * 4),
        ([0, 1], np.uint64(2**64 - 1), 100.0, [_NAN] * 2),
    ],
)
def test_wilder_flat_rules_one_sided_movements_and_scale(
    prices: list[int | None], length: int | np.uint64, scalar: float, expected: list[float]
) -> None:
    frame = pl.DataFrame({"close": prices})
    result = frame.select(ti.rsi("close", length, scalar, wilder=True)).to_series()
    _assert_values(result, expected)


@pytest.mark.parametrize(
    "dtype,prices",
    [
        (pl.Float64, []),
        (pl.UInt64, []),
        (pl.Null, []),
        (pl.Float64, [None] * 4),
        (pl.UInt64, [None] * 4),
        (pl.Null, [None] * 4),
        (pl.Float64, [1, 2]),
        (pl.UInt64, [1, 2]),
    ],
)
def test_wilder_empty_and_unseeded_typed_batches(prices: list[int | None], dtype: pl.DataType) -> None:
    frame = pl.Series("close", prices, dtype=dtype).to_frame()
    query = frame.lazy().select(ti.rsi("close", length=3, wilder=True))
    assert query.collect_schema() == pl.Schema({"RSI_3_wilder": pl.Float64})
    _assert_values(query.collect().to_series(), [_NAN] * len(prices))


@pytest.mark.parametrize(
    "dtype,prices",
    [
        (pl.UInt64, [2**63 + price for price in _HAND]),
        (pl.Int64, [-(2**63), 2**63 - 1, -(2**63), 1, -1]),
        (pl.UInt64, [0, 2**64 - 1, 0, 2**64 - 2]),
        (pl.Int8, [-128, 127, -128, 127, 3]),
        (pl.UInt8, [0, 255, 0, 255, 3]),
    ],
)
def test_wilder_forms_integral_price_changes_before_float_conversion(dtype: pl.DataType, prices: list[int]) -> None:
    frame = pl.Series("close", prices, dtype=dtype).to_frame()
    result = frame.select(ti.rsi("close", length=2, wilder=True)).to_series()
    _assert_values(result, _explicit_weights(prices, 2, 100.0))


def test_wilder_nullable_uint64_exact_adjacent_moves_reset_across_chunks() -> None:
    moves = [0, 1, 0, 2, None, 3, 4, 3, 5]
    prices = [None if move is None else 2**63 + move for move in moves]
    close = pl.Series("close", prices, dtype=pl.UInt64)
    frame = pl.concat([close[:2].to_frame(), close[2:6].to_frame(), close[6:].to_frame()], rechunk=False)
    assert frame.n_chunks() == 3
    query = frame.lazy().select(ti.rsi("close", length=3, wilder=True))
    assert query.collect_schema() == pl.Schema({"RSI_3_wilder": pl.Float64})
    result = query.collect().to_series()
    assert frame.select(ti.rsi("close", length=3, wilder=True)).to_series().equals(result)
    _assert_values(result, [_NAN, _NAN, _NAN, 75.0, _NAN, _NAN, _NAN, _NAN, 75.0])


@pytest.mark.parametrize(
    "dtype,prices",
    [
        (pl.Float32, [10.0, 12.0, 11.0, 14.0, 14.0]),
        (pl.Float64, [10.0, 12.0, 11.0, 14.0, 14.0]),
        (
            pl.Decimal(scale=2),
            [
                Decimal("1.02"),
                Decimal("1.08"),
                Decimal("1.10"),
                None,
                Decimal("1.05"),
                Decimal("1.02"),
                Decimal("1.08"),
            ],
        ),
        (pl.Int128, [2**70 + 2**18 * price for price in _HAND]),
        (pl.UInt128, [2**70 + price for price in _HAND]),
    ],
)
def test_wilder_noneligible_price_inputs_follow_float64_semantics(
    dtype: pl.DataType, prices: list[int | float | Decimal | None]
) -> None:
    source = pl.Series("close", prices, dtype=dtype)
    result = source.to_frame().select(ti.rsi("close", length=2, wilder=True)).to_series()
    _assert_values(result, _explicit_weights(source.cast(pl.Float64).to_list(), 2, 100.0))


@pytest.mark.parametrize(
    "prices,scalar,expected",
    [
        ([_MAX, -_MAX, _MAX, 0.0], 100.0, [_NAN, _NAN, 50.0, 100 / 3]),
        ([0.0, _TINY, 0.0, 2 * _TINY], 100.0, [_NAN, _NAN, 50.0, 250 / 3]),
        ([_MAX, 0.0, _TINY], _MAX, [_NAN, _NAN, _TINY]),
        ([_MAX, 0.0, _TINY], -_MAX, [_NAN, _NAN, -_TINY]),
        ([-_MAX, _MAX, 0.0], _MAX, [_NAN, _NAN, 2 * (_MAX / 3)]),
        ([-_MAX, _MAX, _MAX, 0.0], _MAX, [_NAN, _NAN, _MAX, _MAX / 2]),
    ],
)
def test_wilder_extreme_changes_and_scalar_stay_in_range(
    prices: list[float], scalar: float, expected: list[float]
) -> None:
    result = pl.DataFrame({"close": prices}).select(ti.rsi("close", 2, scalar, wilder=True)).to_series()
    _assert_values(result, expected)
    _assert_values(result, _explicit_weights(prices, 2, scalar))
    assert all(abs(value) <= abs(scalar) for value in result[2:])


@pytest.mark.parametrize("scalar", [100.0, _MAX])
def test_wilder_long_flat_suffix_preserves_score_and_ages_state(scalar: float) -> None:
    prices = [0.0, 1.0, 0.0, 2.0] + [2.0] * 2000 + [1.0]
    result = pl.DataFrame({"close": prices}).select(ti.rsi("close", 3, scalar, wilder=True)).to_series()
    assert result[:3].is_nan().all()
    assert result[3] == pytest.approx(0.75 * scalar, rel=1e-14)
    assert result[3:-1].to_list() == [result[3]] * 2001
    expected = 0.0 if scalar == 100.0 else 2.3617147622114833e-44
    assert result[-1] == pytest.approx(expected, rel=3e-13, abs=0.0)


@pytest.mark.parametrize("count", [1024, 8192])
@pytest.mark.parametrize("large_first", [False, True])
def test_wilder_seed_sums_unit_moves_exactly_in_either_order(count: int, large_first: bool) -> None:
    initial_loss, large_gain = 2**57, 2**53
    unit_moves, large_move = [1, 0] * count, [large_gain, 0]
    prices = [initial_loss, 0] + (large_move + unit_moves if large_first else unit_moves + large_move)
    length = len(prices) - 1
    gain = large_gain + count
    expected = float(Fraction(100 * gain, initial_loss + 2 * gain))
    frame = pl.Series("close", prices, dtype=pl.UInt64).to_frame()
    result = frame.select(ti.rsi("close", length, wilder=True)).to_series()
    assert result.null_count() == 0 and len(result) == len(prices)
    assert result[:-1].is_nan().all()
    assert result[-1].hex() == expected.hex()


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_wilder_seed_keeps_odd_integer_changes_above_float64_precision(sign: float) -> None:
    prices = [2**63 - 2, 0, 1]
    scalar = math.ldexp(sign * _TINY, 62)
    frame = pl.Series("close", prices, dtype=pl.UInt64).to_frame()
    result = frame.select(ti.rsi("close", 2, scalar, wilder=True)).to_series()
    assert result.null_count() == 0 and result[:2].is_nan().all()
    assert result[-1].hex() == (sign * _TINY).hex()


@pytest.mark.parametrize("length,flat_changes,scalar", [(73, 50_000, _MAX), (1197, 8192, 100.0)])
def test_wilder_decay_uses_exact_rational_weight_across_long_flats(
    length: int, flat_changes: int, scalar: float
) -> None:
    prices = [0.0] * length + [1.0] * (flat_changes + 1) + [0.0]
    new_run = [None, *([0.0] * (length - 1)), 1.0, 0.0]
    frame = pl.DataFrame({"close": prices + new_run})
    result = frame.select(ti.rsi("close", length, scalar, wilder=True)).to_series()
    assert result.null_count() == 0 and len(result) == len(frame)
    assert result[:length].is_nan().all()
    assert result[length : len(prices) - 1].to_list() == [scalar] * (flat_changes + 1)

    gain = (length - 1) ** (flat_changes + 1)
    expected = float(Fraction(scalar) * Fraction(gain, gain + length ** (flat_changes + 1)))
    assert result[len(prices) - 1] == pytest.approx(expected, rel=3e-13, abs=0.0)
    assert result[len(prices) : -1].is_nan().all()
    assert result[-1].hex() == (scalar / 2).hex()


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize(
    "prices,length,scale,last",
    [
        ([math.nextafter(200.0, -math.inf), 0.0, 0.0, _TINY], 3, 100.0, _TINY),
        ([200.0, 0.0, 3 * _TINY], 2, 100.0, _TINY),
        ([0.0, 3.0, 0.0, 4.0], 3, 5 * _TINY, 4 * _TINY),
        ([math.nextafter(400.0, -math.inf), 0.0, 0.0, _TINY], 2, 100.0, _TINY),
        ([400.0, 0.0, 0.0, _TINY], 2, 100.0, 0.0),
        ([0.0, 0.0, 0.0, 2.0, 1.0], 2, _TINY, 0.0),
        ([1.0, 1.0, 1.0, 1.0], 3, _TINY, 0.0),
        ([1.0, 1.0, 1.0, 1.0], 3, 3 * _TINY, 2 * _TINY),
        ([0.0, 0.0, 1.0], 2, _TINY, _TINY),
    ],
)
def test_wilder_seed_and_exact_prefix_round_once_including_signed_subnormals(
    prices: list[float], length: int, scale: float, last: float, sign: float
) -> None:
    frame = pl.DataFrame({"close": prices})
    result = frame.select(ti.rsi("close", length, sign * scale, wilder=True)).to_series()
    assert result.null_count() == 0 and result[:length].is_nan().all()
    assert result[-1].hex() == (sign * last).hex()


def test_wilder_loss_only_returns_positive_zero_even_for_negative_scale() -> None:
    frame = pl.DataFrame({"close": [3.0, 2.0, 1.0, 0.0]})
    result = frame.select(ti.rsi("close", 2, -_TINY, wilder=True)).to_series()
    assert result[:2].is_nan().all()
    assert [value.hex() for value in result[2:]] == [(0.0).hex()] * 2


def _rational_scores(prices: list[int | float | None], length: int, scalar: float) -> list[Fraction | None]:
    """Independently compute the actual Wilder averages as exact rationals."""
    zero = Fraction(0)
    decay = Fraction(length - 1, length)
    gain = loss = zero
    previous: Fraction | None = None
    changes = 0
    result: list[Fraction | None] = []
    for price in prices:
        if price is None or not math.isfinite(price):
            gain = loss = zero
            previous = None
            changes = 0
            result.append(None)
            continue
        value = Fraction(price)
        if previous is None:
            previous = value
            result.append(None)
            continue
        change = value - previous
        previous = value
        changes += 1
        if changes > length:
            gain *= decay
            loss *= decay
        gain += max(change, zero) / length
        loss += max(-change, zero) / length
        if changes < length:
            result.append(None)
        else:
            result.append(Fraction(scalar) * gain / (gain + loss) if gain or loss else Fraction(scalar) / 2)
    return result


def _assert_recursive_rounding(actual: float, exact: Fraction) -> None:
    reference = float(exact)
    if actual.hex() == reference.hex():
        return
    assert math.copysign(1.0, actual) == math.copysign(1.0, reference)
    assert math.nextafter(actual, reference) == reference
    midpoint = (Fraction(actual) + Fraction(reference)) / 2
    assert abs(exact - midpoint) < Fraction(_TINY) / 32


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_wilder_long_recursive_midpoint_has_only_the_approved_signed_ambiguity(sign: float) -> None:
    prices = [0.0, 0.0, 1.0] + [1.0] * 2500 + [3.0, 2.0]
    scalar = sign * _TINY
    frame = pl.DataFrame({"close": prices})
    result = frame.select(ti.rsi("close", 2, scalar, wilder=True)).to_series()
    assert result[:2].is_nan().all() and result.null_count() == 0
    assert [value.hex() for value in result[2:-1]] == [scalar.hex()] * (len(prices) - 3)

    exact = _rational_scores(prices, 2, scalar)[-1]
    assert exact is not None
    assert 0 < abs(exact) - Fraction(_TINY) / 2 < Fraction(_TINY) / 32
    assert float(exact).hex() == scalar.hex()
    _assert_recursive_rounding(result[-1], exact)


@pytest.mark.parametrize("length,scalar", [(2, _TINY), (3, -100.0), (11, _MAX)])
@pytest.mark.parametrize("mixed_exponents", [False, True])
def test_wilder_post_conversion_rounding_and_prefix_independence(
    length: int, scalar: float, mixed_exponents: bool
) -> None:
    rng = Random(994)
    universe = [0.0, 1.0, -2.0, 3.0, 7.0, 13.0]
    if mixed_exponents:
        universe += [-_MAX, _MAX, _TINY, -2 * _TINY, 1e160, -1e-180]
    prices = [rng.choice(universe) for _ in range(810)]
    frame = pl.DataFrame({"close": prices + [-_MAX, _MAX, None, 0.0]})
    expr = ti.rsi("close", length, scalar, wilder=True)
    prefix = frame.head(len(prices)).select(expr).to_series()
    result = frame.lazy().select(expr).collect().to_series()
    assert [value.hex() for value in result[: len(prices)]] == [value.hex() for value in prefix]
    assert result.null_count() == 0
    for actual, exact in zip(result, _rational_scores(frame["close"].to_list(), length, scalar), strict=True):
        if exact is None:
            assert math.isnan(actual)
        else:
            _assert_recursive_rounding(actual, exact)


@pytest.mark.parametrize("seed", [7, 40, 89])
def test_wilder_randomized_signed_prices_match_explicit_geometric_weights(seed: int) -> None:
    rng = Random(seed)
    for length in (1, 2, 7, 15):
        prices = [None if row in (11, 12, 51) else rng.randint(-35, 35) for row in range(80)]
        scalar = -23.0 if length % 2 else 100.0
        frame = pl.DataFrame({"close": prices})
        result = frame.select(ti.rsi("close", length, scalar, wilder=True)).to_series()
        _assert_values(result, _explicit_weights(prices, length, scalar))


def test_wilder_grouped_stocks_have_independent_windows() -> None:
    other = [5, 4, 2, 2, 1, 1, 2]
    frame = pl.DataFrame(
        {"stock": ["A", "B"] * 7, "close": [p for pair in zip(_HAND, other, strict=True) for p in pair]}
    )
    query = frame.lazy().with_columns(ti.rsi(pl.col("close"), length=3, wilder=True).over("stock"))
    assert query.collect_schema() == pl.Schema({"stock": pl.String, "close": pl.Int64, "RSI_3_wilder": pl.Float64})
    result = query.collect()
    _assert_values(result.filter(pl.col("stock") == "A")["RSI_3_wilder"], _HAND_RSI)
    _assert_values(result.filter(pl.col("stock") == "B")["RSI_3_wilder"], _explicit_weights(other, 3, 100.0))


@pytest.mark.skipif(not Imports["talib"], reason="requires installed TA-Lib")
def test_opt_in_bypasses_c_and_legacy_still_uses_pinned_c(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    source = np.array(_CONSUMER_PRICES)
    period = 3
    actual = talib.RSI
    expected = actual(source, timeperiod=period)
    calls: list[int] = []

    def spy(values: NDArray[np.float64], *, timeperiod: int) -> NDArray[np.float64]:
        calls.append(timeperiod)
        return actual(values, timeperiod=timeperiod)

    frame = pl.DataFrame({"close": source})
    monkeypatch.setattr(talib, "RSI", spy)
    _assert_values(frame.select(ti.rsi("close", period)).to_series(), expected.tolist())
    assert calls == [period]

    def reject(values: NDArray[np.float64], *, timeperiod: int) -> NDArray[np.float64]:
        pytest.fail("Wilder mode called TA-Lib RSI")

    monkeypatch.setattr(talib, "RSI", reject)
    for request in (False, True):
        _assert_values(frame.select(ti.rsi("close", period, talib=request, wilder=True)).to_series(), expected.tolist())


def test_wilder_names_and_aliases_work_through_public_entry_points() -> None:
    frame = pl.DataFrame({"close": _HAND})
    legacy = ti.rsi("close", length=3, talib=False)
    wilder = ti.rsi("close", length=3, wilder=True)
    scaled = ti.rsi("close", length=3, scalar=np.float32(10.0), wilder=True)
    names = ["RSI_3", "RSI_3_wilder", "RSI_3_wilder_scalar10"]
    result = frame.select(legacy, wilder, scaled)
    assert result.columns == names
    assert frame.select(pl.struct(legacy, wilder, scaled).alias("signals")).unnest("signals").equals(result)
    assert frame.ti.rsi(length=3, scalar=10, wilder=True).equals(result.select(names[2]))
    assert frame.ti.rsi(length=3, scalar=Fraction(10), wilder=True, append=True).equals(
        frame.with_columns(result[names[2]])
    )
    labeled = ti.Study(name="named RSI", ti=[dict(kind="rsi", length=3, wilder=True, col_names=("signal",))])
    assert frame.ti.study(labeled, errors="raise")["signal"].equals(result[names[1]], check_names=False)
    tiny_name = frame.select(ti.rsi("close", 3, np.float64(1e-12), wilder=True)).columns
    assert tiny_name == ["RSI_3_wilder_scalar1e-12"]


# Literal values recorded on the slice parent for the oscillating close corpus.
_QQE_NATIVE_LINE = [_NAN, _NAN, 78.57142857142857] + [0.0] * 8 + [1.0689305298571412] + [14.648288910691662] * 6
_QQE_C_LINE = [_NAN] * 4 + [83.33333333333334] + [0.0] * 9 + [6.729655729864959] * 4
_QQE_NATIVE_AVERAGE = [_NAN] * 2 + [
    78.57142857142857,
    83.10104529616724,
    84.61091753774681,
    66.29887727448704,
    77.28146879890612,
    50.88812003171108,
    57.87223627748409,
    42.53666252847904,
    54.49255661255382,
    49.299031656265804,
    61.988179184427025,
    46.53231262373649,
    60.78932319842377,
    48.357276122018696,
    54.825067357673404,
    50.36061753628981,
]
_QQE_C_AVERAGE = [_NAN] * 4 + [
    83.33333333333334,
    68.18181818181817,
    77.60255617398474,
    51.97323609251487,
    58.477931962984165,
    43.11714491277581,
    54.776422041632344,
    49.52209711882785,
    62.08428351637099,
    46.619242867967834,
    60.82510582343008,
    48.38552107624364,
    54.84089871495793,
    50.37401427092748,
]
_STOCH_K = [_NAN] * 6 + [
    47.755102040816304,
    47.755102040816304,
    26.152293230711,
    26.152293230711,
    47.862174923180696,
    70.62438736678342,
    72.76221244360272,
    50.0,
    49.25821000606262,
    54.903626176570555,
    36.51000031842068,
    49.65002206667597,
]
_STOCH_D = [_NAN] * 7 + [
    47.755102040816304,
    36.95369763576365,
    26.152293230711003,
    37.00723407694585,
    59.24328114498206,
    71.69329990519307,
    61.38110622180136,
    49.62910500303131,
    52.08091809131659,
    45.70681324749562,
    43.08001119254833,
]


@pytest.mark.parametrize("requested", [False, True])
def test_legacy_rsi_consumers_keep_every_leaf_and_warmup(requested: bool) -> None:
    frame = pl.DataFrame({"close": _CONSUMER_PRICES})
    qqe = ti.qqe("close", 3, smooth=2, talib=requested)
    stoch = ti.stochrsi("close", 3, 3, 2, 2, talib=requested)
    study = frame.lazy().select(qqe, stoch)
    assert study.collect_schema() == pl.Schema(
        {
            "QQE_3_2_4.236": pl.Struct({name: pl.Float64 for name in _QQE_FIELDS}),
            "STOCHRSI": pl.Struct({name: pl.Float64 for name in _STOCH_FIELDS}),
        }
    )
    result = study.collect()
    assert result.equals(frame.select(qqe, stoch))
    assert result["QQE_3_2_4.236"].null_count() == result["STOCHRSI"].null_count() == 0
    result = result.unnest("QQE_3_2_4.236", "STOCHRSI")

    if requested and Imports["talib"]:
        qqe_values = [_QQE_C_LINE, _QQE_C_AVERAGE, [_NAN] * 5 + _QQE_C_LINE[5:]]
    else:
        qqe_values = [_QQE_NATIVE_LINE, _QQE_NATIVE_AVERAGE, [_NAN] * 3 + _QQE_NATIVE_LINE[3:]]
    expected = [*qqe_values, [_NAN] * len(frame), _STOCH_K, _STOCH_D]
    assert result.columns == list(_QQE_FIELDS + _STOCH_FIELDS)
    for actual, values in zip(result, expected, strict=True):
        _assert_values(actual, values, rtol=1e-13)


@pytest.mark.parametrize("requested", [False, True])
def test_wilder_study_entry_and_study_wide_filtering_keep_legacy_consumers(requested: bool) -> None:
    frame = pl.DataFrame({"close": _CONSUMER_PRICES})
    dependencies = [
        dict(kind="qqe", length=3, smooth=2),
        dict(kind="stochrsi", length=3, rsi_length=3, k=2, d=2),
        dict(kind="sma", close="RSI_3_wilder", length=2, col_names=("smooth_signal",)),
    ]
    per_entry = ti.Study(name="spec opt in", ti=[dict(kind="rsi", length=3, wilder=True), *dependencies])
    global_study = ti.Study(name="filtered opt in", ti=[dict(kind="rsi", length=3), *dependencies])
    actual = frame.ti.study(per_entry, errors="raise", talib=requested)
    assert frame.ti.study(global_study, errors="raise", talib=requested, wilder=True).equals(actual)
    signal = frame.select(ti.rsi("close", 3, wilder=True)).to_series()
    assert actual["RSI_3_wilder"].equals(signal)
    assert actual["smooth_signal"].equals(
        signal.to_frame().select(ti.sma("RSI_3_wilder", 2, talib=requested)).to_series(), check_names=False
    )
    qqe = frame.ti.qqe(length=3, smooth=2, talib=requested)
    stoch = frame.ti.stochrsi(length=3, rsi_length=3, k=2, d=2, talib=requested)
    assert actual.select(*qqe.columns).equals(qqe)
    assert actual.select(*stoch.columns).equals(stoch)


@pytest.mark.parametrize("kind", ["qqe", "stochrsi"])
def test_study_rejects_explicit_wilder_option_for_legacy_consumers(kind: str) -> None:
    frame = pl.DataFrame({"close": _CONSUMER_PRICES})
    study = ti.Study(name="unsupported opt in", ti=[dict(kind=kind, wilder=True)])
    with pytest.raises(TypeError, match="unexpected keyword argument 'wilder'"):
        frame.ti.study(study, errors="raise")
