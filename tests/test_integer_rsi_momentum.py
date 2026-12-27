"""Exact integer changes in legacy RSI, momentum smoothers, and their consumers."""

import math
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Never

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from numba.core.errors import TypingError

import polars_ti as ti
from polars_ti.maps import Imports
from tests._talib_reference import flat_rsi_reference
from tests.test_indicator_price_consumers import PRICE_PATTERN, _frame
from tests.test_integer_ohlc_oscillators import _values

_NAN = math.nan
_A = 2**63
_C = pytest.mark.skipif(not Imports["talib"], reason="requires installed TA-Lib")


def _prices(values: list[int | float | None], dtype: pl.DataType) -> pl.DataFrame:
    return pl.Series("close", values, dtype=dtype).to_frame()


def _translated(values: list[int | None], origin: int = _A) -> list[int | None]:
    return [None if value is None else origin + value for value in values]


def _check(
    frame: pl.DataFrame,
    expression: pl.Expr | list[pl.Expr],
    expected: dict[str, list[float | None]],
    *,
    outer: str | None = None,
) -> None:
    schema = pl.Schema(dict.fromkeys(expected, pl.Float64))
    if outer is not None:
        schema = pl.Schema({outer: pl.Struct(schema)})
    query = frame.lazy().select(expression)
    assert query.collect_schema() == schema
    for result in (frame.select(expression), query.collect(), query.collect(engine="streaming")):
        assert result.schema == schema
        if outer is not None:
            result = result.unnest(outer)
        for name, values in expected.items():
            _values(result[name], values)


def _native_rma_rsi(values: list[int | None], period: int) -> list[float]:
    """First-price update with the native zero lanes on missing changes."""
    gain = loss = Fraction(0)
    output = [_NAN]
    for previous, current in zip(values, values[1:], strict=False):
        change = 0 if previous is None or current is None else current - previous
        gain = (gain * (period - 1) + max(change, 0)) / period
        loss = (loss * (period - 1) + max(-change, 0)) / period
        output.append(float(100 * gain / (gain + loss)) if gain or loss else _NAN)
    return output


def _seeded_rsi(values: list[int], period: int) -> list[float]:
    """Independent exact recurrence on observed integer prices."""
    changes = [current - previous for previous, current in zip(values, values[1:], strict=False)]
    gain = Fraction(sum(max(change, 0) for change in changes[:period]), period)
    loss = Fraction(sum(max(-change, 0) for change in changes[:period]), period)
    result = [_NAN] * period
    for index in range(period - 1, len(changes)):
        if index >= period:
            gain = (gain * (period - 1) + max(changes[index], 0)) / period
            loss = (loss * (period - 1) + max(-changes[index], 0)) / period
        result.append(float(100 * gain / (gain + loss)) if gain or loss else 0.0)
    return result


@pytest.mark.parametrize(
    "values,dtype", [([127, -128, 127, 126], pl.Int8), ([_A + 1, _A + 4, None, _A + 2], pl.UInt64)]
)
def test_legacy_rsi_native_widens_deltas_before_gain_and_loss_split(
    values: list[int | None], dtype: pl.DataType
) -> None:
    _check(_prices(values, dtype), ti.rsi("close", 2, talib=False), {"RSI_2": _native_rma_rsi(values, 2)})


@_C
def test_legacy_rsi_c_uses_exact_wide_deltas_but_keeps_actual_seed_and_scale() -> None:
    import talib

    values = [1, 2, 5, 3, 7, 5, 6, 6, 6, 2, 10]
    expected = _seeded_rsi(values, 3)
    np.testing.assert_allclose(talib.RSI(np.array(values, dtype=np.float64), timeperiod=3), expected, rtol=5e-15)
    frame = _prices(_translated(values), pl.UInt64)
    _check(frame, ti.rsi("close", 3, scalar=37.0), {"RSI_3": [value * 0.37 for value in expected]})
    narrow = _prices(values, pl.UInt8)
    _check(narrow, ti.rsi("close", 3), {"RSI_3": expected})


@_C
@pytest.mark.parametrize("unstable", [0, 2])
def test_legacy_rsi_c_retains_prefix_gap_poisoning_and_unstable_skip(unstable: int) -> None:
    import talib

    values = [None, 1, 2, 2, 1, None, 3, 2, 1]
    prefix = [_NAN] * 3 + [100.0, 100 / 3] if unstable == 0 else [_NAN] * 5
    expected = prefix + [flat_rsi_reference()] * 4
    before = talib.get_unstable_period("RSI")
    try:
        talib.set_unstable_period("RSI", unstable)
        plain = _prices(values, pl.Float64)
        _values(pl.Series(talib.RSI(plain["close"].to_numpy(), timeperiod=2)), expected)
        _check(_prices(_translated(values), pl.UInt64), ti.rsi("close", 2), {"RSI_2": expected})
    finally:
        talib.set_unstable_period("RSI", before)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int64])
def test_legacy_rsi_scales_integer_finite_ratios_without_intermediate_overflow(
    requested: bool, dtype: pl.DataType
) -> None:
    accelerated = requested and Imports["talib"]
    expected = [_NAN, _NAN, 5e307] if accelerated else [_NAN, 0.0, 1e308 * (2 / 3)]
    _check(_prices([127, -128, 127], dtype), ti.rsi("close", 2, scalar=1e308, talib=requested), {"RSI_2": expected})


def test_rmi_splits_widened_direction_before_the_smoother() -> None:
    _check(
        _prices([127, -128, 127, 126], pl.Int8),
        ti.rmi("close", 1, 1, mamode="sma"),
        {"RMI_1_1": [None, 0.0, 100.0, 0.0]},
    )


def test_rmi_retains_a_tiny_positive_gain_share() -> None:
    # Native SMA emits null at a short window. Actual C uses a NaN warmup.
    missing = _NAN if Imports["talib"] else None
    _check(
        _prices([_A - 1, 0, 1], pl.Int64),
        ti.rmi("close", 2, 1, mamode="sma"),
        {"RMI_2_1": [missing, missing, 100 / _A]},
    )


@_C
@pytest.mark.parametrize("length", [2.0, 2.5, Decimal("2.5"), Fraction(5, 2), np.timedelta64(2, "ns")])
@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64])
def test_rmi_c_sma_preserves_exact_sums_for_periods_the_binding_coerces(
    length: float | Decimal | Fraction | np.timedelta64, dtype: pl.DataType
) -> None:
    values = [0, _A - 2, _A - 1, _A - 2, _A - 3, _A - 2, _A - 3]
    frame = _prices(values if dtype == pl.Int64 else _translated(values), dtype)
    expression = ti.rmi("close", length=length, momentum=1, mamode="sma")
    _check(frame, expression, {f"RMI_{length}_1": [_NAN, _NAN, 100.0, 50.0, 0.0, 50.0, 50.0]})


@_C
def test_rmi_c_sma_keeps_the_raw_route_when_fractional_length_coerces_to_one() -> None:
    frame = _prices([0, 3, 1, 2], pl.Int64)
    _check(frame, ti.rmi("close", 1.5, 1, mamode="sma"), {"RMI_1.5_1": [_NAN, 100.0, 0.0, 100.0]})


@pytest.mark.parametrize("length", [1.0, 2.0, 2.5])
def test_rmi_native_sma_keeps_its_historical_float_window_error(length: float) -> None:
    if Imports["talib"] and length > 1:
        pytest.skip("greater raw lengths select installed C SMA")
    frame = _prices([0, 3, 1, 2], pl.Int64)
    query = frame.lazy().select(ti.rmi("close", length, 1, mamode="sma"))
    assert query.collect_schema() == pl.Schema({f"RMI_{length}_1": pl.Float64})
    with pytest.raises(TypingError):
        query.collect()


@pytest.mark.parametrize(
    "values,dtype,expected",
    [
        ([127, -128, 127, 126], pl.Int8, [None, 0.0, 100.0, 0.0]),
        ([_A + 1, _A + 2, _A + 1, _A + 3], pl.UInt64, [None, 100.0, 0.0, 100.0]),
    ],
)
def test_rmi_length_one_native_midpoint_splits_exact_integer_changes(
    values: list[int], dtype: pl.DataType, expected: list[float | None]
) -> None:
    _check(_prices(values, dtype), ti.rmi("close", 1, 1, mamode="MidPoint"), {"RMI_1_1": expected})


@_C
@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64])
def test_rmi_accelerated_midpoint_retains_the_tiny_positive_share(dtype: pl.DataType) -> None:
    _check(
        _prices([_A - 1, 0, 1], dtype),
        ti.rmi("close", 2, 1, mamode="MidPoint"),
        {"RMI_2_1": [_NAN, _NAN, float(Fraction(100, _A))]},
    )


def test_rmi_retains_extrapolating_smoother_singular_sign() -> None:
    _check(
        _prices([24, 12, 18, 18], pl.Int64),
        ti.rmi("close", 3, 1, mamode="linreg"),
        {"RMI_3_1": [_NAN, _NAN, _NAN, -math.inf]},
    )


@pytest.mark.skipif(Imports["talib"], reason="native midpoint is selected without TA-Lib")
@pytest.mark.parametrize(
    "scalar,values",
    [
        (100.0, [75.0, 66.66667175292969, 66.66667175292969]),
        (1e308, [_NAN] * 3),
        (-1e308, [_NAN] * 3),
    ],
)
def test_rmi_native_midpoint_keeps_float32_materialization(scalar: float, values: list[float]) -> None:
    frame = _prices([1, 4, 3, 2, 4, 5], pl.Float32)
    expression = ti.rmi("close", 3, 1, mamode="midpoint", scalar=scalar)
    query = frame.lazy().select(expression)
    assert query.collect_schema() == pl.Schema({"RMI_3_1": pl.Float64})
    for result in (frame.select(expression), query.collect(), query.collect(engine="streaming")):
        assert result.schema == pl.Schema({"RMI_3_1": pl.Float32})
        _values(result.to_series(), [None, None, None, *values])


@pytest.mark.skipif(Imports["talib"], reason="native midpoint is selected without TA-Lib")
@pytest.mark.parametrize("scalar", [100.0, 1e308])
def test_rmi_native_grouped_midpoint_keeps_historical_float32_and_float64_operations(scalar: float) -> None:
    frame = _prices([1, 4, 3, 2, 4, 5, 9, 12, 2, 7, 4, 1], pl.Float32).with_columns(
        pl.Series("market", ["A"] * 6 + ["B"] * 6)
    )
    frame = pl.concat([frame[:4], frame[4:9], frame[9:]], rechunk=False)
    first = [75.0, 66.66666793823242, 66.66666793823242] if scalar == 100.0 else [-math.inf] * 3
    second = [33.333335876464844, 33.333335876464844, 62.499996185302734] if scalar == 100.0 else [-math.inf] * 3
    expression = ti.rmi("close", 3, 1, mamode="midpoint", scalar=scalar).over("market")
    _check(frame, expression, {"RMI_3_1": [None, None, None, *first, None, None, None, *second]})


@pytest.mark.skipif(Imports["talib"], reason="native midpoint is selected without TA-Lib")
@pytest.mark.parametrize("scalar", [100.0, 1e308])
def test_rmi_native_offset_midpoint_keeps_historical_float64_subtraction(scalar: float) -> None:
    frame = _prices([1, 4, 3, 2, 4, 5], pl.Float32)
    ready = [75.0, 66.66666793823242] if scalar == 100.0 else [-math.inf] * 2
    expression = ti.rmi("close", 3, 1, mamode="midpoint", scalar=scalar, offset=1)
    _check(frame, expression, {"RMI_3_1": [None] * 4 + ready})


def test_rmi_midpoint_keeps_historical_compound_decimal_values_and_native_errors() -> None:
    prices = list(map(Decimal, ("1.23", "2.12", "0.10", "2.30", "0.80", "2.60", "1.30", "4.00")))
    frame = pl.Series("close", prices, dtype=pl.Decimal(38, 37)).to_frame()
    compound = pl.col("close") / 2.0
    changes = [(Fraction(current) - Fraction(previous)) / 2 for previous, current in zip(prices, prices[1:])]
    missing = _NAN if Imports["talib"] else None
    expected = [missing] * 3
    for row in range(2, len(changes)):
        window = changes[row - 2 : row + 1]
        gains = [max(change, 0) for change in window]
        losses = [max(-change, 0) for change in window]
        gain, loss = min(gains) + max(gains), min(losses) + max(losses)
        expected.append(float(100 * gain / (gain + loss)))
    _check(frame, ti.rmi(compound, 3, 1, mamode="midpoint"), {"RMI_3_1": expected})

    if not Imports["talib"]:
        raw = ti.rmi("close", 3, 1, mamode="midpoint")
        query = frame.lazy().select(raw)
        assert query.collect_schema() == pl.Schema({"RMI_3_1": pl.Float64})
        for execute in (lambda: frame.select(raw), query.collect, lambda: query.collect(engine="streaming")):
            with pytest.raises(pl.exceptions.InvalidOperationError, match="rolling_m(in|ax) operation not supported"):
                execute()


@_C
@pytest.mark.parametrize("unit", ["us", "ms", "s", "ns", "ps"])
def test_legacy_rsi_c_delegates_numpy_duration_sentinels_to_the_binding(unit: str) -> None:
    import talib

    values = [1, 2, 5, 3, 7, 5, 6, 6, 6, 2, 10, 5, 9, 7, 8, 4, 6]
    frame = _prices(_translated(values), pl.UInt64)
    period = np.timedelta64(-(2**31), unit)
    expression = ti.rsi("close", period)
    if unit in ("ns", "ps"):
        expected = talib.RSI(np.asarray(values, dtype=np.float64), timeperiod=period).tolist()
        _check(frame, expression, {f"RSI_{period}": expected})
    else:
        with pytest.raises(TypeError) as direct:
            talib.RSI(np.asarray(values, dtype=np.float64), timeperiod=period)
        query = frame.lazy().select(expression)
        for evaluate in (lambda: frame.select(expression), query.collect, lambda: query.collect(engine="streaming")):
            with pytest.raises(TypeError) as observed:
                evaluate()
            assert str(observed.value).splitlines()[0] == str(direct.value)


@pytest.mark.parametrize("requested", [False, True])
def test_integer_momentum_recovers_finite_subnormal_shares_after_scaling(requested: bool) -> None:
    frame = _prices([0, 1, 2, 2, 2, 2], pl.Int8)
    scale = math.ulp(0.0)
    _check(frame, ti.rsi("close", 2, scalar=scale, talib=False), {"RSI_2": [_NAN] + [scale] * 5})
    expected = [_NAN, _NAN] + [scale] * 4
    _check(
        frame,
        ti.tsi("close", 1, 2, 1, scalar=scale, talib=requested),
        {"TSI_1_2_1": expected, "TSIs_1_2_1": expected},
    )


@pytest.mark.parametrize("requested", [False, True])
def test_tsi_seeds_first_signed_ema_before_rounding_canceling_changes(requested: bool) -> None:
    values = [0, _A - 1, 1, 2, 3, 4]
    seed, magnitude = Fraction(1, 2), Fraction(2 * _A - 3, 2)
    expected = [_NAN, _NAN]
    for _ in range(4):
        expected.append(float(100 * seed / magnitude))
        seed = (seed + 2) / 3
        magnitude = (magnitude + 2) / 3
    _check(
        _prices(values, pl.Int64),
        ti.tsi("close", 1, 2, 1, talib=requested),
        {"TSI_1_2_1": expected, "TSIs_1_2_1": expected},
    )


@pytest.mark.parametrize("unit", ["ns", "ps"])
@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64])
@pytest.mark.parametrize("requested", [False, True])
def test_tsi_exact_seed_uses_the_effective_ema_period_for_accepted_durations(
    unit: str, dtype: pl.DataType, requested: bool
) -> None:
    values = [0, _A - 1, 1, 2, 3, 4]
    frame = _prices(values if dtype == pl.Int64 else _translated(values), dtype)
    slow = np.timedelta64(2, unit)
    seed, magnitude = Fraction(1, 2), Fraction(2 * _A - 3, 2)
    expected = [_NAN, _NAN]
    for _ in range(4):
        expected.append(float(100 * seed / magnitude))
        seed = (seed + 2) / 3
        magnitude = (magnitude + 2) / 3
    _check(
        frame,
        ti.tsi("close", 1, slow, 1, talib=requested),
        {f"TSI_1_{slow}_1": expected, f"TSIs_1_{slow}_1": expected},
    )


@pytest.mark.parametrize("requested", [False, True])
def test_tsi_keeps_the_existing_error_for_a_rejected_ema_duration(requested: bool) -> None:
    with pytest.raises(TypeError, match="datetime.timedelta"):
        ti.tsi("close", 1, np.timedelta64(2, "us"), 1, talib=requested)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("scalar", [100.0, 1e308, -0.0])
def test_integer_tsi_and_smi_keep_signed_gain_and_loss_at_extreme_scales(requested: bool, scalar: float) -> None:
    frame = _prices([127, -128, 127], pl.Int8)
    line = [_NAN, -scalar, scalar]
    signal = line if scalar else [_NAN, 0.0, 0.0]
    oscillator = [_NAN, 0.0, scalar if scalar == 0 else 0.0]
    _check(
        frame,
        ti.tsi("close", 1, 1, 1, scalar=scalar, talib=requested),
        {"TSI_1_1_1": line, "TSIs_1_1_1": signal},
    )
    token = f"_1_1_1_{scalar}"
    _check(
        frame,
        ti.smi("close", 1, 1, 1, scalar=scalar, talib=requested),
        {f"SMI{token}": line, f"SMIs{token}": signal, f"SMIo{token}": oscillator},
        outer=f"SMI{token}",
    )


@_C
def test_integer_tsi_c_first_ema_honors_unstable_publish_boundary() -> None:
    import talib

    values = [0, 5, 1, 2, 3, 4, 7, 0, 2]
    deltas = np.diff(values, prepend=0).astype(np.float64)
    deltas[0] = _NAN
    before = talib.get_unstable_period("EMA")
    try:
        for unstable, first in ((0, 2), (2, 4)):
            talib.set_unstable_period("EMA", unstable)
            with np.errstate(invalid="ignore", divide="ignore"):
                direct = (100 * talib.EMA(deltas, 2) / talib.EMA(np.abs(deltas), 2)).tolist()
            assert all(math.isnan(value) for value in direct[:first]) and math.isfinite(direct[first])
            _check(
                _prices(_translated(values), pl.UInt64),
                ti.tsi("close", 1, 2, 1),
                {"TSI_1_2_1": direct, "TSIs_1_2_1": direct},
            )
    finally:
        talib.set_unstable_period("EMA", before)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(
    "values,dtype,last",
    [
        ([_A // 2, *_translated([0, 1, 3])], pl.UInt64, 250 / 3),
        ([2**56, 2**58, 2**59, 2**60 + 1], pl.Int64, 250 / 3),
        ([2**56, 2**58, 2**59, 2**60], pl.Int64, 200 / 3),
        ([-(2**56), -(2**58), -(2**59), -(2**60 + 1)], pl.Int64, 50 / 3),
    ],
)
def test_crsi_ranks_true_fractional_returns_with_ties_and_signed_denominators(
    values: list[int | None], dtype: pl.DataType, last: float, requested: bool
) -> None:
    # The first return is the largest, so only the second one can rank below the last.
    _check(_prices(values, dtype), ti.crsi("close", 2, 2, 2, talib=requested), {"CRSI_2_2_2": [_NAN] * 3 + [last]})


@pytest.mark.parametrize("rank", [1024, 1025])
def test_crsi_exact_rank_across_scan_and_order_statistic_crossover(rank: int) -> None:
    # The rational returns are independently ordered by integer cross-products.
    # They increase strictly after the first one, which is the largest and
    # occupies one position of the first window.
    values = [_A // 2] + [_A + (index + 1) ** 2 for index in range(rank + 5)]
    returns = [None] + [(current - previous, previous) for previous, current in zip(values, values[1:], strict=False)]
    expected = [_NAN] * (rank + 1)
    for index in range(rank + 1, len(values)):
        numerator, denominator = returns[index]
        less = sum(
            a * denominator < numerator * b
            for pair in returns[index - rank : index]
            if pair is not None
            for a, b in (pair,)
        )
        expected.append(float((200 + Fraction(100 * less, rank)) / 3))
    _check(_prices(values, pl.UInt64), ti.crsi("close", 2, 2, rank, talib=False), {f"CRSI_2_2_{rank}": expected})


def test_crsi_keeps_historical_missing_rank_positions() -> None:
    values = [2, 3, None, 5, 10]
    streak_rsi = _native_rma_rsi([1, 0, 0, 1], 2)[-1]
    _check(
        _prices(_translated(values), pl.UInt64),
        ti.crsi("close", 2, 2, 3, talib=False),
        {"CRSI_2_2_3": [_NAN] * 4 + [(100 + streak_rsi + 100 / 3) / 3]},
    )


@pytest.mark.parametrize("rank", [2, 1024, 1025])
@pytest.mark.parametrize("following", [None, 0])
def test_crsi_prechecks_previous_zero_even_before_unavailable_returns(rank: int, following: int | None) -> None:
    with pytest.raises(ZeroDivisionError, match="division by zero"):
        _prices([12, 0, following], pl.Int64).select(ti.crsi("close", 2, 2, rank, talib=False))
    _check(
        _prices([13, 12, 1, 0], pl.Int64),
        ti.crsi("close", 2, 2, rank, talib=False),
        {f"CRSI_2_2_{rank}": [_NAN, _NAN, _NAN, 0.0 if rank == 2 else _NAN]},
    )


def _shifted(values: list[float], offset: int) -> list[float | None]:
    return [values[row - offset] if 0 <= row - offset < len(values) else None for row in range(len(values))]


@pytest.mark.parametrize("drift,offset", [(2, 1), (-1, -1)])
def test_integer_rsi_and_tsi_keep_group_and_chunk_boundaries(drift: int, offset: int) -> None:
    market_a = [5, 2, 8, 1, 9, 5]
    market_b = [9, 2, 7, 8, 4, 6]
    merged = [value for pair in zip(market_a, market_b, strict=True) for value in pair]
    frame = _prices(_translated(merged), pl.UInt64).with_columns(pl.Series("market", ["A", "B"] * 6))
    frame = pl.concat([frame[:3], frame[3:7], frame[7:]], rechunk=False)
    tsi, signal = ti.tsi("close", 1, 1, 1, drift=drift, offset=offset, talib=False)
    expressions = [expr.over("market") for expr in (ti.rsi("close", 2, talib=False, offset=offset), tsi, signal)]
    query = frame.lazy().select("market", *expressions)
    for result in (frame.select("market", *expressions), query.collect(), query.collect(engine="streaming")):
        for label, prices in (("A", market_a), ("B", market_b)):
            expected = []
            last = _NAN
            for row, price in enumerate(prices):
                prior = row - drift
                if 0 <= prior < len(prices):
                    delta = price - prices[prior]
                    last = math.copysign(100.0, delta) if delta else _NAN
                expected.append(last)
            subset = result.filter(pl.col("market") == label)
            _values(subset["RSI_2"], _shifted(_native_rma_rsi(prices, 2), offset))
            _values(subset["TSI_1_1_1"], _shifted(expected, offset))
            _values(subset["TSIs_1_1_1"], _shifted(expected, offset))


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("requested", [False, True])
def test_qqe_preserves_float_ingress_gap_updates_and_all_output_fields(offset: int, requested: bool) -> None:
    close = [10, 11, 9, None, 8, 10, 9, 11, 8]
    if requested and Imports["talib"]:
        neutral = flat_rsi_reference()
        band = [6529 / 180, 29999 / 720] if neutral == 50 else [-27.455555555555552, -16.66944444444444]
        early_long = [0.0 if neutral == 50 else _NAN] * 4
        expected = {
            "QQE_2_1_4.236": [_NAN, _NAN, 100 / 3] + early_long + band,
            "QQE_2_1_4.236_RSIMA": [_NAN, _NAN, 100 / 3] + [neutral] * 6,
            "QQEl_2_1_4.236": [_NAN] * 3 + early_long + band,
            "QQEs_2_1_4.236": [_NAN] * 9,
        }
    else:
        expected = {
            "QQE_2_1_4.236": [_NAN, 100.0] + [0.0] * 7,
            "QQE_2_1_4.236_RSIMA": [_NAN, 100.0, 20.0, 100 / 3, 50.0, 90.0, 50.0, 82.0, 2050 / 73],
            "QQEl_2_1_4.236": [_NAN] * 2 + [0.0] * 7,
            "QQEs_2_1_4.236": [_NAN] * 9,
        }
    expression = ti.qqe("close", length=2, smooth=1, talib=requested, offset=offset)
    for values, dtype in ((close, pl.Int64), (_translated(close), pl.UInt64)):
        _check(
            _prices(values, dtype),
            expression,
            {name: _shifted(rows, offset) for name, rows in expected.items()},
            outer="QQE_2_1_4.236",
        )


@pytest.mark.parametrize("requested", [False, True])
def test_integer_qqe_and_stochrsi_keep_leading_and_interior_gap_conventions(requested: bool) -> None:
    values = [None, 10, 11, 9, 8, 12, 9, None, 8, 10, 9, 11, 8]
    real = _prices(values, pl.Float64)
    wide = _prices(_translated(values), pl.UInt64)
    for expression, outer in (
        (ti.qqe("close", 2, 1, talib=requested, offset=-1), "QQE_2_1_4.236"),
        (ti.stochrsi("close", 2, 2, 1, 1, talib=requested, offset=1), "STOCHRSI"),
    ):
        expected = real.select(expression).unnest(outer).to_dict(as_series=False)
        _check(wide, expression, expected, outer=outer)


@pytest.mark.parametrize("requested", [False, True])
def test_stochrsi_retains_distinct_small_integer_rsi_scores(requested: bool) -> None:
    values = [_A - 1, 0, 1, 2, 3, 4, 5]
    rsi = _seeded_rsi(values, 2)
    assert 0.0 < rsi[2] < rsi[3] < rsi[4]
    expected = [_NAN] * 3 + [100.0] * 4
    _check(
        _prices(values, pl.Int64),
        ti.stochrsi("close", 2, 2, 1, 1, talib=requested),
        {"STOCHRSIk_2_2_1_1": expected, "STOCHRSId_2_2_1_1": expected},
        outer="STOCHRSI",
    )


@pytest.mark.parametrize("values", [[2, 3, 2, 2, 2, 2, 2, 2], [6, 7, 2, 2, 2, 2, 2, 2], [2, 7, 6, 6, 6, 6, 6, 6]])
@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64])
def test_native_integer_stochrsi_keeps_zero_range_when_both_rsi_states_decay_together(
    values: list[int], dtype: pl.DataType
) -> None:
    ready = _seeded_rsi(values, 3)[3:]
    assert 0.0 < ready[0] < 100.0 and len(set(ready)) == 1
    frame = _prices(values if dtype == pl.Int64 else _translated(values), dtype)
    expected = [_NAN] * len(values)
    _check(
        frame,
        ti.stochrsi("close", 2, 3, 1, 1, talib=False),
        {"STOCHRSIk_2_3_1_1": expected, "STOCHRSId_2_3_1_1": expected},
        outer="STOCHRSI",
    )


@pytest.mark.parametrize(
    "values,period,changes",
    [([2, 1, 1, 2, 2, 1], 1, {2: 100.0, 5: 0.0}), ([2, 3] + [2] * 1076, 2, {1076: 100.0})],
)
def test_native_integer_stochrsi_keeps_zero_loss_after_a_zero_decay_or_underflow(
    values: list[int], period: int, changes: dict[int, float]
) -> None:
    expected = [changes.get(row, _NAN) for row in range(len(values))]
    _check(
        _prices(values, pl.Int64),
        ti.stochrsi("close", 2, period, 1, 1, talib=False),
        {f"STOCHRSIk_2_{period}_1_1": expected, f"STOCHRSId_2_{period}_1_1": expected},
        outer="STOCHRSI",
    )


@_C
def test_accelerated_stochrsi_keeps_its_compiled_rsi_when_both_states_decay() -> None:
    from talib import RSI

    values = [6, 7, 2, 2, 2, 2, 2, 2]
    rsi = RSI(np.array(values, dtype=np.float64), timeperiod=3).tolist()
    expected = [_NAN] * 4
    for previous, current in zip(rsi[3:], rsi[4:]):
        width = abs(current - previous)
        expected.append(100.0 * (current - min(previous, current)) / width if width else _NAN)
    _check(
        _prices(_translated(values), pl.UInt64),
        ti.stochrsi("close", 2, 3, 1, 1, talib=True),
        {"STOCHRSIk_2_3_1_1": expected, "STOCHRSId_2_3_1_1": expected},
        outer="STOCHRSI",
    )


@pytest.mark.parametrize("requested", [False, True])
def test_stochrsi_wide_translation_retains_full_stochastic_fields(requested: bool) -> None:
    values = [1, 2, 5, 3, 7, 5, 6, 6, 6, 2, 10, 8, 6, 11]
    rsi = _seeded_rsi(values, 3)
    if requested and Imports["talib"]:
        from talib import RSI

        compiled = RSI(np.asarray(values, dtype=np.float64), timeperiod=3)
        np.testing.assert_allclose(compiled, rsi, rtol=5e-15, atol=0.0)
        # The actual recurrence can vary by one ULP over a run of flat prices.
        rsi = compiled.tolist()
    expected = [_NAN] * 5
    for end in range(5, len(values)):
        sample = rsi[end - 2 : end + 1]
        lower, upper = min(sample), max(sample)
        expected.append(100.0 * (sample[-1] - lower) / (upper - lower) if upper != lower else _NAN)
    _check(
        _prices(_translated(values), pl.UInt64),
        ti.stochrsi("close", 3, 3, 1, 1, talib=requested),
        {"STOCHRSIk_3_3_1_1": expected, "STOCHRSId_3_3_1_1": expected},
        outer="STOCHRSI",
    )


@pytest.mark.parametrize("requested", [False, True])
def test_alpha_trend_uses_exact_rsi_source_changes_and_preserves_atr_and_lag(requested: bool) -> None:
    rows = list(PRICE_PATTERN * 50)
    high, low, _, close = zip(*rows, strict=True)
    true_ranges = [
        max(high[row] - low[row], abs(high[row] - close[row - 1]), abs(low[row] - close[row - 1]))
        for row in range(1, len(rows))
    ]
    changes = [0] + [current - previous for previous, current in zip(close, close[1:], strict=False)]
    trend = [_NAN] * 14
    for row in range(14, len(rows)):
        atr = Fraction(sum(true_ranges[row - 14 : row]), 14)
        window = changes[row - 13 : row + 1]
        gain = sum(max(change, 0) for change in window)
        loss = sum(max(-change, 0) for change in window)
        band = float(low[row] - atr if gain >= loss else high[row] + atr)
        previous = trend[-1]
        keep = previous > band if gain >= loss else previous < band
        trend.append(previous if keep else band)
    _check(
        _frame(rows),
        ti.alphatrend("high", "low", "close", talib=requested),
        {"ALPHAT_14_1_50": trend, "ALPHATl_14_1_50_2": [_NAN, _NAN] + trend[:-2]},
        outer="ALPHAT_14_1_50",
    )


@pytest.mark.parametrize("price_dtype", [pl.Int64, pl.UInt64])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_native_integer_midpoint_rmi_correctly_rounded_share(price_dtype: pl.DataType, engine: str) -> None:
    prices = pl.Series("price", [2**63 - 1, 0, 1], dtype=price_dtype)
    query = prices.to_frame().lazy().select(ti.rmi("price", 2, 1, scalar=100.0, mamode="MidPoint"))
    schema = pl.Schema({"RMI_2_1": pl.Float64})
    assert query.collect_schema() == schema
    result = query.collect(engine=engine)
    assert result.schema == schema
    values = result.to_series().to_list()
    if Imports["talib"]:
        assert all(math.isnan(value) for value in values[:2])
    else:
        assert values[:2] == [None, None]
    assert values[-1].hex() == float(Fraction(100, 2**63)).hex()


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
@pytest.mark.parametrize("scale", [math.ulp(0.0), -math.ulp(0.0), 2**64 + 1, 2**120 + 1, 2**127 - 1, -(2**127)])
def test_native_midpoint_scale_rounds_once_in_streamed_groups(scale: int | float) -> None:
    groups = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
    prices = [1, 0, 1, 2**63 - 1, 0, 1, 0, 1, 2, 2, 1, 0, 0, 0, 0]
    frame = pl.DataFrame({"p": prices, "g": groups}).lazy()
    price = (pl.col("p") + 0).alias("observed")
    score = ti.rmi(price, 2, 1, scalar=scale, mamode="MidPoint")
    mixed = [float(Fraction(scale) / divisor).hex() for divisor in (2, 2**63)]
    expected = [*mixed, float(scale).hex(), (0.0).hex(), "nan"]
    for engine in ("in-memory", "streaming"):
        result = frame.group_by("g", maintain_order=True).agg(score.last()).collect(engine=engine)
        assert result.schema == pl.Schema({"g": pl.Int64, "RMI_2_1": pl.Float64})
        assert [value.hex() for value in result.to_series(-1)] == expected


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
@pytest.mark.parametrize(
    ("prices", "scale", "expected"),
    [
        pytest.param([2**53 - 3, 0, 2**53 + 3], 1, "0x1.0000000000002p-1", id="ordinary"),
        pytest.param([4096, 0, 1], (2**53 + 3) * 4097, "0x1.0000000000002p+53", id="wide"),
        pytest.param([8193, 0, 1], (2**52 + 1) * 8194 + 4097, "0x1.0000000000002p+52", id="wide-left"),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_native_midpoint_rounds_normal_halfway_scores_to_even(
    prices: list[int], scale: int, expected: str, engine: str
) -> None:
    frame = pl.Series("price", prices, dtype=pl.Int64).to_frame().lazy()
    score = ti.rmi("price", 2, 1, scalar=scale, mamode="midpoint")
    result = frame.select(score).collect(engine=engine)

    assert result.schema == pl.Schema({"RMI_2_1": pl.Float64})
    assert result.to_series()[:2].to_list() == [None, None]
    assert result.item(-1, 0).hex() == expected


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_native_midpoint_uses_the_effective_fraction_scale(engine: str) -> None:
    frame = pl.LazyFrame({"price": [9, 0, 2]}, schema={"price": pl.Int64})
    scale = Fraction(1, 3)
    corrected = ti.rmi("price", 2, 1, scalar=scale, mamode="midpoint")
    historical = ti.rmi("price", 2, 1, scalar=math.inf, mamode="midpoint")
    result = frame.select(corrected.alias("effective"), historical.alias("nonfinite")).collect(engine=engine)

    effective = float(Fraction(float(scale)) * Fraction(2, 11)).hex()
    assert effective == "0x1.f07c1f07c1f07p-5"
    assert float(scale * Fraction(2, 11)).hex() == "0x1.f07c1f07c1f08p-5"
    assert result["effective"][:2].to_list() == [None, None]
    assert result["effective"][-1].hex() == effective
    assert result["nonfinite"][:2].to_list() == [None, None]
    assert math.isnan(result["nonfinite"][-1])


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
@pytest.mark.parametrize("computed", [False, True])
@pytest.mark.parametrize("text", [False, True], ids=["binary", "json"])
def test_native_midpoint_serialized_expression_and_plan(computed: bool, text: bool) -> None:
    import io

    frame = pl.DataFrame({"price": [2**63 - 1, 0, 1]}).lazy()
    price = pl.col("price")
    if computed:
        price = (price + 0).alias("observed")
    expr = ti.rmi(price, 2, 1, mamode="midpoint")
    query = frame.select(expr)
    if text:
        restored_expr = pl.Expr.deserialize(io.StringIO(expr.meta.serialize(format="json")), format="json")
        restored_query = pl.LazyFrame.deserialize(io.StringIO(query.serialize(format="json")), format="json")
    else:
        restored_expr = pl.Expr.deserialize(io.BytesIO(expr.meta.serialize()), format="binary")
        restored_query = pl.LazyFrame.deserialize(io.BytesIO(query.serialize()), format="binary")
    for restored in (frame.select(restored_expr), restored_query):
        values = restored.collect(engine="streaming").to_series().to_list()
        assert values[:2] == [None, None]
        assert values[2].hex() == float(Fraction(100, 2**63)).hex()


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
def test_native_midpoint_keeps_decimal_plan_for_integer_scale() -> None:
    frame = pl.LazyFrame(schema={"price": pl.Decimal(20, 2)})
    query = frame.select(ti.rmi("price", 3, 1, scalar=100, mamode="midpoint"))
    assert query.collect_schema() == pl.Schema({"RMI_3_1": pl.Decimal(38, 2)})


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
@pytest.mark.parametrize("bits", [8, 16, 32, 64])
@pytest.mark.parametrize("signed", [True, False], ids=["signed", "unsigned"])
def test_native_midpoint_uses_exact_signed_changes_before_rolling(bits: int, signed: bool) -> None:
    minimum = -(1 << (bits - 1)) if signed else 0
    maximum = (1 << (bits - int(signed))) - 1
    dtype = getattr(pl, ("Int" if signed else "UInt") + str(bits))
    values = [maximum, minimum, minimum + 1, maximum, None, minimum, maximum, minimum + 1]
    frame = pl.Series("price", values, dtype=dtype).to_frame().lazy()
    expression = ti.rmi(pl.col("price").alias("observed"), 2, 1, mamode="midpoint")
    wanted: list[str | None] = [None, None]
    for first, second, last in zip(values, values[1:], values[2:], strict=False):
        if first is None or second is None or last is None:
            wanted.append(None)
            continue
        steps = (second - first, last - second)
        gains = [max(step, 0) for step in steps]
        losses = [max(-step, 0) for step in steps]
        gain = min(gains) + max(gains)
        loss = min(losses) + max(losses)
        wanted.append(float(Fraction(100 * gain, gain + loss)).hex())
    for engine in ("in-memory", "streaming"):
        result = frame.select(expression).collect(engine=engine)
        assert [value.hex() if value is not None else None for value in result.to_series()] == wanted


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
def test_native_midpoint_retains_stateful_window_conversions() -> None:
    class Window:
        def __init__(self) -> None:
            self.count = 0

        def __index__(self) -> int:
            self.count += 1
            if self.count == 17:
                raise ValueError("window-17")
            return 2

        def __format__(self, format_spec: str) -> str:
            return "2"

    window = Window()
    prices = pl.DataFrame({"price": [2**63 - 1, 0, 1]})
    expression = ti.rmi("price", window, 1, mamode="midpoint")
    assert window.count == 16
    assert prices.lazy().select(expression).collect().to_series().to_list() == [None, None, 0.0]
    assert window.count == 16
    with pytest.raises(ValueError, match="window-17"):
        ti.rmi("price", window, 1, mamode="midpoint")
    assert window.count == 17


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
@pytest.mark.parametrize("matches", [0, 1, 2])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_native_midpoint_momentum_selector_arity(matches: int, engine: str) -> None:
    names = ("missing", "lag_a", "lag_")
    lag = cs.starts_with(names[matches]).first()
    frame = pl.LazyFrame({"p": [2**63 - 1, 0, 1], "lag_a": [1] * 3, "lag_b": [1] * 3})

    def project() -> pl.LazyFrame:
        return frame.select(ti.rmi("p", 2, lag, mamode="midpoint"))

    if matches == 2:
        message = "DataType expression are not allowed to expand to more than 1 expression"
        with pytest.raises(pl.exceptions.InvalidOperationError, match=message):
            project().collect_schema()
        with pytest.raises(pl.exceptions.InvalidOperationError, match=message):
            project().collect(engine=engine)
        return
    expected = pl.Schema({f"RMI_2_{lag}": pl.Float64}) if matches else pl.Schema()
    primed = project()
    assert primed.collect_schema() == expected
    for query in (project(), primed):
        result = query.collect(engine=engine)
        assert result.schema == expected
        if matches:
            assert result.to_series().to_list() == [None, None, float(Fraction(100, 2**63))]
        else:
            assert result.shape == (0, 0)


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
def test_native_midpoint_preserves_caller_expression_metadata() -> None:
    class UnreadMeta(pl.Expr):
        @property
        def meta(self) -> Never:
            raise AssertionError("the caller's metadata property was read")

    close = UnreadMeta._from_pyexpr(pl.col("p")._pyexpr)
    frame = pl.LazyFrame({"p": [2**63 - 1, 0, 1], "g": [0] * 3})
    expr = ti.rmi(close, 2, 1, mamode="midpoint")
    query = frame.group_by("g").agg(expr.last())
    expected = pl.Schema({"g": pl.Int64, "RMI_2_1": pl.Float64})
    assert query.collect_schema() == expected
    for engine in ("in-memory", "streaming"):
        result = query.collect(engine=engine)
        assert result.schema == expected
        assert result.row(0) == (0, float(Fraction(100, 2**63)))


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
@pytest.mark.parametrize(
    ("dtype", "sample"),
    [
        (pl.Binary, b"x"),
        (pl.Categorical, "x"),
        (pl.Enum(["x"]), "x"),
        (pl.Struct({"field": pl.Int64}), {"field": 1}),
        (pl.Object, (1,)),
    ],
)
def test_native_midpoint_boolean_scale_excluded_schema(
    dtype: pl.DataType, sample: bytes | str | dict[str, int] | tuple[int]
) -> None:
    class HistoricalMode(str):
        """The non-concrete mode preserves the original expression on this runtime."""

    for rows in (0, 4):
        frame = pl.DataFrame(
            {"p": pl.Series([sample] * rows, dtype=dtype), "g": pl.Series([0] * rows, dtype=pl.Int8)}
        ).lazy()
        for layout in ("flat", "window", "shift", "last"):
            expression = ti.rmi("p", 2, 1, scalar=True, mamode="midpoint", offset=int(layout == "shift"))
            assert expression is not None
            if layout == "last":
                query = frame.group_by("g").agg(expression.last())
            else:
                query = frame.select(expression.over("g") if layout == "window" else expression)
            assert query.collect_schema()["RMI_2_1"] == pl.Boolean
            if rows == 0 and layout == "last":
                historical = ti.rmi("p", 2, 1, scalar=True, mamode=HistoricalMode("midpoint"))
                assert historical is not None
                reference = frame.group_by("g").agg(historical.last())
                try:
                    old_empty = reference.collect(engine="streaming")
                except (pl.exceptions.PolarsError, pl.exceptions.PanicException) as original:
                    with pytest.raises(type(original)) as observed:
                        query.collect(engine="streaming")
                    assert str(observed.value).splitlines()[0] == str(original).splitlines()[0]
                else:
                    result = query.collect(engine="streaming")
                    assert result.schema == old_empty.schema
                    assert result.equals(old_empty)
            elif rows == 0:
                result = query.collect(engine="streaming")
                assert result.schema == pl.Schema({"RMI_2_1": pl.Boolean})
                assert result.shape == (0, 1)


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
def test_native_midpoint_portable_consumer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cloudpickle", None)
    expr = ti.rmi((pl.col("p") + 0).alias("observed"), 2, 1, scalar=True, mamode="midpoint")
    assert expr is not None
    query = pl.LazyFrame({"p": [2**63 - 1, 0, 1]}).select(expr)
    for fmt in ("binary", "json"):
        expr.meta.serialize(tmp_path / f"expression.{fmt}", format=fmt)
        query.serialize(tmp_path / f"query.{fmt}", format=fmt)
    code = """
import sys
from pathlib import Path
sys.modules["cloudpickle"] = sys.modules["polars_ti"] = None
import polars as pl
root = Path(sys.argv[1])
for fmt in ("binary", "json"):
    expr = pl.Expr.deserialize(root / f"expression.{fmt}", format=fmt)
    frame = pl.LazyFrame({"p": [2**63-1, 0, 1]})
    for query in (frame.select(expr), pl.LazyFrame.deserialize(root / f"query.{fmt}", format=fmt)):
        assert query.collect_schema() == pl.Schema({"RMI_2_1": pl.Float64})
        for engine in ("in-memory", "streaming"):
            assert query.collect(engine=engine).to_series().to_list() == [None, None, 2.0**-63]
"""
    subprocess.run([sys.executable, "-P", "-c", code, str(tmp_path)], check=True)


@pytest.mark.skipif(Imports["talib"], reason="requires native MIDPOINT smoothing")
@pytest.mark.parametrize("failure", [None, "dtype", "batch"])
def test_native_midpoint_caller_phases(failure: str | None) -> None:
    frame = pl.LazyFrame({"p": [2**63 - 1, 0, 1]})
    events: list[tuple[str, str]] = []

    def resolve(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        events.append(("dtype", str(dtype)))
        if failure == "dtype":
            raise ValueError("rmi caller dtype")
        return expr

    def batch(series: pl.Series) -> pl.Series:
        events.append(("batch", str(series.dtype)))
        if failure == "batch":
            raise ValueError("rmi caller batch")
        return series

    price = pl.col("p").pipe_with_dtype(resolve).map_batches(batch, return_dtype=pl.Int64, is_elementwise=True)
    query = frame.select(ti.rmi(price, 2, 1, scalar=True, mamode="midpoint"))
    assert events == []
    if failure == "dtype":
        with pytest.raises(ValueError, match="rmi caller dtype"):
            query.collect_schema()
        return
    assert query.collect_schema() == pl.Schema({"RMI_2_1": pl.Float64})
    assert set(events) == {("dtype", "Int64")}
    if failure == "batch":
        with pytest.raises(ValueError, match="rmi caller batch"):
            query.collect(engine="in-memory")
    else:
        assert query.collect(engine="in-memory").to_series().to_list() == [None, None, 2.0**-63]
    assert set(events) == {("dtype", "Int64"), ("batch", "Int64")}
