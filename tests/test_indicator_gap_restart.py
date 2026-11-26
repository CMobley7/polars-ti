"""Public EMA and KAMA finite-run restart and compatibility tests."""

import math
import subprocess
import sys
from collections.abc import Callable
from fractions import Fraction
from sys import float_info
from typing import Literal

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.ma import ma
from polars_ti.maps import Imports
from tests._talib_reference import flat_rsi_reference

_NAN = math.nan
_PRICES = [None, 1.0, 2.0, 4.0, 8.0, None, 16.0, 32.0, 64.0, 128.0, None, 3.0, None, 4.0, 8.0, 16.0, 32.0, None]
_C = pytest.mark.skipif(not Imports["talib"], reason="requires installed TA-Lib")


def _assert_values(series: pl.Series, expected: list[float | None], *, rtol: float = 2e-14) -> None:
    assert series.dtype == pl.Float64
    assert series.is_null().to_list() == [value is None for value in expected]
    assert series.is_nan().fill_null(False).to_list() == [value is not None and math.isnan(value) for value in expected]
    np.testing.assert_allclose(
        series.to_numpy(),
        [math.nan if value is None else value for value in expected],
        rtol=rtol,
        atol=0.0,
    )


def _ema_weights(prices: list[float | None], length: int, presma: bool, adjust: bool) -> list[float | None]:
    """Evaluate each available prefix with explicit independent EMA weights."""
    active: list[Fraction] = []
    result: list[float | None] = []
    alpha = Fraction(2, length + 1)
    decay = 1 - alpha
    for price in prices:
        if price is None or not math.isfinite(price):
            active.clear()
            result.append(_NAN)
            continue
        active.append(Fraction(price))
        if presma and len(active) < length:
            result.append(_NAN)
            continue
        observations = [sum(active[:length]) / length, *active[length:]] if presma else active
        weights = [decay**age for age in reversed(range(len(observations)))]
        if not adjust:
            weights[1:] = [weight * alpha for weight in weights[1:]]
        result.append(
            float(sum(value * weight for value, weight in zip(observations, weights, strict=True)) / sum(weights))
        )
    return result


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("presma", [False, True])
@pytest.mark.parametrize("adjust", [False, True])
def test_ema_restarts_all_seed_and_weight_combinations(requested: bool, presma: bool, adjust: bool) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    expr = ti.ema("close", np.int32(3), requested, presma, adjust, 0, gap_policy="restart")
    name = "EMA_3" + ("_adjust1" if adjust else "") + ("" if presma else "_presma0") + "_gaprestart"
    lazy = frame.lazy().select(expr)
    assert lazy.collect_schema() == pl.Schema({name: pl.Float64})
    result = lazy.collect().to_series()
    expected = _ema_weights(_PRICES, 3, presma, adjust)
    _assert_values(result, expected)
    assert result.equals(frame.select(expr).to_series())
    ready = [row for row, value in enumerate(result) if math.isfinite(value)]
    assert ready == ([3, 4, 8, 9, 15, 16] if presma else [1, 2, 3, 4, 6, 7, 8, 9, 11, 13, 14, 15, 16])
    if presma:
        assert result[8] == pytest.approx(112 / 3)
        assert result[9] == pytest.approx(880 / 9 if adjust else 248 / 3)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("fast", [2, 4])
def test_kama_restarts_with_independent_native_and_c_seeds(requested: bool, fast: int) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    expr = ti.kama("close", np.uint64(3), fast, 30, requested, 0, gap_policy="restart")
    name = f"KAMA_3_{fast}_30_gaprestart"
    lazy = frame.lazy().select(expr)
    assert lazy.collect_schema() == pl.Schema({name: pl.Float64})
    expected = [_NAN] * len(frame)
    if fast == 2 and requested and Imports["talib"]:
        expected[4], expected[9], expected[16] = 52 / 9, 832 / 9, 208 / 9
    else:
        last = 131 / 27 if fast == 2 else 81 / 25
        expected[3], expected[4] = 7 / 3, last
        expected[8], expected[9] = 112 / 3, last * 16
        expected[15], expected[16] = 28 / 3, last * 4
    result = lazy.collect().to_series()
    _assert_values(result, expected)
    assert result.equals(frame.select(expr).to_series())


@pytest.mark.parametrize("indicator", [ti.ema, ti.kama])
@pytest.mark.parametrize("bad", ["Restart", "", "skip", "propagate"])
def test_gap_policy_only_accepts_exact_options(indicator: Callable[..., pl.Expr], bad: str) -> None:
    with pytest.raises(ValueError, match="gap_policy.*legacy.*restart"):
        indicator("close", gap_policy=bad)


@pytest.mark.parametrize("indicator", [ti.ema, ti.kama])
@pytest.mark.parametrize("bad", [None, True, 0])
def test_gap_policy_rejects_nonstrings(indicator: Callable[..., pl.Expr], bad: bool | int | None) -> None:
    with pytest.raises(TypeError, match="gap_policy"):
        indicator("close", gap_policy=bad)


@pytest.mark.parametrize("indicator", [ti.ema, ti.kama])
@pytest.mark.parametrize(
    "bad",
    [-1, np.int64(-(2**63)), 0, True, np.bool_(False), 2.0, "3", np.timedelta64(3, "ns"), np.timedelta64("NaT", "ns")],
)
def test_restart_requires_a_genuine_positive_integer_period(
    indicator: Callable[..., pl.Expr], bad: int | float | str | np.generic
) -> None:
    with pytest.raises(ValueError, match="length"):
        indicator("close", bad, gap_policy="restart")


@pytest.mark.parametrize("indicator", [ti.ema, ti.kama])
def test_gap_policy_is_keyword_only(indicator: Callable[..., pl.Expr]) -> None:
    with pytest.raises(TypeError, match="positional"):
        indicator("close", 3, True, True, False, 0, "restart")


@pytest.mark.parametrize("gap", [None, _NAN, math.inf, -math.inf])
def test_restart_honors_adjacent_gaps_and_interrupted_seeds(gap: float | None) -> None:
    prices = [gap, 1.0, 2.0, gap, gap, 4.0, 8.0, 16.0, 32.0, gap]
    frame = pl.DataFrame({"close": prices})
    result = frame.select(
        ti.ema("close", 3, talib=False, gap_policy="restart"),
        ti.kama("close", 3, talib=False, gap_policy="restart"),
    )
    _assert_values(result.to_series(0), [_NAN] * 7 + [28 / 3, 62 / 3, _NAN])
    _assert_values(result.to_series(1), [_NAN] * 7 + [28 / 3, 524 / 27, _NAN])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Int16])
@pytest.mark.parametrize("prices", [[], [None] * 4, [1, 2], [1, 2, 4], [1, 2, 4, 8]])
def test_restart_has_typed_empty_short_and_first_complete_seeds(
    prices: list[int | None], dtype: pl.DataType, requested: bool
) -> None:
    frame = pl.Series("close", prices, dtype=dtype).to_frame()
    query = frame.lazy().select(
        ti.ema("close", 3, talib=requested, gap_policy="restart"),
        ti.ema("close", 3, talib=requested, adjust=True, gap_policy="restart"),
        ti.kama("close", 3, talib=requested, gap_policy="restart"),
    )
    assert query.collect_schema() == pl.Schema(
        {"EMA_3_gaprestart": pl.Float64, "EMA_3_adjust1_gaprestart": pl.Float64, "KAMA_3_2_30_gaprestart": pl.Float64}
    )
    result = query.collect()
    expected = [[_NAN] * len(prices) for _ in range(3)]
    if prices and prices[0] is not None and len(prices) >= 3:
        for ema_values in expected[:2]:
            ema_values[2] = 7 / 3
        if len(prices) == 4:
            expected[0][3] = 31 / 6
            expected[1][3] = 55 / 9
        if requested and Imports["talib"]:
            if len(prices) == 4:
                expected[2][3] = 52 / 9
        else:
            expected[2][2] = 7 / 3
            if len(prices) == 4:
                expected[2][3] = 131 / 27
    for column, spans in zip(result, expected, strict=True):
        _assert_values(column, spans)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("presma", [False, True])
@pytest.mark.parametrize("adjust", [False, True])
def test_ema_length_one_never_carries_across_gap(requested: bool, presma: bool, adjust: bool) -> None:
    frame = pl.DataFrame({"close": [3.0, None, 4.0, 8.0, math.inf, -5.0]})
    result = frame.select(ti.ema("close", 1, requested, presma, adjust, 0, gap_policy="restart")).to_series()
    _assert_values(result, [3.0, _NAN, 4.0, 8.0, _NAN, -5.0])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("fast", [2, 4])
def test_kama_length_one_preserves_selected_finite_segment_algorithm(requested: bool, fast: int) -> None:
    frame = pl.DataFrame({"close": [3.0, None, 4.0, 8.0]})
    result = frame.select(ti.kama("close", 1, fast, 30, requested, 0, gap_policy="restart")).to_series()
    last = 8.0 if requested and fast == 2 and Imports["talib"] else 52 / 9 if fast == 2 else 116 / 25
    _assert_values(result, [3.0, _NAN, 4.0, last])


@pytest.mark.parametrize("offset", [-30, -1, 0, 2, 30])
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("fast", [2, 4])
def test_restart_offsets_follow_row_alignment_and_indicator_padding(offset: int, requested: bool, fast: int) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    result = frame.select(
        ti.ema("close", 3, requested, False, True, offset, gap_policy="restart"),
        ti.kama("close", 3, fast, 30, requested, offset, gap_policy="restart"),
    )
    ema_expected = _ema_weights(_PRICES, 3, False, True)
    kama_expected = [_NAN] * len(_PRICES)
    if fast == 2 and requested and Imports["talib"]:
        kama_expected[4], kama_expected[9], kama_expected[16] = 52 / 9, 832 / 9, 208 / 9
    else:
        last = 131 / 27 if fast == 2 else 81 / 25
        for start, factor in [(3, 1), (8, 16), (15, 4)]:
            kama_expected[start] = factor * 7 / 3
            kama_expected[start + 1] = last * factor
    _assert_values(
        result.to_series(0),
        [ema_expected[row - offset] if 0 <= row - offset < len(frame) else None for row in range(len(frame))],
    )
    _assert_values(
        result.to_series(1),
        [kama_expected[row - offset] if 0 <= row - offset < len(frame) else _NAN for row in range(len(frame))],
    )


@pytest.mark.parametrize("presma", [False, True])
def test_adjusted_restart_keeps_exact_segment_prefix_before_future_extremes(presma: bool) -> None:
    tiny = math.ulp(0.0)
    original = [0.0, 0.0, 3 * tiny, 0.0, None, tiny, 2 * tiny, 3 * tiny]
    extended = [*original, float_info.max, None, 18.0, 20.0, 22.0, 23.0, -math.inf]
    frame = pl.DataFrame({"close": extended})
    expr = ti.ema("close", 3, talib=True, presma=presma, adjust=True, gap_policy="restart")
    full = frame.lazy().select(expr).collect().to_series()
    short = frame.head(len(original)).select(expr).to_series()
    assert [value.hex() for value in full[: len(original)]] == [value.hex() for value in short]
    expected = _ema_weights(extended, 3, presma, True)
    assert [value.hex() for value in full[: len(original)]] == [value.hex() for value in expected[: len(original)]]
    _assert_values(full, expected)


def test_restart_group_and_chunk_boundaries_are_independent() -> None:
    a = _PRICES
    b = [float(price * 2) if price is not None else None for price in reversed(a)]
    prices = [item for pair in zip(a, b, strict=True) for item in pair]
    frame = pl.DataFrame({"market": ["A", "B"] * len(a), "close": prices})
    chunks = pl.concat([frame[:7], frame[7:15], frame[15:]], rechunk=False)
    assert chunks.n_chunks() == 3
    ema = ti.ema("close", 3, talib=False, presma=False, gap_policy="restart")
    kama = ti.kama("close", 3, talib=False, gap_policy="restart")
    result = chunks.lazy().with_columns(ema.over("market"), kama.over("market")).collect()
    assert result.equals(frame.with_columns(ema.over("market"), kama.over("market")))
    for market, values in [("A", a), ("B", b)]:
        part = result.filter(pl.col("market") == market)
        _assert_values(part["EMA_3_presma0_gaprestart"], _ema_weights(values, 3, False, False))
        reference = pl.DataFrame({"close": values}).select(kama).to_series()
        assert part["KAMA_3_2_30_gaprestart"].equals(reference)


def test_restart_names_coexist_through_append_alias_study_and_ma_dispatch() -> None:
    frame = pl.DataFrame({"close": _PRICES})
    expressions = [
        ti.ema("close", 3, talib=False),
        ma("EMA", "close", length=3, talib=False, gap_policy="restart"),
        ti.ema("close", 3, talib=False, presma=False, gap_policy="restart"),
        ti.ema("close", 3, talib=False, adjust=True, gap_policy="restart"),
        ti.ema("close", 3, talib=False, presma=False, adjust=True, gap_policy="restart"),
        ti.kama("close", 3, talib=False),
        ti.kama("close", 3, talib=False, gap_policy="restart"),
    ]
    names = [
        "EMA_3",
        "EMA_3_gaprestart",
        "EMA_3_presma0_gaprestart",
        "EMA_3_adjust1_gaprestart",
        "EMA_3_adjust1_presma0_gaprestart",
        "KAMA_3_2_30",
        "KAMA_3_2_30_gaprestart",
    ]
    result = frame.select(*expressions)
    assert result.columns == names
    assert frame.select(expressions[1].alias("restarted"))["restarted"].equals(result[names[1]], check_names=False)
    assert frame.ti.ema(length=3, talib=False, gap_policy="restart", col_names=("labeled",))["labeled"].equals(
        result[names[1]], check_names=False
    )
    kinds = ("ema", "kama")
    for reverse in (False, True):
        policies = ("restart", "legacy") if reverse else ("legacy", "restart")
        appended = frame
        for policy in policies:
            for kind in kinds:
                appended = getattr(appended.ti, kind)(length=3, talib=False, gap_policy=policy, append=True)
        assert appended.select(names[0], names[1], *names[-2:]).equals(result.select(names[0], names[1], *names[-2:]))
    study = ti.Study(
        name="legacy and restart together",
        ti=[dict(kind=kind, length=3, gap_policy=policy) for kind in kinds for policy in ("legacy", "restart")],
    )
    assert (
        frame.ti.study(study, talib=False, errors="raise")
        .select(names[0], names[1], *names[-2:])
        .equals(result.select(names[0], names[1], *names[-2:]))
    )


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("fast", [2, 4])
def test_kama_restart_prefix_survives_future_finite_and_nonfinite_prices(requested: bool, fast: int) -> None:
    prices = [1.0, 2.0, 4.0, 8.0, None, 4.0, 8.0, 16.0, 32.0]
    frame = pl.DataFrame({"close": [*prices, 27.0, 25.0, -math.inf, 3.0, 7.0, 11.0]})
    expr = ti.kama("close", 3, fast=fast, talib=requested, gap_policy="restart")
    assert frame.select(expr).to_series()[: len(prices)].equals(frame.head(len(prices)).select(expr).to_series())


@_C
def test_restart_calls_c_only_on_eligible_finite_slices(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    first = np.array([1.0, 2.0, 4.0, 8.0])
    second = np.array([7.0, 10.0, 11.0, 15.0, 20.0])
    prices = [None, *first, math.inf, *second, None, 3.0, None]
    frame = pl.DataFrame({"close": prices})
    calls: list[tuple[str, list[float]]] = []
    kernels = {"EMA": talib.EMA, "KAMA": talib.KAMA}

    def watch(name: str) -> Callable[..., NDArray[np.float64]]:
        def compute(values: NDArray[np.float64], *, timeperiod: int) -> NDArray[np.float64]:
            assert timeperiod == 3 and np.isfinite(values).all()
            calls.append((name, values.tolist()))
            return kernels[name](values, timeperiod=timeperiod)

        return compute

    for name in kernels:
        monkeypatch.setattr(talib, name, watch(name))
    for name, indicator in (("EMA", ti.ema), ("KAMA", ti.kama)):
        predicted = [
            _NAN,
            *kernels[name](first, timeperiod=3),
            _NAN,
            *kernels[name](second, timeperiod=3),
            _NAN,
            _NAN,
            _NAN,
        ]
        _assert_values(frame.select(indicator("close", 3, gap_policy="restart")).to_series(), predicted)
    assert calls == [
        ("EMA", first.tolist()),
        ("EMA", second.tolist()),
        ("KAMA", first.tolist()),
        ("KAMA", second.tolist()),
    ]
    frame.select(
        ti.ema("close", 3, talib=True, adjust=True, gap_policy="restart"),
        ti.ema("close", 3, talib=True, presma=False, gap_policy="restart"),
        ti.kama("close", 3, fast=4, talib=True, gap_policy="restart"),
    )
    assert len(calls) == 4


@_C
def test_c_kama_restart_uses_configured_unstable_period_in_each_run() -> None:
    # TA-Lib unstable periods are process globals. Exercise changes in a child.
    code = r"""
import numpy as np
import polars as pl
import polars_ti as ti
import talib

first = np.arange(1., 9.)
second = first * 2.
frame = pl.DataFrame({"close": [None, *first, float("inf"), *second, None]})
expressions = {length: ti.kama("close", length, gap_policy="restart") for length in (1, 3)}
previous = talib.get_unstable_period("KAMA")
try:
    for unstable in (0, 2):
        talib.set_unstable_period("KAMA", unstable)
        for length in (1, 3):
            a = talib.KAMA(first, timeperiod=length)
            b = talib.KAMA(second, timeperiod=length)
            lookback = (0 if length == 1 else length) + unstable
            assert np.flatnonzero(np.isfinite(a))[0] == lookback
            assert np.flatnonzero(np.isfinite(b))[0] == lookback
            result = frame.select(expressions[length]).to_series()
            assert result.dtype == pl.Float64 and result.null_count() == 0
            np.testing.assert_array_equal(result.to_numpy(), [np.nan, *a, np.nan, *b, np.nan])
finally:
    talib.set_unstable_period("KAMA", previous)
assert talib.get_unstable_period("KAMA") == previous
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@_C
@pytest.mark.parametrize("name,indicator", [("EMA", ti.ema), ("KAMA", ti.kama)])
@pytest.mark.parametrize("prices", [[], [None] * 4, [1.0, 2.0]])
def test_c_restart_checks_periods_before_looking_for_finite_runs(
    name: str, indicator: Callable[..., pl.Expr], prices: list[float | None]
) -> None:
    import talib

    close = pl.Series("close", prices, dtype=pl.Float64)
    with pytest.raises(Exception, match="TA_BAD_PARAM") as direct:
        getattr(talib, name)(np.array([1.0]), timeperiod=100_001)
    with pytest.raises(type(direct.value), match="TA_BAD_PARAM"):
        close.to_frame().select(indicator("close", np.int32(100_001), gap_policy="restart"))

    result = close.to_frame().select(indicator("close", 100_000, gap_policy="restart")).to_series()
    _assert_values(result, [_NAN] * len(close))


@pytest.mark.parametrize("requested", [False, True])
def test_ineligible_c_kama_preserves_native_large_period_short_circuit(requested: bool) -> None:
    frame = pl.DataFrame({"close": [1.0, 2.0, None, 4.0]})
    result = frame.select(ti.kama("close", 100_001, fast=4, talib=requested, gap_policy="restart")).to_series()
    assert result.name == "KAMA_100001_4_30_gaprestart"
    _assert_values(result, [_NAN] * 4)


_MAX_FIRST_PRICE_LENGTH = (1 << 63) - 2


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("length", [np.int64(2**63 - 1), np.uint64(2**63), np.uint64(2**64 - 1), 2**100])
def test_restart_first_price_ema_validates_signed_kernel_boundary_at_construction(
    length: int | np.integer, requested: bool, adjust: bool
) -> None:
    with pytest.raises(ValueError, match=r"length.*first-price.*9223372036854775806"):
        ti.ema("close", length, requested, False, adjust, gap_policy="restart")


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("length", [2**63 - 3, np.int64(_MAX_FIRST_PRICE_LENGTH), np.uint64(_MAX_FIRST_PRICE_LENGTH)])
def test_restart_first_price_ema_matches_fraction_weights_at_upper_periods(
    length: int | np.integer, requested: bool, adjust: bool
) -> None:
    price = 2**62
    frame = pl.DataFrame({"close": [0.0, float(price), None, float(price), -float(price), _NAN, 16.0]})
    expr = ti.ema("close", length, requested, False, adjust, gap_policy="restart")
    name = f"EMA_{int(length)}{'_adjust1' if adjust else ''}_presma0_gaprestart"
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({name: pl.Float64})
    result = query.collect().to_series()
    assert frame.select(expr).to_series().equals(result)

    alpha = Fraction(int(length) + 1, 2 * int(length)) if adjust else Fraction(2, int(length) + 1)
    expected = [0.0, float(price * alpha), _NAN, float(price), float(price * (1 - 2 * alpha)), _NAN, 16.0]
    _assert_values(result, expected)
    assert [value.hex() for value in result] == [value.hex() for value in expected]


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("length", [np.int64(2**63 - 1), np.uint64(2**63), np.uint64(2**64 - 1), 2**100])
@pytest.mark.parametrize("prices", [[], [None, _NAN, math.inf, -math.inf], [1.0, None, -4.0, math.inf]])
def test_unseedable_local_restart_period_stays_typed_and_aligned(
    prices: list[float | None], length: int | np.integer, requested: bool
) -> None:
    frame = pl.Series("close", prices, dtype=pl.Float64).to_frame()
    native_request = requested and not Imports["talib"]
    expressions = [
        ti.ema("close", length, talib=native_request, offset=1, gap_policy="restart"),
        ti.ema("close", length, talib=requested, adjust=True, offset=1, gap_policy="restart"),
        ti.kama("close", length, talib=native_request, offset=1, gap_policy="restart"),
        ti.kama("close", length, talib=requested, fast=4, offset=1, gap_policy="restart"),
    ]
    names = [
        f"EMA_{int(length)}_gaprestart",
        f"EMA_{int(length)}_adjust1_gaprestart",
        f"KAMA_{int(length)}_2_30_gaprestart",
        f"KAMA_{int(length)}_4_30_gaprestart",
    ]
    query = frame.lazy().select(expressions)
    assert query.collect_schema() == pl.Schema(dict.fromkeys(names, pl.Float64))
    result = query.collect()
    assert result.equals(frame.select(expressions))
    for output in result:
        expected = [_NAN] * len(frame)
        if prices and output.name.startswith("EMA"):
            expected[0] = None
        _assert_values(output, expected)


@_C
@pytest.mark.parametrize("name,indicator", [("EMA", ti.ema), ("KAMA", ti.kama)])
@pytest.mark.parametrize("length", [100_001, 2**31 - 1, 2**31, np.uint64(2**64 - 1)])
def test_restart_c_period_diagnostics_match_the_binding_at_construction(
    length: int | np.integer, name: str, indicator: Callable[..., pl.Expr]
) -> None:
    import talib

    error_type = OverflowError if int(length) >= 2**31 else Exception
    marker = None if int(length) >= 2**31 else rf"TA_{name}.*TA_BAD_PARAM"
    with pytest.raises(error_type, match=marker) as baseline:
        getattr(talib, name)(np.array([1.0, 2.0]), timeperiod=int(length))
    with pytest.raises(type(baseline.value), match=marker):
        indicator("close", length, gap_policy="restart")


_DecimalRoute = tuple[Callable[..., pl.Expr], dict[str, bool | int], str, Literal["local", "first", "c"]]
_DECIMAL_ROUTES: tuple[_DecimalRoute, ...] = (
    (ti.ema, {}, "EMA_{}_gaprestart", "c"),
    (ti.ema, {"adjust": True}, "EMA_{}_adjust1_gaprestart", "local"),
    (ti.ema, {"presma": False}, "EMA_{}_presma0_gaprestart", "first"),
    (ti.ema, {"presma": False, "adjust": True}, "EMA_{}_adjust1_presma0_gaprestart", "first"),
    (ti.kama, {}, "KAMA_{}_2_30_gaprestart", "c"),
    (ti.kama, {"fast": 4}, "KAMA_{}_4_30_gaprestart", "local"),
)


def _assert_decimal_route(digits: int, index: int, requested: bool) -> None:
    indicator, options, output_name, route = _DECIMAL_ROUTES[index]
    at_limit, over_limit = 10**digits - 1, 10**digits
    if route == "first":
        with pytest.raises(ValueError, match=r"length.*first-price.*9223372036854775806"):
            indicator("close", over_limit, talib=requested, gap_policy="restart", **options)
        return
    if route == "c" and requested and Imports["talib"]:
        import talib

        kernel = talib.EMA if indicator is ti.ema else talib.KAMA
        with pytest.raises(OverflowError) as direct:
            kernel(np.array([1.0, 2.0]), timeperiod=over_limit)
        with pytest.raises(type(direct.value)):
            indicator("close", over_limit, talib=requested, gap_policy="restart", **options)
        return

    expr = indicator("close", at_limit, talib=requested, gap_policy="restart", **options)
    name = output_name.format("9" * digits)
    for prices in ([], [1.0, None, -4.0, math.inf]):
        frame = pl.Series("close", prices, dtype=pl.Float64).to_frame()
        query = frame.lazy().select(expr)
        assert query.collect_schema() == pl.Schema({name: pl.Float64})
        result = query.collect()
        assert result.equals(frame.select(expr))
        _assert_values(result[name], [_NAN] * len(prices))
    with pytest.raises(ValueError, match=r"length.*decimal conversion limit.*restart output names"):
        indicator("close", over_limit, talib=requested, gap_policy="restart", **options)


def _assert_negative_decimal_period(digits: int) -> None:
    for indicator in (ti.ema, ti.kama):
        with pytest.raises(ValueError, match=r"length.*positive"):
            indicator("close", -(10**digits), gap_policy="restart")


@pytest.mark.skipif(sys.get_int_max_str_digits() != 4300, reason="stock decimal conversion limit is 4300")
@pytest.mark.parametrize("index", range(len(_DECIMAL_ROUTES)))
@pytest.mark.parametrize("requested", [False, True])
def test_restart_period_error_precedence_at_stock_decimal_boundary(index: int, requested: bool) -> None:
    _assert_decimal_route(4300, index, requested)


def test_restart_negative_period_does_not_need_to_format_integer() -> None:
    _assert_negative_decimal_period(4300)


@pytest.mark.parametrize("digits", [640, 4300])
def test_restart_uses_child_interpreter_decimal_limit_without_changing_it(digits: int) -> None:
    code = f"""
import sys
from tests.test_indicator_gap_restart import _assert_decimal_route, _assert_negative_decimal_period, _DECIMAL_ROUTES

assert sys.get_int_max_str_digits() == {digits}
for index in range(len(_DECIMAL_ROUTES)):
    for requested in (False, True):
        _assert_decimal_route({digits}, index, requested)
_assert_negative_decimal_period({digits})
assert sys.get_int_max_str_digits() == {digits}
"""
    result = subprocess.run(
        [sys.executable, "-X", f"int_max_str_digits={digits}", "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_first_price_period_boundary_only_applies_to_restart() -> None:
    length = np.int64(2**63 - 1)
    implicit = ti.ema("close", length, talib=False, presma=False)
    explicit = ti.ema("close", length, talib=False, presma=False, gap_policy="legacy")
    assert implicit.meta.output_name() == explicit.meta.output_name() == "EMA_9223372036854775807"


@pytest.mark.parametrize("requested", [False, True])
def test_legacy_ema_and_kama_retain_historical_row_masks_and_gap_state(requested: bool) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    result = frame.select(
        ti.ema("close", 3, requested),
        ti.ema("close", 3, requested, True, True),
        ti.kama("close", 3, 2, 30, requested),
    )
    assert result.columns == ["EMA_3", "EMA_3_adjust1", "KAMA_3_2_30"]
    if requested and Imports["talib"]:
        _assert_values(result["EMA_3"], [_NAN] * 3 + [7 / 3, 31 / 6] + [_NAN] * 13)
        _assert_values(result["KAMA_3_2_30"], [_NAN] * 4 + [52 / 9] + [_NAN] * 13)
    else:
        recursive = result["EMA_3"]
        assert recursive.is_nan().to_list() == [True] * 3 + [False] * 15
        assert recursive.null_count() == 0
        assert recursive[4:6].to_list() == pytest.approx([31 / 6] * 2)
        assert recursive[6] == pytest.approx(127 / 12)
        _assert_values(result["KAMA_3_2_30"], [_NAN] * 3 + [7 / 3, 131 / 27] + [_NAN] * 13)
    adjusted = result["EMA_3_adjust1"]
    assert adjusted.is_nan().to_list() == [True] * 3 + [False] * 15
    assert adjusted.null_count() == 0
    assert adjusted[4:6].to_list() == pytest.approx([55 / 9] * 2)


@pytest.mark.parametrize("requested", [False, True])
def test_explicit_legacy_keeps_positional_controls_and_aliases(requested: bool) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    explicit = frame.select(
        ti.ema("close", 3, requested, False, False, -1, gap_policy="legacy"),
        ti.ema("close", 3, requested, False, True, 2, gap_policy="legacy"),
        ti.kama("close", 3, 4, 30, requested, 3, gap_policy="legacy"),
    )
    assert explicit.equals(
        frame.select(
            ti.ema("close", 3, requested, False, False, -1),
            ti.ema("close", 3, requested, False, True, 2),
            ti.kama("close", 3, 4, 30, requested, 3),
        )
    )


@pytest.mark.parametrize("requested", [False, True])
def test_dependent_macd_and_qqe_defaults_preserve_gap_masks_and_values(requested: bool) -> None:
    frame = pl.DataFrame({"close": _PRICES})
    result = frame.select(
        ti.macd("close", 2, 3, 2, talib=requested),
        ti.qqe("close", 3, smooth=2, talib=requested),
    ).unnest(pl.all())
    assert result.columns == [
        "MACD_2_3_2",
        "MACDs_2_3_2",
        "MACDh_2_3_2",
        "QQE_3_2_4.236",
        "QQE_3_2_4.236_RSIMA",
        "QQEl_3_2_4.236",
        "QQEs_3_2_4.236",
    ]
    if requested and Imports["talib"]:
        macd_masks = ["xxxxVxxxxxxxxxxxxx"] * 3
        qqe_masks = ["xxxxxVVVVVVVVVVVVV", "xxxxxVVVVVVVVVVVVV", "xxxxxxVVVVVVVVVVVV", "xxxxxxxxxxxxxxxxxx"]
        assert result.row(4)[:3] == pytest.approx((7 / 6, 11 / 12, 1 / 4))
        expected_rsima = 50 / 81 if flat_rsi_reference() == 0 else 50 + 25 / 81
        assert result.row(9)[3:6] == pytest.approx((0.0, expected_rsima, 0.0))
    else:
        macd_masks = ["xxxVVVVVVVVVVVVVVV", "xxxxVVVVVVVVVVVVVV", "xxxxVVVVVVVVVVVVVV"]
        qqe_masks = ["xxxVVVVVVVVVVVVVVV", "xxxVVVVVVVVVVVVVVV", "xxxxVVVVVVVVVxVVVV", "xxxxxxxxxxxxxVxxxx"]
        assert result.row(5)[:3] == pytest.approx((11 / 9, 125 / 108, 7 / 108))
        assert result.row(9)[3:6] == pytest.approx((0.0, 100.0, 0.0))
        assert result.row(13)[6] == 100.0
    for column, expected in zip(result, macd_masks + qqe_masks, strict=True):
        assert column.dtype == pl.Float64 and column.null_count() == 0
        assert "".join("x" if is_nan else "V" for is_nan in column.is_nan()) == expected


@pytest.mark.parametrize("requested", [False, True])
def test_hilbert_trendmode_preserves_nullable_dtype_and_undefined_tail(requested: bool) -> None:
    prices = [100.0 + math.sin(row / 9) for row in range(300)]
    ungapped = pl.DataFrame({"close": prices})
    values = [None, *prices[:150], math.inf, *prices[150:]]
    gapped = pl.DataFrame({"close": values})
    expr = ti.ht_trendmode("close", talib=requested)
    result = gapped.lazy().select(expr)
    assert result.collect_schema() == pl.Schema({"HT_TRENDMODE": pl.Int32})
    collected = result.collect().to_series()
    expected = ungapped.select(expr).to_series()[:150]
    assert expected.null_count() < len(expected)
    assert collected[0] is None
    assert collected[1:151].equals(expected)
    assert collected[151:].null_count() == len(collected) - 151
