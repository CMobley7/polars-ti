"""Adjusted EMA normalization, seed selection and backend compatibility."""

import math
from collections import Counter
from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction
from importlib import import_module
from sys import float_info

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.ma import ma
from polars_ti.maps import Imports


def _weighted_observations(values: list[float | int | None], length: int, presma: bool) -> list[float]:
    """Normalize explicit geometric weights over the observed values."""
    finite = [value is not None and math.isfinite(value) for value in values]
    start = 0
    if presma:
        start = next(
            (index for index in range(length - 1, len(values)) if all(finite[index - length + 1 : index + 1])),
            len(values),
        )
    observations: list[Fraction] = []
    decay = Fraction(length - 1, length + 1)
    output: list[float] = []
    for index, value in enumerate(values):
        if index == start and presma:
            observations.append(
                sum(
                    (Fraction(float(item)) for item in values[index - length + 1 : index + 1] if item is not None),
                    Fraction(0),
                )
                / length
            )
        elif index >= start and value is not None and finite[index]:
            observations.append(Fraction(float(value)))
        if observations:
            weights = [decay**exponent for exponent in range(len(observations) - 1, -1, -1)]
            output.append(
                float(sum(weight * price for weight, price in zip(weights, observations, strict=True)) / sum(weights))
            )
        else:
            output.append(math.nan)
    return output


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("presma", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        [],
        [1.0, 2.0],
        [1.0, 2.0, 4.0],
        [1.0, 2.0, 4.0, 8.0],
        [1.0, 2.0, 4.0, None, 8.0, None],
        [1.0, 2.0, 4.0, math.nan, 8.0, math.nan],
        [math.inf, 1.0, 2.0, -math.inf, 1.0, 2.0, 4.0, 8.0, math.inf],
        [1.0, None, 2.0, math.nan, 4.0],
        [None, math.nan, math.inf, -math.inf],
    ],
)
def test_adjusted_ema_normalizes_geometric_weights(values: list[float | None], presma: bool, talib: bool) -> None:
    frame = pl.DataFrame({"close": pl.Series(values, dtype=pl.Float64)})
    expected = _weighted_observations(values, 3, presma)
    query = frame.lazy().select(ti.ema("close", length=3, adjust=True, presma=presma, talib=talib))
    suffix = "" if presma else "_presma0"
    assert query.collect_schema() == pl.Schema({f"EMA_3_adjust1{suffix}": pl.Float64})
    result = query.collect().to_series()
    assert result.null_count() == 0
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-14)


@pytest.mark.parametrize("presma", [True, False])
def test_approved_adjusted_ema_values_and_short_recursive_compatibility(presma: bool) -> None:
    frame = pl.DataFrame({"close": [1.0, 2.0, 4.0, None, 8.0]})
    expected = [math.nan, math.nan, 7 / 3, 7 / 3, 55 / 9] if presma else [1, 5 / 3, 3, 3, 17 / 3]
    result = frame.select(ti.ema("close", length=3, adjust=True, presma=presma, talib=False)).to_series()
    np.testing.assert_allclose(result, expected, rtol=1e-14)
    recursive = frame.head(2).select(ti.ema("close", length=3, presma=presma, talib=False)).to_series()
    assert recursive.name == "EMA_3"
    assert recursive.dtype == pl.Float64
    # Two prices are too few for the mean of three that presma=True starts from.
    np.testing.assert_array_equal(recursive.to_numpy(), [math.nan, math.nan] if presma else [1.0, 1.5])
    full_recursive = frame.select(ti.ema("close", length=3, presma=presma, talib=False)).to_series()
    expected_recursive = [math.nan, math.nan, 7 / 3, 7 / 3, 31 / 6] if presma else [1, 1.5, 2.75, 2.75, 5.375]
    np.testing.assert_allclose(full_recursive.to_numpy(), expected_recursive)


@pytest.mark.parametrize("offset", [-7, -2, 0, 2, 7])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Int8, pl.UInt64])
def test_adjusted_ema_public_paths_schema_and_offsets(dtype: pl.DataType, offset: int) -> None:
    values = (
        [2**63 + 1024, 2**63 + 4096, None, 2**63 + 16384, 2**63 + 32768] if dtype == pl.UInt64 else [1, 2, None, 4, 8]
    )
    series = pl.Series("close", values, dtype=dtype)
    frame = pl.concat([series[:2].to_frame(), series[2:].to_frame()], rechunk=False)
    assert frame.n_chunks() == 2
    expected = _weighted_observations(values, 3, False)
    expected_shifted = [expected[row - offset] if 0 <= row - offset < len(frame) else None for row in range(len(frame))]
    options = dict(length=3, adjust=True, presma=False, offset=offset)
    name = "EMA_3_adjust1_presma0"
    outputs = [
        frame.select(ti.ema("close", **options)).to_series(),
        frame.lazy().select(ma("ema", "close", **options)).collect().to_series(),
        frame.ti.ema(**options).to_series(),
        frame.ti.study(ti.Study(name="adjusted", ti=[{"kind": "ema", **options}]), errors="raise")[name],
    ]
    for result in outputs:
        assert result.name == name
        assert result.dtype == pl.Float64
        assert result.is_null().to_list() == [value is None for value in expected_shifted]
        np.testing.assert_allclose(
            result.to_numpy(),
            [math.nan if value is None else value for value in expected_shifted],
            rtol=0,
            atol=math.ulp(2**63) if dtype == pl.UInt64 else 1e-14,
        )


@pytest.mark.parametrize("presma", [False, True])
def test_adjusted_length_one_observes_current_price_and_carries(presma: bool) -> None:
    frame = pl.DataFrame({"close": [None, 1.0, math.nan, 8.0, math.inf, 2.0]})
    result = frame.select(ti.ema("close", length=1, adjust=True, presma=presma)).to_series()
    np.testing.assert_allclose(result.to_numpy(), [math.nan, 1.0, 1.0, 8.0, 8.0, 2.0])


@pytest.mark.skipif(not Imports["talib"], reason="requires a real TA-Lib installation")
def test_adjusted_route_never_enters_c_and_recursive_route_calls_through(monkeypatch: pytest.MonkeyPatch) -> None:
    import talib

    frame = pl.DataFrame({"close": [1.0, 2.0, 4.0, None, 8.0]})
    original = talib.EMA

    def fail(*args: object, **kwargs: object) -> None:
        pytest.fail("TA-Lib entered in adjusted mode")

    monkeypatch.setattr(talib, "EMA", fail)
    adjusted = frame.select(ti.ema("close", length=3, talib=True, adjust=True)).to_series()
    np.testing.assert_allclose(adjusted.to_numpy(), [math.nan, math.nan, 7 / 3, 7 / 3, 55 / 9])
    calls = 0

    def spy(*args: object, **kwargs: object) -> np.ndarray:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(talib, "EMA", spy)
    recursive = frame.select(ti.ema("close", length=3, talib=True)).to_series()
    assert calls == 1
    assert recursive.name == "EMA_3"
    assert recursive.dtype == pl.Float64
    np.testing.assert_allclose(recursive.to_numpy(), [math.nan, math.nan, 7 / 3, math.nan, math.nan])


_TINY = math.ulp(0.0)
_MAX = float_info.max


def _run_adjusted(values: list[float | None], length: int, presma: bool, talib: bool, offset: int = 0) -> pl.Series:
    frame = pl.Series("close", values, dtype=pl.Float64).to_frame()
    expression = ti.ema("close", length=length, presma=presma, adjust=True, talib=talib, offset=offset)
    return frame.select(expression).to_series()


def _library_adjusted(observations: list[float | None], length: int) -> NDArray[np.float64]:
    return (
        pl.Series(observations, dtype=pl.Float64)
        .ewm_mean(span=length, adjust=True, min_samples=1, ignore_nulls=True)
        .forward_fill()
        .fill_null(math.nan)
        .to_numpy()
    )


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("presma", [False, True])
def test_amendment_length_one_preserves_prices_and_carries_exactly(presma: bool, talib: bool) -> None:
    values = [1e100, 1.0, None, 3.0]
    result = _run_adjusted(values, 1, presma, talib)
    assert result.to_list() == [1e100, 1.0, 1.0, 3.0]


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("presma", [False, True])
def test_amendment_length_one_bypasses_ewm_and_preserves_signed_small_prices(
    monkeypatch: pytest.MonkeyPatch, presma: bool, talib: bool
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        pytest.fail("Length-one adjusted EMA entered EWM or seeded/replayed")

    ema_module = import_module("polars_ti.overlap.ema")
    for name in ("_seed_position", "mean", "_cancellation_trigger", "_stable_suffix"):
        monkeypatch.setattr(ema_module, name, fail, raising=False)
    monkeypatch.setattr(pl.Series, "ewm_mean", fail)
    monkeypatch.setattr(pl.Expr, "ewm_mean", fail)
    values = [None, math.nan, math.inf, -math.inf, -0.0, None, -_TINY, _TINY, -2.0, math.inf, 3.0]
    expected = [math.nan] * 4 + [-0.0, -0.0, -_TINY, _TINY, -2.0, -2.0, 3.0]
    empty = _run_adjusted([], 1, presma, talib)
    assert empty.dtype == pl.Float64 and empty.is_empty()
    missing = _run_adjusted([None, math.inf, -math.inf, math.nan], 1, presma, talib)
    assert missing.is_nan().to_list() == [True] * 4
    for offset in (-2, 0, 2):
        selected = _run_adjusted(values, 1, presma, talib, offset)
        expected_shifted = pl.Series(expected, dtype=pl.Float64).shift(offset)
        assert selected.is_null().equals(expected_shifted.is_null(), check_names=False)
        assert selected.to_numpy().tobytes() == expected_shifted.to_numpy().tobytes()


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("presma", [False, True])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_amendment_recovers_moderate_cancellation(presma: bool, talib: bool, sign: float) -> None:
    initial = [sign * 300_000_000] * (2 if presma else 1)
    values = [*initial, sign * -99_999_990, None]
    actual = _run_adjusted(values, 2, presma, talib)
    expected = [math.nan] * presma + [sign * 300_000_000, sign * 7.5, sign * 7.5]
    np.testing.assert_array_equal(actual.to_numpy(), expected)
    np.testing.assert_array_equal(actual.to_numpy(), _weighted_observations(values, 2, presma))


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize(
    "values,length,presma",
    [
        ([1e308, 1e308, 1e308], 2, True),
        ([-1e308, 1e308], 2, False),
        ([1e308, -1e308, None, -1e308], 2, False),
        ([_MAX, _MAX, _MAX, -_MAX, _MAX], 2, True),
        ([-_MAX, -_MAX, -_MAX, _MAX, -_MAX], 2, True),
        ([_MAX, 3 * _TINY, -_MAX, _TINY], 3, True),
        ([_TINY, 0.0, _TINY, -_TINY], 2, True),
        ([-_TINY, _TINY], 2, False),
        ([_MAX, None, 1e308, math.nan, -1e308, -1e308, None, math.inf, 1e308, -math.inf], 2, True),
    ],
)
def test_amendment_finite_extremes_and_rounded_seed_state(
    values: list[float | None], length: int, presma: bool, talib: bool
) -> None:
    expected = np.asarray(_weighted_observations(values, length, presma))
    actual = _run_adjusted(values, length, presma, talib)
    assert actual.null_count() == 0
    assert actual.is_nan().to_list() == np.isnan(expected).tolist()
    np.testing.assert_array_equal(actual.to_numpy(), expected)


@pytest.mark.parametrize("presma", [False, True])
def test_amendment_future_extremes_preserve_normal_and_subnormal_prefixes(presma: bool) -> None:
    for prefix in ([None, 0.1, 0.2, 0.11, 1.2, math.nan], [_TINY, _TINY, None, _TINY]):
        short = _run_adjusted(prefix, 2, presma, False).to_numpy()
        observed = _run_adjusted([*prefix, _MAX], 2, presma, True).to_numpy()
        expected = _weighted_observations([*prefix, _MAX], 2, presma)
        np.testing.assert_allclose(observed, expected, rtol=1e-14, atol=0)
        assert short.tobytes() == observed[:-1].tobytes()
        if prefix[0] == _TINY:
            np.testing.assert_array_equal(short, [math.nan, _TINY, _TINY, _TINY] if presma else [_TINY] * 4)


@pytest.mark.parametrize("length", [1000, 5000])
def test_amendment_cancellation_uses_uncertainty_from_previous_observations(length: int) -> None:
    values = [10.0] * length + [1.0] * length + [-5.0, None]
    with localcontext() as context:
        context.prec = 100
        decay = Decimal(length - 1) / Decimal(length + 1)
        previous = (10 * decay**length + 1) / (1 + decay**length)
        weight = (1 - decay) / (1 - decay ** (2 * length + 1))
        expected = float((1 - weight) * previous - 5 * weight)
    direct = _library_adjusted(values, length)
    actual = _run_adjusted(values, length, False, True).to_numpy()
    assert direct[:-2].tobytes() == actual[:-2].tobytes()
    assert actual[-2:].tolist() == [expected, expected]


@pytest.mark.parametrize("amplitude,subnormal_row,zero_row", [(_MAX, 2097, 2098), (1.0, 1074, 1075)])
def test_amendment_long_decay_reaches_correct_subnormal_and_zero(
    amplitude: float, subnormal_row: int, zero_row: int
) -> None:
    values = [amplitude, *([0.0] * (zero_row + 12))]
    actual = _run_adjusted(values, 3, False, False).to_numpy()
    for row in (500, 1000, subnormal_row - 1, subnormal_row, zero_row, len(values) - 1):
        assert actual[row] == float(Fraction.from_float(amplitude) / ((1 << (row + 1)) - 1))
    assert actual[subnormal_row] == _TINY
    assert actual[zero_row] == 0.0


def test_amendment_normalization_reduces_working_precision_repeatedly() -> None:
    values = [_MAX if row % 127 == 0 else -_MAX if row % 127 == 7 else 0.0 for row in range(9900)]
    actual = _run_adjusted(values, 3, False, True)
    assert actual.is_finite().all()
    for row in (4094, 4095, 4096, 7200, len(values) - 1):
        powers = sum(
            (1 << index) if value > 0 else -(1 << index) for index, value in enumerate(values[: row + 1]) if value
        )
        expected = float(Fraction.from_float(_MAX) * powers / ((1 << (row + 1)) - 1))
        assert actual[row] == expected


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_amendment_preserves_group_and_chunk_boundaries(talib: bool, offset: int) -> None:
    values = [_MAX, None, 0.125, 0.25, 0.5, None, _MAX, None, -_MAX]
    mirror = [-value if value is not None else None for value in values]
    pairs = [
        {"group": group, "close": price}
        for pair in zip(values, mirror, strict=True)
        for group, price in enumerate(pair)
    ]
    parts = [pl.DataFrame(pairs[start:end]) for start, end in ((0, 6), (6, 12), (12, 14), (14, len(pairs)))]
    frame = pl.concat(parts, rechunk=False)
    assert frame.n_chunks() == 4
    expected = [
        pl.Series(_weighted_observations(sequence, 3, True), dtype=pl.Float64).shift(offset).to_list()
        for sequence in (values, mirror)
    ]
    flattened = [item for pair in zip(*expected, strict=True) for item in pair]
    expr = ti.ema("close", length=3, presma=True, adjust=True, talib=talib, offset=offset).over("group")
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"EMA_3_adjust1": pl.Float64})
    eager, lazy = frame.select(expr).to_series(), query.collect().to_series()
    assert eager.equals(lazy)
    assert lazy.is_null().to_list() == [value is None for value in flattened]
    assert lazy.is_nan().to_list() == [math.isnan(value) if value is not None else None for value in flattened]
    np.testing.assert_allclose(
        lazy.to_numpy(), [math.nan if value is None else value for value in flattened], rtol=1e-14, atol=0
    )


@pytest.mark.parametrize("presma", [False, True])
@pytest.mark.parametrize(
    "price,replay,names",
    [
        (-7.0, 0, "retained-positive"),
        (-7.75, 1, "guarded-positive"),
        (-14.0, 1, "guarded-negative"),
        (-14.5, 0, "retained-negative"),
    ],
)
def test_amendment_cancellation_guard_boundary(
    monkeypatch: pytest.MonkeyPatch, presma: bool, price: float, replay: int, names: str
) -> None:
    calls = _spy_adjusted_operations(monkeypatch)
    prices = [30.0] * (2 if presma else 1) + [price, None]
    direct = _library_adjusted([None, *prices[1:]] if presma else prices, 2)
    calls.clear()
    adjusted = _run_adjusted(prices, 2, presma, False).to_numpy()
    expected = _weighted_observations(prices, 2, presma)
    np.testing.assert_allclose(adjusted, expected, rtol=1e-14, atol=0, err_msg=names)
    split = (2 if presma else 1) if replay else len(prices)
    assert adjusted[:split].tobytes() == direct[:split].tobytes()
    assert calls["ewm_mean"] == 1
    assert calls["_cancellation_trigger"] == 1
    assert calls["_stable_suffix"] == replay


def _spy_adjusted_operations(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    module = import_module("polars_ti.overlap.ema")
    calls: Counter[str] = Counter()

    def wrapping[Result](name: str, operation: Callable[..., Result]) -> Callable[..., Result]:
        def wrapped(*args: object, **kwargs: object) -> Result:
            calls[name] += 1
            return operation(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(pl.Series, "ewm_mean", wrapping("ewm_mean", pl.Series.ewm_mean))
    for name in ("mean", "_seed_position", "_cancellation_trigger", "_stable_suffix"):
        operation = getattr(module, name, None)
        if operation is not None:
            monkeypatch.setattr(module, name, wrapping(name, operation))
    return calls


@pytest.mark.parametrize("presma", [False, True])
@pytest.mark.parametrize("alternating", [False, True])
def test_amendment_ordinary_stream_reuses_library_and_constant_passes(
    monkeypatch: pytest.MonkeyPatch, alternating: bool, presma: bool
) -> None:
    core = [1.0, -1.0] * 64 if alternating else [1.0 + (row % 11) / 10 for row in range(128)]
    prices = [1.0, *core] if presma else core
    direct = _library_adjusted([None, *prices[1:]] if presma else prices, 2)
    calls = _spy_adjusted_operations(monkeypatch)
    actual = _run_adjusted(prices, 2, presma, False).to_numpy()
    assert actual.tobytes() == direct.tobytes()
    np.testing.assert_allclose(actual, _weighted_observations(prices, 2, presma), rtol=1e-14, atol=0)
    assert calls["ewm_mean"] == 1
    assert calls["mean"] == calls["_seed_position"] == int(presma)
    assert calls["_cancellation_trigger"] == int(alternating)
    assert calls["_stable_suffix"] == 0


def test_amendment_magnitude_hazard_replays_once_without_uncertainty_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _spy_adjusted_operations(monkeypatch)
    values = [_MAX, None, 1.0, None, 2.0, 3.0, _MAX, -_MAX]
    actual = _run_adjusted(values, 3, True, True).to_numpy()
    np.testing.assert_allclose(actual, _weighted_observations(values, 3, True), rtol=1e-14, atol=0)
    assert calls == {"ewm_mean": 1, "mean": 1, "_seed_position": 1, "_stable_suffix": 1}
