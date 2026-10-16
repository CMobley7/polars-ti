"""Native MAD/MD/CCI exact causality and independent current-window references."""

import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.overlap.mavp import mavp
from polars_ti.statistics.mad import nb_mad
from polars_ti.utils._order_stats import rolling_mad, variable_mean
from polars_ti.utils._rolling import rolling_sum

FloatArray = NDArray[np.float64]
Kernel = Callable[[FloatArray, int], FloatArray]


def _candles(rows: int = 768) -> pl.DataFrame:
    indices = np.arange(rows, dtype=np.float64)
    close = 100.0 + 0.02 * indices + 12.0 * np.sin(indices / 19.0) + 4.0 * np.sin(indices / 3.7)
    close += 10.0 * ((indices // 61) % 2)
    opens = np.r_[close[0] - 0.5, close[:-1]]
    return pl.DataFrame({"close": close, "high": np.maximum(opens, close) + 0.3, "low": np.minimum(opens, close) - 0.3})


def _assert_bits(actual: FloatArray, expected: FloatArray) -> None:
    assert actual.dtype == expected.dtype == np.float64
    np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


def _assert_frame_bits(actual: pl.DataFrame, expected: pl.DataFrame) -> None:
    assert actual.schema == expected.schema
    assert actual.columns == expected.columns
    for column in actual.columns:
        np.testing.assert_array_equal(actual[column].is_null().to_numpy(), expected[column].is_null().to_numpy())
        _assert_bits(actual[column].to_numpy(), expected[column].to_numpy())


def _public(frame: pl.DataFrame, indicator: str, window: int, route: str) -> pl.DataFrame:
    if route == "accessor":
        result: object = getattr(getattr(frame, "ti"), indicator)(
            length=window, **({"talib": False} if indicator == "cci" else {})
        )
        if not isinstance(result, pl.DataFrame):
            raise TypeError("the public indicator accessor must return a DataFrame")
        return result
    owner = ti if route == "top_level" else ti.momentum if indicator == "cci" else ti.statistics
    fn = getattr(owner, indicator)
    expr = fn("high", "low", "close", length=window, talib=False) if indicator == "cci" else fn("close", length=window)
    return frame.select(expr)


def _oracle(segment: FloatArray) -> float:
    if not np.isfinite(segment).all():
        return math.nan
    with localcontext() as context:
        context.prec = 800
        values = [Decimal.from_float(float(value)) for value in segment]
        mean = sum(values, Decimal(0)) / len(values)
        return float(sum(abs(value - mean) for value in values) / len(values))


@pytest.mark.parametrize("indicator", ["mad", "md", "cci"])
@pytest.mark.parametrize("route", ["public", "top_level", "accessor"])
def test_reported_public_native_prefix_counterexample(indicator: str, route: str) -> None:
    """The original 768/767 MAD/MD and 768/168 CCI mismatch must disappear."""
    frame = _candles()
    cut = 168 if indicator == "cci" else 767
    full = _public(frame, indicator, 56, route)
    truncated = _public(frame.head(cut), indicator, 56, route)
    assert full.dtypes == [pl.Float64]
    _assert_frame_bits(full.head(cut), truncated)


@pytest.mark.parametrize("kernel", [rolling_mad, nb_mad])
@pytest.mark.parametrize("interpreted", [False, True])
def test_reported_kernel_prefix_counterexample(kernel: Kernel, interpreted: bool) -> None:
    """The shared kernel and its public wrapper both preserve every native bit."""
    function: Kernel = getattr(kernel, "py_func", kernel) if interpreted else kernel
    values = _candles()["close"].to_numpy()
    _assert_bits(function(values, 56)[:767], function(values[:767], 56))


@pytest.mark.parametrize("window", [1, 2, 7, 14, 28, 30, 56])
@pytest.mark.parametrize(
    "family", ["events", "constant", "ties", "signed_zero", "nonfinite", "tiny_spread", "alternating"]
)
def test_current_window_oracle_and_missing_recovery(window: int, family: str) -> None:
    """Accuracy preserves the true unrounded Decimal mean through deviations."""
    values = _candles(128)["close"].to_numpy().copy()
    if family == "constant":
        values[:] = 37.0
    elif family == "ties":
        values = np.resize(np.array([1.0, 1.0, 2.0, 2.0, -2.0]), 128)
    elif family == "signed_zero":
        values = np.resize(np.array([0.0, -0.0]), 128)
    elif family == "nonfinite":
        values[[0, 1, 32, 63, 64]] = [np.nan, np.nan, np.inf, -np.inf, np.nan]
    elif family == "tiny_spread":
        values = 1e9 + (values - 100.0) * 1e-5
    elif family == "alternating":
        values[::2] *= -1.0
    result = rolling_mad(values, window)
    expected = np.full(len(values), np.nan)
    for index in range(window - 1, len(values)):
        expected[index] = _oracle(values[index - window + 1 : index + 1])
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    np.testing.assert_allclose(result, expected, rtol=2e-12, atol=1e-18, equal_nan=True)
    if family == "signed_zero":
        assert np.all(result[window - 1 :].view(np.uint64) == 0)


@pytest.mark.parametrize(
    "values",
    [
        [1e308, 1e308, 1e308, 1e308],
        [1e308, -1e308, 1e308, -1e308],
        [1e308, 1e308, -1e308, -1e308],
        [1e308, 1.0, -1e308, 1.0],
        [1e300, np.nextafter(1e300, np.inf), 1e300, np.nextafter(1e300, -np.inf)],
        [1e-300, -1e-300, 2e-300, -2e-300],
    ],
)
def test_representable_finite_extremes_use_window_local_arithmetic(values: list[float]) -> None:
    """Overflow in a finite intermediate cannot erase a representable deviation."""
    array = np.asarray(values, dtype=np.float64)
    actual = rolling_mad(array, len(array))[-1]
    expected = _oracle(array)
    assert math.isfinite(actual)
    assert actual == pytest.approx(expected, rel=2e-12, abs=0.0)


@pytest.mark.parametrize("window", [1, 2, 7, 14, 28, 56])
def test_kernel_every_cut_and_poisoned_future(window: int) -> None:
    """Current trailing windows cannot depend on future ranks/extrema/nonfinites."""
    values = _candles(768)["close"].to_numpy().copy()
    full = rolling_mad(values, window)
    for cut in range(1, len(values) + 1):
        _assert_bits(full[:cut], rolling_mad(values[:cut], window))
    for cut in (window - 1, window, window + 1, 127, 167, 767):
        if cut < 1:
            continue
        poisoned = values.copy()
        poisoned[cut:] = np.resize(np.array([1e308, -1e308, np.nan, np.inf, -np.inf, 0.0, -0.0]), len(values) - cut)
        _assert_bits(full[:cut], rolling_mad(poisoned, window)[:cut])
    large = _candles(4096)["close"].to_numpy()
    for cut in (window, window + 1, 2047, 4095):
        _assert_bits(rolling_mad(large, window)[:cut], rolling_mad(large[:cut], window))


@pytest.mark.parametrize("window", [7, 14, 28, 56])
def test_public_every_cut_and_independent_cci_composition(window: int) -> None:
    """Native CCI shares the corrected MAD but retains its independent SMA policy."""
    frame = _candles(128)
    full = {name: _public(frame, name, window, "public") for name in ("mad", "md", "cci")}
    _assert_bits(full["mad"].to_series().to_numpy(), full["md"].to_series().to_numpy())
    for cut in range(1, frame.height + 1):
        for name, values in full.items():
            _assert_frame_bits(values.head(cut), _public(frame.head(cut), name, window, "public"))
    typical = frame.select(((pl.col("high") + pl.col("low") + pl.col("close")) / 3).alias("tp")).to_series().to_numpy()
    for index in range(window - 1, frame.height):
        segment = typical[index - window + 1 : index + 1]
        mean = math.fsum(segment) / window
        deviation = _oracle(segment)
        expected = 0.0 if deviation < 1e-8 else (typical[index] - mean) / (0.015 * deviation)
        assert full["cci"].item(index, 0) == pytest.approx(expected, rel=2e-12, abs=1e-10)


def test_boundaries_empty_oversized_and_invalid_windows() -> None:
    """Full windows, including one-element windows, remain the public contract."""
    for values in (np.array([], dtype=np.float64), np.array([1.0, 2.0])):
        for window in (3, 10**9):
            result = rolling_mad(values, window)
            assert result.dtype == np.float64 and len(result) == len(values)
            assert np.isnan(result).all()
    for window in (0, -1):
        with pytest.raises(ValueError, match="positive"):
            rolling_mad(np.ones(4), window)
    frame = _candles(64).with_columns(
        pl.when(pl.int_range(pl.len()) == 31).then(None).otherwise(pl.col("close")).alias("close")
    )
    full = _public(frame, "mad", 7, "public")
    for cut in (30, 31, 32, 38, 39, 63):
        _assert_frame_bits(full.head(cut), _public(frame.head(cut), "mad", 7, "public"))


def test_causal_mean_control_and_future_reduction_canary() -> None:
    """The exact-bit assertion rejects a deliberately global reduction."""
    values = _candles()["close"].to_numpy()
    _assert_bits(rolling_sum(values, 56)[:767], rolling_sum(values[:767], 56))
    with pytest.raises(AssertionError):
        _assert_bits(np.full(767, np.mean(values)), np.full(767, np.mean(values[:767])))


def test_shared_variable_mean_and_mavp_remain_unchanged() -> None:
    """The unrelated tree-backed variable mean retains its ring compensation."""
    values = np.array([0.0, 0.0, 1e16, -1e16, 1.0])
    result = variable_mean(values, np.full(5, 3.0), 1, 3)
    assert result[-1] == math.fsum(values[-3:]) / 3
    frame = pl.DataFrame({"close": np.arange(1.0, 65.0), "periods": np.full(64, 3.0)})
    actual = frame.select(mavp("close", "periods", min_period=2, max_period=7, talib=False)).to_series()
    assert actual[-1] == math.fsum([62.0, 63.0, 64.0]) / 3


@pytest.mark.parametrize("window", [1, 2, 7, 14, 28, 56])
def test_compiled_and_interpreted_mode_parity(window: int) -> None:
    """Both execution paths retain the existing rolling mode-parity tolerance."""
    function = getattr(rolling_mad, "py_func", rolling_mad)
    for values in (_candles(128)["close"].to_numpy(), np.array([1e308, -1e308, 1e308, -1e308])):
        np.testing.assert_allclose(
            function(values, window), rolling_mad(values, window), rtol=3e-13, atol=1e-12, equal_nan=True
        )


def test_benchmark_envelope_and_exclusive_output(tmp_path: Path) -> None:
    """The benchmark refuses oversized work and output clobbering before launch."""
    from scripts.rolling_kernel_audit.causal_mad import reserve_output, validate_workload

    assert validate_workload(4096, 56, 3) < 2 * 1024**3
    for configuration in ((16385, 56, 3), (4096, 2049, 3), (4096, 56, 100)):
        with pytest.raises(ValueError):
            validate_workload(*configuration)
    destination = tmp_path / "measurement.json"
    destination.write_text("preserved")
    with pytest.raises(FileExistsError):
        reserve_output(destination, {"overwritten": True})
    assert destination.read_text() == "preserved"
    fresh = tmp_path / "new.json"
    reserve_output(fresh, {"created": True})
    assert fresh.read_text().strip() == '{"created":true}'


@pytest.mark.parametrize("window", [7, 14, 28, 56])
@pytest.mark.parametrize("constant", [1e300, -1e300, 1e-300, -1e-300, 1e-320, -1e-320])
def test_constant_finite_windows_have_exact_zero_deviation(window: int, constant: float) -> None:
    """Rounding the finite rolling sum cannot create dispersion in a constant window."""
    values = np.full(2 * window + 1, constant, dtype=np.float64)
    result = rolling_mad(values, window)
    assert np.isnan(result[: window - 1]).all()
    assert np.all(result[window - 1 :].view(np.uint64) == 0)


@pytest.mark.parametrize("window", [7, 14, 28, 30, 56])
@pytest.mark.parametrize("level", [-1e9, 1e9])
def test_true_tiny_spread_mean_is_not_rounded_before_deviations(window: int, level: float) -> None:
    """A large anchor must not erase a fractional mean offset within the spread."""
    values = level + (_candles(128)["close"].to_numpy() - 100) * 1e-5
    actual = rolling_mad(values, window)
    expected = [_oracle(values[index - window + 1 : index + 1]) for index in range(window - 1, len(values))]
    np.testing.assert_allclose(actual[window - 1 :], expected, rtol=2e-12, atol=1e-18)


@pytest.mark.parametrize(
    "values",
    [
        [
            float.fromhex(value)
            for value in (
                "0x1.dcd6500000000p+29",
                "0x1.dcd6500000090p+29",
                "0x1.dcd650000011ap+29",
                "0x1.dcd6500000197p+29",
                "0x1.dcd6500000201p+29",
                "0x1.dcd6500000256p+29",
                "0x1.dcd6500000292p+29",
            )
        ],
        [np.nextafter(0.0, 1.0), np.nextafter(0.0, 1.0) * 2, np.nextafter(0.0, 1.0) * 3, np.nextafter(0.0, 1.0) * 4],
        [np.nextafter(0.0, 1.0), -np.nextafter(0.0, 1.0), np.nextafter(0.0, 1.0) * 2, -np.nextafter(0.0, 1.0) * 2],
        [np.nextafter(0.0, 1.0), np.nextafter(0.0, 1.0), np.nextafter(0.0, 1.0) * 2],
        [np.finfo(np.float64).max, -np.finfo(np.float64).max] * 2,
        [1e300, np.nextafter(1e300, np.inf), 1e300, np.nextafter(1e300, -np.inf)],
        [-1e300, np.nextafter(-1e300, np.inf), -1e300, np.nextafter(-1e300, -np.inf)],
    ],
)
def test_true_decimal_final_rounding_has_independent_fraction_proof(values: list[float]) -> None:
    """Exact rational arithmetic verifies final expected rounding, including subnormals."""
    fractions = [Fraction.from_float(float(value)) for value in values]
    mean = sum(fractions, Fraction(0)) / len(fractions)
    expected = float(sum((abs(value - mean) for value in fractions), Fraction(0)) / len(fractions))
    array = np.asarray(values, dtype=np.float64)
    assert _oracle(array) == expected
    actual = rolling_mad(array, len(array))[-1]
    assert actual == pytest.approx(expected, rel=2e-12, abs=0.0)


def test_actual_caller_cache_policy_survives_a_stale_transitive_dependency(tmp_path: Path) -> None:
    """Exercise the real wrapper in fresh default-cache processes with a sentinel callee."""
    caller = inspect.getsource(getattr(nb_mad, "py_func", nb_mad))
    imports = "import numpy as np\nfrom numba import njit\nfrom helper import rolling_mad\n"
    wrapper = tmp_path / "wrapper.py"
    helper = tmp_path / "helper.py"
    wrapper.write_text(imports + caller.replace("cache=False", "cache=True"))
    helper.write_text(
        "from numba import njit\n@njit(cache=True)\ndef rolling_mad(close,length):\n    return close[0]+11.0\n"
    )
    program = (
        "import json,numpy as np;from wrapper import nb_mad;from helper import rolling_mad;"
        "a=np.array([1.]);print(json.dumps([float(rolling_mad(a,1)),float(nb_mad(a,1)),type(getattr(nb_mad, '_cache')).__name__]))"
    )
    environment = dict(os.environ, PYTHONPATH=str(tmp_path))
    environment.pop("NUMBA_CACHE_DIR", None)
    environment.pop("NUMBA_DISABLE_JIT", None)

    def probe() -> tuple[float, float, str]:
        decoded: object = json.loads(
            subprocess.check_output([sys.executable, "-c", program], cwd=tmp_path, env=environment, text=True)
        )
        assert isinstance(decoded, list) and len(decoded) == 3
        kernel_result: object = decoded[0]
        caller_result: object = decoded[1]
        cache_name: object = decoded[2]
        assert isinstance(kernel_result, float) and isinstance(caller_result, float)
        assert isinstance(cache_name, str)
        return kernel_result, caller_result, cache_name

    assert probe() == (12.0, 12.0, "FunctionCache")
    cached = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in tmp_path.rglob("wrapper.nb_mad*.nb*")}
    assert cached
    helper.write_text(
        "from numba import njit\n@njit(cache=True)\ndef rolling_mad(close,length):\n    return close[0]+29.0000000\n"
    )
    assert probe() == (30.0, 12.0, "FunctionCache")
    wrapper.write_text(imports + caller)
    assert probe() == (30.0, 30.0, "NullCache")
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in cached.items())
