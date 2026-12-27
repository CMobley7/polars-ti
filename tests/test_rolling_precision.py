"""Independent numerical oracles, including cancellation and changing baselines."""

import math

import numpy as np
import pytest

from polars_ti.utils._rolling import rolling_linear, rolling_moments, rolling_sum


@pytest.mark.parametrize("window", [2, 5, 40, 97])
@pytest.mark.parametrize("kind", ["prices", "tiny_spread", "outlier", "alternating"])
def test_compensated_primitives(window, kind):
    values = 60648 + np.random.default_rng(144).normal(size=300)
    if kind == "tiny_spread":
        values = 1e9 + np.random.default_rng(144).normal(scale=1e-4, size=300)
    elif kind == "outlier":
        values[:120] = 1e12
    elif kind == "alternating":
        values[::2] *= -1
    total = rolling_sum(values, window)
    linear_total, weighted, covariance = rolling_linear(values, window)
    means, second, third, fourth = rolling_moments(values, window, 4)
    for i in range(window - 1, len(values)):
        segment = values[i - window + 1 : i + 1]
        expected_sum = math.fsum(segment)
        expected_mean = expected_sum / window
        expected_second = math.fsum((value - expected_mean) ** 2 for value in segment) / window
        expected_third = math.fsum((value - expected_mean) ** 3 for value in segment) / window
        expected_fourth = math.fsum((value - expected_mean) ** 4 for value in segment) / window
        np.testing.assert_allclose(total[i], expected_sum, rtol=2e-15, atol=1e-10)
        np.testing.assert_allclose(linear_total[i], expected_sum, rtol=2e-15, atol=1e-10)
        np.testing.assert_allclose(
            weighted[i], math.fsum((j + 1) * value for j, value in enumerate(segment)), rtol=2e-14, atol=1e-8
        )
        np.testing.assert_allclose(second[i], expected_second, rtol=2e-12, atol=1e-18)
        np.testing.assert_allclose(third[i], expected_third, rtol=2e-10, atol=max(1e-22, expected_second**1.5 * 2e-12))
        np.testing.assert_allclose(fourth[i], expected_fourth, rtol=2e-11, atol=1e-24)


@pytest.mark.parametrize("window", [2, 3])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_sma_extreme_means_and_recovery(window, sign):
    from polars_ti.overlap.sma import nb_sma

    values = np.array([sign * 1e308, sign * 1e308, 1.0, -1.0, 1.0, 1.0])
    result = nb_sma(values, window)
    for i in range(window - 1, len(values)):
        segment = values[i - window + 1 : i + 1]
        scale = max(abs(segment))
        expected = math.fsum(segment / scale) / window * scale
        np.testing.assert_allclose(result[i], expected, rtol=2e-15, atol=0)


@pytest.mark.parametrize("infinity", [np.inf, -np.inf])
@pytest.mark.parametrize("ascending", [True, False])
def test_wma_preserves_signed_infinity_and_recovery(infinity, ascending):
    from polars_ti.overlap.wma import nb_wma

    result = nb_wma(np.array([1.0, infinity, 3.0, 4.0, 5.0]), 2, ascending, True)
    assert np.isnan(result[0])
    np.testing.assert_array_equal(result[1:3], [infinity, infinity])
    np.testing.assert_allclose(result[3:], [11 / 3, 14 / 3] if ascending else [10 / 3, 13 / 3])


def test_descending_wma_preserves_cancellation_residual():
    from polars_ti.overlap.wma import nb_wma

    values = np.array([2.0**53, -(2.0**54) + 2])
    expected = math.fsum([2 * values[0], values[1]]) / 3
    assert nb_wma(values, 2, False, True)[-1] == expected


@pytest.mark.parametrize("base", [64.0, 100.0])
@pytest.mark.parametrize("module,function", [("trend.trendflex", "nb_trendflex"), ("cycles.reflex", "np_reflex")])
def test_nearly_flat_normalized_filters(module, function, base):
    from importlib import import_module

    from _upstream_oracles import flex_reference

    values = base + np.random.default_rng(71).normal(scale=1e-12, size=3000)
    args = (values, 40, 20, 0.04, np.pi, np.sqrt(2))
    expected = flex_reference(*args, reflex=module == "cycles.reflex")
    actual = getattr(import_module("polars_ti." + module), function)(*args)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_sample_variance_adjusts_before_subnormal_rounding():
    import polars as pl

    from polars_ti.statistics.variance import variance

    values = [0.0, 3e-162]
    expected = float((np.longdouble(values[1]) ** 2) / 2)
    actual = pl.DataFrame({"x": values}).select(variance("x", 2, ddof=1, talib=False)).item(-1, 0)
    assert expected > 0
    assert actual == expected


def test_exact_quantile_does_not_evaluate_unused_infinite_neighbor():
    from polars_ti.utils._rolling import rolling_quantile

    assert rolling_quantile(np.array([1.0, np.inf]), 2, 0.0)[1] == 1.0
    assert rolling_quantile(np.array([1.0, 2.0, np.inf]), 3, 0.5)[2] == 2.0


@pytest.mark.parametrize("outlier", [3, 4, 6, 8])
def test_linear_weights_recover_after_finite_outlier(outlier):
    from polars_ti.momentum.cg import nb_cg
    from polars_ti.overlap.wma import nb_wma

    values = np.arange(1.0, 21.0)
    values[outlier] = 1e100
    for ascending in [True, False]:
        weights = np.arange(1.0, 6.0) if ascending else np.arange(5.0, 0.0, -1.0)
        actual = nb_wma(values, 5, ascending, True)
        for i in range(4, len(values)):
            if i - 4 <= outlier <= i:
                continue
            expected = math.fsum(values[i - 4 : i + 1] * weights) / 15
            np.testing.assert_allclose(actual[i], expected, rtol=2e-15)
    actual = nb_cg(values, 5)
    for i in range(outlier + 5, len(values)):
        segment = values[i - 4 : i + 1]
        expected = -math.fsum(segment * np.arange(5.0, 0.0, -1.0)) / math.fsum(segment)
        np.testing.assert_allclose(actual[i], expected, rtol=2e-15)


def test_msw_rebuilds_state_after_finite_outlier():
    from polars_ti.cycles.msw import nb_msw
    from scripts.rolling_kernel_audit.reference import original

    values = np.arange(1.0, 31.0)
    values[6] = 1e100
    expected = original("cycles.msw").nb_msw(values, 5)
    actual = nb_msw(values, 5)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_variable_mean_preserves_compensation_across_ring_boundary():
    from polars_ti.utils._order_stats import variable_mean

    values = np.array([0.0, 0.0, 1e16, -1e16, 1.0])
    actual = variable_mean(values, np.full(5, 3.0), 1, 3)
    assert actual[-1] == math.fsum(values[-3:]) / 3


@pytest.mark.parametrize("base", [1.0, 100.0, 1e6])
@pytest.mark.parametrize("ratio", [1e3, 1e5, 999999.0, 1e6, 1e6 + 1])
def test_msw_flat_windows_after_moderate_outlier(base, ratio):
    from polars_ti.cycles.msw import nb_msw
    from scripts.rolling_kernel_audit.reference import original

    values = np.full(30, base)
    values[6] = base * ratio
    actual = nb_msw(values, 5)
    expected = original("cycles.msw").nb_msw(values, 5)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_public_sma_preserves_extreme_mean_and_recovers():
    import polars as pl

    from polars_ti.overlap.sma import sma

    values = [1e308, 1e308, 1.0, 1.0, 1.0]
    result = pl.DataFrame({"x": values}).select(sma("x", 2, talib=False)).to_series()
    assert result.is_null().to_list() == [True, False, False, False, False]
    np.testing.assert_allclose(result.to_numpy(), [np.nan, 1e308, 5e307, 1.0, 1.0], rtol=2e-15)


def test_linear_weights_rebuild_when_outlier_error_dominates_cancellation():
    from polars_ti.momentum.cg import nb_cg
    from polars_ti.overlap.wma import nb_wma

    values = np.array([1.0, 2.0, 3.0, 100000.1, 1.0, -2.0, 1.0, 0.0, 1e-8])
    assert nb_cg(values, 5)[-1] == -1.0
    expected = math.fsum(values[-5:] * np.arange(1.0, 6.0)) / 15
    np.testing.assert_allclose(nb_wma(values, 5, True, True)[-1], expected, rtol=2e-15, atol=0)


def test_variable_mean_recovers_from_tree_intermediate_overflow():
    from polars_ti.utils._order_stats import variable_mean

    values = np.array([0.0, 1e308, -1e308, -1e308, 1e308])
    assert variable_mean(values, np.full(5, 4.0), 1, 4)[-1] == 0.0


def test_msw_preserves_small_trend_after_moderate_outlier():
    from _upstream_oracles import msw_reference

    from polars_ti.cycles.msw import nb_msw

    values = 1.0 + np.arange(30) * 1e-12
    values[6] = 1e5
    np.testing.assert_allclose(nb_msw(values, 5), msw_reference(values, 5), rtol=1e-12, atol=1e-12)


def test_overflow_fallback_scaling_preserves_exact_cancellation():
    from polars_ti.overlap.sma import nb_sma
    from polars_ti.utils._order_stats import variable_mean

    values = np.array([1.5e308, 5e307, -1e308, -1e308])
    assert nb_sma(values, 4)[-1] == 0.0
    wrapped = np.array([0.0, 1.5e308, -1e308, -1e308, 5e307])
    assert variable_mean(wrapped, np.full(5, 4.0), 1, 4)[-1] == 0.0


def test_weighted_indicators_avoid_unrepresentable_intermediates():
    import polars as pl

    from polars_ti.momentum.cg import nb_cg
    from polars_ti.overlap.wma import wma

    frame = pl.DataFrame({"x": [1e308, -1e308, 1e308]})
    for ascending, expected in [(True, 1e308 / 3), (False, -1e308 / 3)]:
        actual = frame.select(wma("x", 2, asc=ascending, talib=False)).item(-1, 0)
        np.testing.assert_allclose(actual, expected, rtol=2e-15)
    assert nb_cg(frame["x"].to_numpy(), 3)[-1] == -2.0


def test_msw_rebuilds_at_expiry_when_outlier_dwarfs_surviving_spread():
    from polars_ti.cycles.msw import nb_msw

    values = 1 + 1e-4 * np.random.default_rng(42).normal(size=120)
    values[51] = 1e5
    period = 19
    samples = np.arange(period)
    basis = np.exp(2j * np.pi * samples / period)
    expected = []
    for index in range(70, len(values)):
        phase = np.angle((values[index - samples] - values[index]) @ basis) + np.pi / 2
        expected.append((np.sin(phase), np.sin(phase + np.pi / 4)))
    actual = np.column_stack(nb_msw(values, period))[70:]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("window", [2, 8, 20])
@pytest.mark.parametrize("phase", [0, 1, 5, 7])
def test_rolling_sum_forgets_expired_extreme_spikes_across_ring_phases(window: int, phase: int) -> None:
    """An expired extreme magnitude must leave zero residue in subsequent windows."""
    values = np.array([100.0] * phase + [2.0**127, 2.0**57] + [100.0] * (window + 10), dtype=np.float64)
    actual = rolling_sum(values, window)
    start_after_expiry = phase + 2 + window - 1
    np.testing.assert_array_equal(
        actual[start_after_expiry:], np.full(len(values) - start_after_expiry, 100.0 * window)
    )


@pytest.mark.parametrize("phase", range(8))
def test_rolling_sum_cancellation_within_tolerance(phase: int) -> None:
    """Shared rolling_sum cancels large opposing magnitudes linearly within tolerance."""
    terms = [float(2**127), float(2**57 - 96), 5.0, 5.0, 5.0, 5.0, -float(2**127), 5.0]
    values = np.array([1.0] * phase + terms, dtype=np.float64)
    np.testing.assert_allclose(rolling_sum(values, len(terms))[-1], math.fsum(terms), rtol=2e-15, atol=0.0)


@pytest.mark.parametrize("phase", range(8))
def test_rolling_window_sum_exact_cancellation_and_overflow_bounds(phase: int) -> None:
    """Scoped rolling_window_sum preserves exact cancellation, subnormal recovery, and overflow ties."""
    import sys

    import polars as pl

    from polars_ti.utils._rolling import rolling_window_sum

    terms = [float(2**127), float(2**57 - 96), 5.0, 5.0, 5.0, 5.0, -float(2**127), 5.0]
    frame = pl.DataFrame({"x": [1.0] * phase + terms})
    assert frame.select(rolling_window_sum(pl.col("x"), len(terms))).item(-1, 0) == 144115188075855808.0

    maximum = sys.float_info.max
    tiny = float.fromhex("0x0.0000000000001p-1022")
    overflow_cancel = [maximum / 2] * 4 + [-maximum / 2] * 4 + [16 * tiny]
    assert (
        pl.DataFrame({"x": overflow_cancel}).select(rolling_window_sum(pl.col("x"), len(overflow_cancel))).item(-1, 0)
        == 16 * tiny
    )

    mid_gap = float.fromhex("0x1p970")
    below = math.nextafter(mid_gap, 0.0)
    for sign in (1.0, -1.0):
        assert (
            pl.DataFrame({"x": [sign * maximum, sign * below]}).select(rolling_window_sum(pl.col("x"), 2)).item(-1, 0)
            == sign * maximum
        )
        assert (
            pl.DataFrame({"x": [sign * maximum, sign * mid_gap]}).select(rolling_window_sum(pl.col("x"), 2)).item(-1, 0)
            == sign * math.inf
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("mean", [False, True])
def test_rolling_window_sum_preserves_null_vs_nan_and_rounding(dtype: str, mean: bool) -> None:
    """Exercise null/NaN/infinity isolation, exact Float32 rounding, and true mean division."""
    from fractions import Fraction

    import polars as pl

    from polars_ti.utils._rolling import rolling_window_sum

    def round_f32(exact: Fraction) -> float:
        limit = Fraction(float(np.finfo(np.float32).max))
        if abs(exact) >= limit + 2**103:
            return math.copysign(math.inf, exact)
        if abs(exact) > limit:
            return math.copysign(float(limit), exact)
        est = np.float32(float(exact))
        with np.errstate(over="ignore"):
            cands = (est, np.nextafter(est, np.float32(-math.inf)), np.nextafter(est, np.float32(math.inf)))
        finite = [v for v in cands if np.isfinite(v)]
        return float(min(finite, key=lambda v: (abs(exact - Fraction(float(v))), int(v.view(np.uint32)) & 1)))

    def round_f64(exact: Fraction) -> float:
        try:
            return float(exact)
        except OverflowError:
            return math.inf if exact > 0 else -math.inf

    pl_dtype = pl.Float32 if dtype == "float32" else pl.Float64
    q = float.fromhex("0x1p-149" if dtype == "float32" else "0x1p-1074")
    largest = float.fromhex("0x1.fffffep127" if dtype == "float32" else "0x1.fffffffffffffp1023")
    round_fn = round_f32 if dtype == "float32" else round_f64
    mid_gap = float.fromhex("0x1p103" if dtype == "float32" else "0x1p970")
    below_gap = (
        float(np.nextafter(np.float32(mid_gap), np.float32(0))) if dtype == "float32" else math.nextafter(mid_gap, 0.0)
    )
    raw_terms: list[float | None] = [
        None,
        math.nan,
        math.inf,
        -math.inf,
        1.0,
        2.0,
        largest,
        largest,
        -largest,
        -largest,
        16 * q,
        q,
        -q,
        q,
        1.0,
        2.0**-24 if dtype == "float32" else 2.0**-53,
        q,
        largest,
        below_gap,
        largest,
        mid_gap,
    ]
    frame = pl.DataFrame({"x": pl.Series(raw_terms, dtype=pl_dtype)})
    for width in (1, 2, 3, 10**9):
        actual = frame.select(rolling_window_sum(pl.col("x"), width, mean=mean)).to_series()
        assert actual.dtype == pl_dtype
        terms = frame["x"].to_list()
        for row in range(len(terms)):
            win = terms[max(0, row - width + 1) : row + 1]
            got = actual[row]
            if len(win) < width or None in win:
                assert got is None
            elif any(math.isnan(v) for v in win) or (math.inf in win and -math.inf in win):
                assert got is not None and math.isnan(got)
            elif math.inf in win:
                assert got == math.inf
            elif -math.inf in win:
                assert got == -math.inf
            else:
                rounded_sum = round_fn(sum(map(Fraction, win)))
                if mean and math.isfinite(rounded_sum):
                    expected = round_fn(Fraction(rounded_sum) / width)
                else:
                    expected = rounded_sum
                assert got is not None and got.hex() == expected.hex()


@pytest.mark.parametrize(("window", "max_rate"), [(14, 0.10), (56, 0.03), (512, 0.01)])
@pytest.mark.parametrize("single", [False, True])
def test_rolling_window_sum_fast_path_is_amortized_linear_and_sound(window: int, max_rate: float, single: bool) -> None:
    """Ordinary windows must resolve on the O(n) fast path with O(1/w) tie fallbacks."""
    from fractions import Fraction

    from polars_ti.utils._rolling import _rolling_window_sum_fast, _round_binary32_fraction

    raw = 100.0 + np.random.default_rng(9).random(4096) * 5.0
    values = raw.astype(np.float32).astype(np.float64) if single else raw
    present = np.ones(len(values), dtype=np.bool_)
    output, valid, unresolved = _rolling_window_sum_fast(values, present, window, single)
    total_windows = len(values) - window + 1
    assert valid[window - 1 :].all()
    assert int(unresolved.sum()) / total_windows < max_rate
    for pos in range(window - 1, len(values)):
        if unresolved[pos]:
            continue
        segment = values[pos - window + 1 : pos + 1]
        expected = _round_binary32_fraction(sum(map(Fraction, segment), Fraction(0))) if single else math.fsum(segment)
        assert output[pos] == expected
