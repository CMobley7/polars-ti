"""Independent tests for the keyword-only Z-score degrees of freedom."""

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from random import Random
from sys import float_info

import numpy as np
import polars as pl
import pytest

import polars_ti as ti

_TINY = math.ulp(0.0)
_MAX = float_info.max


def _oracle(prices: list[float], ddof: int, std: float) -> float:
    """Calculate a centered reference without subtracting large raw moments."""
    window = [Fraction.from_float(price) for price in prices]
    center = sum(window, Fraction(0)) / len(window)
    variance = sum((price - center) ** 2 for price in window) / (len(window) - ddof)
    if variance == 0:
        return math.nan
    squared = (window[-1] - center) ** 2 / (variance * Fraction.from_float(std) ** 2)
    with localcontext() as context:
        context.prec = 160
        magnitude = float((Decimal(squared.numerator) / Decimal(squared.denominator)).sqrt())
    negative = (window[-1] < center) != (std < 0)
    return math.copysign(magnitude, -1.0 if negative else 1.0)


def _score(prices: list[float | None], length: int, std: float, ddof: int) -> pl.Series:
    source = pl.Series("close", prices, dtype=pl.Float64)
    return source.to_frame().select(ti.zscore("close", length, std, ddof=ddof)).to_series()


def _assert_score(actual: float, expected: float) -> None:
    if math.isfinite(expected) and 0 < abs(expected) < float_info.min:
        assert abs(actual - expected) <= math.ulp(expected)
        assert math.copysign(1.0, actual) == math.copysign(1.0, expected)
    elif expected == 0.0:
        assert actual == expected
        assert math.copysign(1.0, actual) == math.copysign(1.0, expected)
    else:
        assert math.isclose(actual, expected, rel_tol=1e-14, abs_tol=0.0)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("ddof", [0, 1, 2, np.uint8(1), np.int64(2)])
def test_degrees_of_freedom_values_and_canonical_names(ddof: int, descending: bool) -> None:
    prices = [3.0, 2.0, 1.0] if descending else [1.0, 2.0, 3.0]
    result = _score(prices, 3, 1.0, ddof)
    expected = math.sqrt((3 - int(ddof)) / 2)
    assert result.name == ("ZS_3" if ddof == 0 else f"ZS_3_ddof{int(ddof)}")
    assert result.dtype == pl.Float64 and result.null_count() == 0
    assert result.is_nan().to_list() == [True, True, False]
    assert result[-1] == pytest.approx(-expected if descending else expected, rel=1e-14, abs=0.0)


def test_zero_degrees_keep_literal_positional_offset_and_population_masks() -> None:
    prices = [1.0, 2.0, 3.0, None, 4.0, 5.0, 6.0, math.inf, 7.0, 8.0, 9.0]
    frame = pl.DataFrame({"close": prices})
    old = frame.select(ti.zscore("close", 3, 2.0, -1)).to_series()
    zero = frame.lazy().select(ti.zscore("close", 3, 2.0, -1, ddof=np.int64(0)))
    assert zero.collect_schema() == pl.Schema({"ZS_3_std2": pl.Float64})
    assert zero.collect().to_series().equals(old)
    unshifted = frame.select(ti.zscore("close", 3, 2.0)).to_series()
    assert old.equals(unshifted.shift(-1))
    assert old.null_count() == 1 and old[-1] is None
    assert old[1] == pytest.approx(math.sqrt(3 / 2) / 2, rel=1e-14)
    selected = frame.select(ti.zscore("close", 3, 2.0, -1, ddof=1)).to_series()
    assert selected.name == "ZS_3_std2_ddof1"
    assert selected[1] == 0.5 and selected[-1] is None


def test_ddof_remains_keyword_only() -> None:
    with pytest.raises(TypeError, match="positional"):
        ti.zscore("close", 3, 2.0, 1, 1)


@pytest.mark.parametrize("bad", [-1, 256, True, np.bool_(False), 1.0, "1", None])
def test_ddof_rejects_out_of_range_and_noninteger_values(bad: int | float | str | np.bool_ | None) -> None:
    with pytest.raises(ValueError, match="ddof"):
        ti.zscore("close", ddof=bad)


@pytest.mark.parametrize(
    "duration",
    [np.timedelta64(0, "ns"), np.timedelta64(1, "ns"), np.timedelta64(1, "D"), np.timedelta64("NaT", "ns")],
)
def test_ddof_rejects_numpy_durations_before_window_validation(duration: np.timedelta64) -> None:
    with pytest.raises(ValueError, match="ddof"):
        ti.zscore("close", length=0, ddof=duration)


@pytest.mark.parametrize("length", [-1, 0])
@pytest.mark.parametrize("ddof", [0, 1])
def test_invalid_length_retains_positive_window_error(length: int, ddof: int) -> None:
    frame = pl.DataFrame({"close": [1.0, 2.0, 3.0]})
    expr = ti.zscore("close", length=length, ddof=ddof)
    with pytest.raises(ValueError, match="window must be positive"):
        frame.select(expr)


@pytest.mark.parametrize(
    "prices,length,ddof",
    [
        ([], 3, 1),
        ([1.0, 2.0], 3, 1),
        ([None, math.nan, math.inf, -math.inf], 3, 1),
        ([4.0] * 5, 3, 1),
        ([1.0, 2.0, 3.0], 1, 0),
        ([1.0, 2.0, 3.0], 1, 1),
        ([1.0, 2.0, 3.0, 4.0], 3, 3),
        ([1.0, 2.0, 3.0, 4.0], 3, 4),
        ([1.0, 2.0, 3.0, 4.0], 3, np.uint8(255)),
    ],
)
def test_undefined_windows_return_typed_numeric_nan(prices: list[float | None], length: int, ddof: int) -> None:
    result = _score(prices, length, 1.0, ddof)
    assert result.dtype == pl.Float64
    assert result.null_count() == 0
    assert result.is_nan().to_list() == [True] * len(prices)


@pytest.mark.parametrize("offset", [-40, -2, 0, 2, 40])
@pytest.mark.parametrize("infinity", [-math.inf, math.inf])
def test_sample_full_window_recovers_after_each_gap_and_offsets_pad_nulls(offset: int, infinity: float) -> None:
    prices = [1.0, 2.0, 3.0, None, 5.0, 7.0, 9.0, math.nan, 4.0, 4.0, 4.0, infinity, 1.0, 2.0, 3.0]
    frame = pl.DataFrame({"close": prices})
    expr = ti.zscore("close", 3, 1.0, offset, ddof=1)
    expected_unshifted = [1.0 if row in {2, 6, 14} else math.nan for row in range(len(prices))]
    expected = [
        expected_unshifted[row - offset] if 0 <= row - offset < len(prices) else None for row in range(len(prices))
    ]
    result = frame.select(expr).to_series()
    assert result.is_null().to_list() == [value is None for value in expected]
    assert result.is_nan().to_list() == [None if value is None else math.isnan(value) for value in expected]
    np.testing.assert_array_equal(result.to_numpy(), [math.nan if value is None else value for value in expected])


@pytest.mark.parametrize("anchor", [1.0, 100.0, 1e15])
@pytest.mark.parametrize("descending", [False, True])
def test_one_ulp_windows_preserve_population_but_compute_true_sample(anchor: float, descending: bool) -> None:
    neighbor = math.nextafter(anchor, math.inf)
    prices = [neighbor, anchor] if descending else [anchor, neighbor]
    baseline = _score(prices, 2, 1.0, 0)
    assert baseline[1] == pytest.approx(0.0 if descending else math.sqrt(2.0), abs=0.0, rel=1e-14)
    sample = _score(prices, 2, 1.0, 1)
    expected = -math.sqrt(0.5) if descending else math.sqrt(0.5)
    _assert_score(sample[1], expected)


@pytest.mark.parametrize("anchor", [1.0, 100.0, 1e15])
def test_exact_residual_and_translation_invariance(anchor: float) -> None:
    gap = math.ulp(anchor)
    centered = [anchor, anchor + 2 * gap, anchor + gap]
    centered_score = _score(centered, 3, 1.0, 1)
    _assert_score(centered_score[-1], _oracle(centered, 1, 1.0))
    assert centered_score[-1] == 0.0
    untranslated = [0.0, gap, 2 * gap]
    translated = [anchor, anchor + gap, anchor + 2 * gap]
    flat_origin = _score(untranslated, 3, 1.0, 1)
    shifted_origin = _score(translated, 3, 1.0, 1)
    assert flat_origin.equals(shifted_origin)
    assert shifted_origin[-1] == _oracle(translated, 1, 1.0) == 1.0


_R3_CANCELLATION = [1.0, 2**-60, 2**-120, -(2**-60), -1.0, 2**-120]


@pytest.mark.parametrize(
    "prices,std",
    [
        ([1.0, 2.0, math.nextafter(1.5, math.inf)], 1e-16),
        ([1e100, -1e100, 1.0], 1e-100),
        (_R3_CANCELLATION, 2**-120),
        (_R3_CANCELLATION, 1.0),
        ([_MAX, -_MAX, _TINY], _TINY),
        ([1e300, 2e300, 3e300], 2.0),
        ([1e-300, 2e-300, 3e-300], 2.0),
        ([0.0, 1.0], 5e-309),
        ([0.0, 1.0], _TINY),
        ([0.0, 1.0], _MAX),
        ([1e100, -1e100, _TINY], 1.0),
    ],
    ids=[
        "near-mean",
        "scale-before-dividing",
        "lost-mean-cancellation",
        "lost-mean-unscaled",
        "max-with-subnormal-std",
        "large-prices",
        "small-prices",
        "near-overflow",
        "overflow",
        "subnormal-result",
        "underflow-to-zero",
    ],
)
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_signed_scaled_ratio_matches_independent_centered_reference(
    prices: list[float], std: float, sign: float
) -> None:
    multiplier = std * sign
    output = _score(prices, len(prices), multiplier, 1)
    expected = _oracle(prices, 1, multiplier)
    assert output.null_count() == 0
    _assert_score(output[-1], expected)


def test_sample_tiny_multiplier_remains_finite_while_population_retains_overflow() -> None:
    prices = [0.0, 1.0]
    std = 5e-309
    assert math.isinf(_score(prices, 2, std, 0)[-1])
    sample = _score(prices, 2, std, 1)[-1]
    assert math.isfinite(sample)
    _assert_score(sample, _oracle(prices, 1, std))


@pytest.mark.parametrize("std", [0.0, -0.0])
def test_zero_multiplier_errors_only_for_defined_nonflat_window(std: float) -> None:
    for prices in ([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]):
        with pytest.raises(ZeroDivisionError):
            _score(prices, 3, std, 1)
    for prices, ddof in [([1.0, 1.0, 1.0], 1), ([1.0, None, 3.0], 1), ([1.0, 2.0, 3.0], 3)]:
        assert _score(prices, 3, std, ddof).is_nan().to_list() == [True] * 3


@pytest.mark.parametrize("std", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize(
    "prices,negative", [([1.0, 2.0, 3.0], False), ([3.0, 2.0, 1.0], True), ([1.0, 3.0, 2.0], False)]
)
def test_nonfinite_multipliers_follow_signed_zero_and_nan_policy(
    std: float, prices: list[float], negative: bool
) -> None:
    scored = _score(prices, 3, std, 1)
    assert scored.name == ("ZS_3_stdnan_ddof1" if math.isnan(std) else f"ZS_3_std{std}_ddof1")
    assert scored.is_nan().to_list() == [True, True, math.isnan(std)]
    assert scored.null_count() == 0
    if not math.isnan(std):
        expected = -0.0 if negative != (std < 0) else 0.0
        _assert_score(scored[-1], expected)
    for undefined in ([1.0, 1.0, 1.0], [1.0, None, 3.0]):
        assert _score(undefined, 3, std, 1).is_nan().to_list() == [True] * 3


def test_sliding_moments_evict_outlier_resume_flat_windows_and_preserve_prefix() -> None:
    prices = [1.0, 2.0, 4.0, _MAX, -_MAX, 1.0, 1.0, 1.0, -_TINY, _TINY, 1.0, math.nan, -2.0, -1.0, -3.0]
    std = -1.0
    actual = _score(prices, 3, std, 1)
    for index, result in enumerate(actual):
        window = prices[max(0, index - 2) : index + 1]
        expected = _oracle(window, 1, std) if len(window) == 3 and all(map(math.isfinite, window)) else math.nan
        if math.isnan(expected):
            assert math.isnan(result)
        else:
            _assert_score(result, expected)
    prefix = _score(prices[:3], 3, std, 1)
    assert prefix.to_numpy().tobytes() == actual[:3].to_numpy().tobytes()


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64, pl.Int8])
def test_sample_multi_chunk_eager_and_lazy_schema_and_values(dtype: pl.DataType) -> None:
    source = pl.Series("close", [1, 3, 2, 9, 5, 7], dtype=dtype)
    frame = pl.concat([source[:2].to_frame(), source[2:4].to_frame(), source[4:].to_frame()], rechunk=False)
    assert frame.n_chunks() == 3
    expr = ti.zscore(pl.col("close") * 1, length=3, ddof=1)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"ZS_3_ddof1": pl.Float64})
    result = query.collect()
    assert result.schema == query.collect_schema()
    assert frame.select(expr).equals(result)
    expected = [math.nan, math.nan] + [
        _oracle(list(map(float, source[index - 2 : index + 1])), 1, 1.0) for index in range(2, len(source))
    ]
    np.testing.assert_allclose(result.to_series().to_numpy(), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("reverse", [False, True])
def test_population_and_sample_variants_compose_through_public_paths(reverse: bool) -> None:
    frame = pl.DataFrame({"close": [1.0, 2.0, 3.0, 4.0, 6.0]})
    variants = [(1.0, 0, "ZS_3"), (2.0, 0, "ZS_3_std2"), (1.0, 1, "ZS_3_ddof1"), (2.0, 1, "ZS_3_std2_ddof1")]
    if reverse:
        variants.reverse()
    names = [name for _, _, name in variants]
    expressions = [ti.zscore("close", length=3, std=std, ddof=ddof) for std, ddof, _ in variants]
    expected = frame.select(*expressions)
    assert expected.columns == names
    assert expected.dtypes == [pl.Float64] * len(names)
    structured = frame.lazy().select(pl.struct(*expressions).alias("scores")).unnest("scores").collect()
    assert structured.equals(expected)
    appended = frame
    for std, ddof, _ in variants:
        appended = appended.ti.zscore(length=3, std=std, ddof=ddof, append=True)
    assert appended.columns == ["close", *names]
    assert appended.select(names).equals(expected)
    study = ti.Study(name="scores", ti=[dict(kind="zscore", length=3, std=std, ddof=ddof) for std, ddof, _ in variants])
    assert frame.ti.study(study, errors="raise").select(names).equals(expected)
    alias = frame.select(ti.zscore("close", length=3, ddof=1).alias("sample"))
    assert alias["sample"].equals(expected["ZS_3_ddof1"], check_names=False)
    assert frame.ti.zscore(length=3, ddof=1, col_names="sample").equals(alias)
    assert expected["ZS_3_std2_ddof1"][2] == 0.5


def test_seeded_mixed_exponent_rolling_windows_match_centered_Fraction_oracle() -> None:
    rng = Random(20261119)
    closes = [math.ldexp(rng.uniform(-1, 1), rng.randint(-1068, 1018)) for _ in range(64)]
    length = 9
    for ddof, multiplier in [(1, 2**-900), (8, -(2**900))]:
        result = _score(closes, length, multiplier, ddof)
        assert result[: length - 1].is_nan().to_list() == [True] * (length - 1)
        for end in range(length, len(closes) + 1):
            _assert_score(result[end - 1], _oracle(closes[end - length : end], ddof, multiplier))
