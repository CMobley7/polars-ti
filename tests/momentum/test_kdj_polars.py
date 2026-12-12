# -*- coding: utf-8 -*-
"""Tests for pl_kdj - Polars implementation."""

from math import fsum, isnan, ulp

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.momentum.kdj import kdj


_PRICES = ("high", "low", "close")
_COORDINATES = ("row_key", "available_at")
_ROUNDING_ABS = 1e-12
_EPSILON = ulp(1.0)


def _kdj_names(length: int, signal: int) -> tuple[str, str, str]:
    return (f"K_{length}_{signal}", f"D_{length}_{signal}", f"J_{length}_{signal}")


def _assert_same_words(actual: pl.DataFrame, expected: pl.DataFrame) -> None:
    assert actual.shape == expected.shape
    assert actual.schema == expected.schema
    for name in actual.columns:
        actual_column, expected_column = actual[name], expected[name]
        assert actual_column.is_null().equals(expected_column.is_null()), name
        assert actual_column.is_nan().equals(expected_column.is_nan()), name
        np.testing.assert_array_equal(
            actual_column.drop_nulls().to_numpy().view(np.uint64),
            expected_column.drop_nulls().to_numpy().view(np.uint64),
            err_msg=name,
        )


def _adjusted_means(values: list[float], signal: int) -> list[float]:
    decay = (signal - 1) / signal
    means: list[float] = []
    for end, current in enumerate(values):
        terms = [(decay ** (end - index), value) for index, value in enumerate(values[: end + 1]) if not isnan(value)]
        if isnan(current) or len(terms) < signal:
            means.append(float("nan"))
        else:
            means.append(fsum(weight * value for weight, value in terms) / fsum(weight for weight, _ in terms))
    return means


def _formula(frame: pl.DataFrame, length: int, signal: int) -> list[tuple[float, float, float]]:
    high, low, close = frame.select(pl.col(*_PRICES).cast(pl.Float64)).to_numpy().T
    fast = [float("nan")] * frame.height
    for end in range(length - 1, frame.height):
        start = end - length + 1
        highs = [float(value) for value in high[start : end + 1]]
        lows = [float(value) for value in low[start : end + 1]]
        closing = float(close[end])
        if any(isnan(value) for value in (*highs, *lows, closing)):
            continue
        lowest = min(lows)
        width = max(highs) - lowest
        fast[end] = 100.0 * (closing - lowest) / (_EPSILON if width == 0.0 else width)
    k_values = _adjusted_means(fast, signal)
    d_values = _adjusted_means(k_values, signal)
    return [
        (k_value, d_value, 3.0 * k_value - 2.0 * d_value) for k_value, d_value in zip(k_values, d_values, strict=True)
    ]


def _assert_formula(frame: pl.DataFrame, result: pl.DataFrame, length: int, signal: int) -> None:
    assert result.schema == dict.fromkeys(_kdj_names(length, signal), pl.Float64)
    assert result.null_count().row(0) == (0, 0, 0)
    np.testing.assert_allclose(result.to_numpy(), _formula(frame, length, signal), rtol=0, atol=_ROUNDING_ABS)


def _mixed_width_tape(widths: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "row_key": range(101, 101 + len(widths)),
            "available_at": range(101 * 60 + 2, (101 + len(widths)) * 60 + 2, 60),
            "high": [1.0 + width * _EPSILON for width in widths],
            "low": [1.0] * len(widths),
            "close": [1.0 + (width - index % 2) * _EPSILON if width else 1.0 for index, width in enumerate(widths)],
        }
    )


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_kdj_six_bar_flat_regression(lazy: bool) -> None:
    """Pin the public warm-ups and independently derived adjusted values."""
    frame = pl.DataFrame(
        {
            "high": [1.0 + _EPSILON] * 5 + [1.0],
            "low": [1.0] * 6,
            "close": [1.0 + _EPSILON] * 5 + [1.0],
        }
    )
    expressions = ti.kdj(*_PRICES, length=1, signal=3)
    prefix = frame.head(5)
    if lazy:
        prefix_result = prefix.lazy().select(expressions).collect()
        full_result = frame.lazy().select(expressions).collect()
    else:
        prefix_result = prefix.select(expressions)
        full_result = frame.select(expressions)

    assert full_result.schema == dict.fromkeys(_kdj_names(1, 3), pl.Float64)
    assert full_result.null_count().row(0) == (0, 0, 0)
    np.testing.assert_array_equal(
        np.isnan(full_result.to_numpy()),
        [[True, True, True], [True, True, True], [False, True, True], [False, True, True], [False] * 3, [False] * 3],
    )
    assert prefix_result.row(4) == pytest.approx((100.0, 100.0, 100.0), rel=0, abs=_ROUNDING_ABS)
    assert full_result.row(4) == pytest.approx((100.0, 100.0, 100.0), rel=0, abs=_ROUNDING_ABS)
    flat_k = 42200 / 665
    flat_d = (3800 + 27 * flat_k) / 65
    assert full_result.row(5) == pytest.approx((flat_k, flat_d, 3 * flat_k - 2 * flat_d), rel=0, abs=_ROUNDING_ABS)
    _assert_same_words(full_result.head(5), prefix_result)


@pytest.mark.parametrize(
    "suffix",
    [[1, 4, 1, 4, 1], [0, 0], [0, 0, 0], [0, 0, 0, 0, 4, 1, 4, 1, 4]],
    ids=["nonflat", "length-minus-one-flats", "length-flats", "interior-flat-then-resumption"],
)
def test_kdj_every_prefix_through_flat_windows(suffix: list[int]) -> None:
    """Require exact keyed prefixes across the first flat window and recovery."""
    length, signal = 3, 3
    widths = [1, 4, 1, 1, 4, 1, 3, 2, 1]
    frame = _mixed_width_tape(widths + suffix)
    names = _kdj_names(length, signal)
    expressions = [*map(pl.col, _COORDINATES), *ti.kdj(*_PRICES, length=length, signal=signal)]
    full_result = frame.select(expressions)
    assert full_result.select(*_COORDINATES).equals(frame.select(*_COORDINATES))
    for cutoff in range(1, frame.height):
        source_prefix = _mixed_width_tape((widths + suffix)[:cutoff])
        assert source_prefix.equals(frame.head(cutoff))
        prefix_result = source_prefix.lazy().select(expressions).collect()
        compared = full_result.head(cutoff)
        assert prefix_result.select(*_COORDINATES).equals(compared.select(*_COORDINATES))
        _assert_same_words(prefix_result.select(*names), compared.select(*names))

    _assert_formula(frame, full_result.select(*names), length, signal)


@pytest.mark.parametrize("offset", [-2, 2], ids=["negative", "positive"])
def test_kdj_signed_offsets(offset: int) -> None:
    """Shifts move completed lines and produce nulls at the boundary."""
    frame = _mixed_width_tape([1, 4, 1, 1, 4, 1, 3, 2, 1, 0, 0, 0, 4, 1, 4, 1, 4])
    unshifted = frame.select(ti.kdj(*_PRICES, length=3, signal=3))
    expressions = ti.kdj(*_PRICES, length=3, signal=3, offset=offset)
    shifted = frame.select(expressions)
    padding = abs(offset)
    overlap = frame.height - padding
    _assert_same_words(shifted.slice(max(offset, 0), overlap), unshifted.slice(max(-offset, 0), overlap))
    boundary = shifted.head(padding) if offset > 0 else shifted.tail(padding)
    assert boundary.null_count().row(0) == (padding, padding, padding)
    for cutoff in (8, 11, 12, 15):
        prefix = frame.head(cutoff).select(expressions)
        shared = cutoff + min(offset, 0)
        _assert_same_words(prefix.head(shared), shifted.head(shared))


@pytest.mark.parametrize("column", _PRICES)
@pytest.mark.parametrize("gap", [None, float("nan")], ids=["null", "nan"])
def test_kdj_gaps_age_weights_and_recover(column: str, gap: float | None) -> None:
    """Isolate each price field's missing-window and smoothing behavior."""
    frame = _mixed_width_tape([1, 4, 1, 4, 2, 4, 4, 1, 4, 1, 2, 4, 1, 4, 1, 2, 4])
    frame = frame.with_columns(
        pl.when(pl.col("row_key").is_in([101, 109])).then(gap).otherwise(pl.col(column)).alias(column)
    )
    result = frame.select(ti.kdj(*_PRICES, length=3, signal=3))
    _assert_formula(frame, result, 3, 3)
    first_k = 4 if column == "close" else 5
    k_name, d_name, j_name = _kdj_names(3, 3)
    assert result[k_name].head(first_k).is_nan().all()
    assert result[d_name].head(first_k + 2).is_nan().all()
    assert result[j_name].head(first_k + 2).is_nan().all()
    affected = 1 if column == "close" else 3
    for name in result.columns:
        assert result[name].slice(8, affected).is_nan().all()
        assert result[name].slice(8 + affected, 1).is_finite().all()


def test_kdj_positive_constant_prices() -> None:
    """A fully flat window at the close yields zero fast K after warm-up."""
    frame = pl.DataFrame(dict.fromkeys(_PRICES, [5.0] * 8))
    result = frame.select(ti.kdj(*_PRICES, length=3, signal=3))
    _assert_formula(frame, result, 3, 3)
    assert result.row(6) == (0.0, 0.0, 0.0)


def test_kdj_only_replaces_exact_zero_ranges() -> None:
    """Pin the denominator on out-of-range closes and sub-epsilon widths."""
    half_ulp = ulp(0.5)
    frame = pl.DataFrame(
        {
            "high": [1.0, -0.0, 0.5 + half_ulp, 1.0 + 4 * _EPSILON, 1.0, float("inf")],
            "low": [1.0, 0.0, 0.5, 1.0, 1.0 + _EPSILON, 1.0],
            "close": [1.0 + _EPSILON, _EPSILON, 0.5 + half_ulp, 1.0 + _EPSILON, 1.0, 2.0],
        }
    )
    result = frame.select(ti.kdj(*_PRICES, length=1, signal=1))
    _assert_formula(frame, result, 1, 1)
    expected = [100.0, 100.0, 100.0, 25.0, 100.0, 0.0]
    assert result.rows() == [(value, value, value) for value in expected]


@pytest.mark.parametrize("rows", [0, 2, 8], ids=["empty", "short", "defined"])
@pytest.mark.parametrize("dtype", [pl.Float64, pl.Int64], ids=["float", "integer"])
def test_kdj_short_empty_and_integer_inputs(rows: int, dtype: type[pl.DataType]) -> None:
    """Keep parent shapes, numerical lanes and warm-ups on small inputs."""
    frame = pl.DataFrame(
        {"high": [4] * rows, "low": [1] * rows, "close": [3] * rows}, schema=dict.fromkeys(_PRICES, dtype)
    )
    expressions = ti.kdj(*_PRICES, length=3, signal=3)
    result = frame.select(expressions)
    assert result.shape == (rows, 3)
    if rows:
        _assert_formula(frame, result, 3, 3)
    else:
        assert result.schema == dict.fromkeys(_kdj_names(3, 3), pl.Float64)
    _assert_same_words(frame.lazy().select(expressions).collect(), result)


def test_kdj_dataframe_accessor() -> None:
    """Expose the same words and aliases through the DataFrame namespace."""
    frame = _mixed_width_tape([1, 4, 1, 1, 4, 1, 3, 2, 1, 0, 0, 0, 0, 4])
    expected = frame.select(ti.kdj(*_PRICES, length=3, signal=3))
    _assert_same_words(frame.ti.kdj(length=3, signal=3), expected)


class TestPlKdj:
    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        n = 200
        high = 100 + np.cumsum(np.random.randn(n) * 0.5) + np.random.rand(n)
        low = 100 + np.cumsum(np.random.randn(n) * 0.5) - np.random.rand(n)
        close = (high + low) / 2
        return pl.DataFrame({"high": high, "low": low, "close": close})

    def test_returns_list(self):
        exprs = kdj("high", "low", "close")
        assert isinstance(exprs, list)
        assert len(exprs) == 3

    def test_has_kdj_columns(self, sample_df):
        result = sample_df.select(kdj("high", "low", "close"))
        assert "K_9_3" in result.columns
        assert "D_9_3" in result.columns
        assert "J_9_3" in result.columns

    def test_has_valid_values(self, sample_df):
        result = sample_df.select(kdj("high", "low", "close"))
        assert result["K_9_3"][20:].null_count() == 0

    def test_offset_parameter(self, sample_df):
        result_no_offset = sample_df.select(kdj("high", "low", "close", offset=0))
        result_with_offset = sample_df.select(kdj("high", "low", "close", offset=5))
        # Offset should add more nulls
        assert result_with_offset["K_9_3"].null_count() > result_no_offset["K_9_3"].null_count()

    def test_lazy_execution(self, sample_df):
        result = sample_df.lazy().select(kdj("high", "low", "close")).collect()
        assert "K_9_3" in result.columns

    def test_custom_lengths(self, sample_df):
        result = sample_df.select(kdj("high", "low", "close", length=14, signal=5))
        assert "K_14_5" in result.columns
        assert "D_14_5" in result.columns
        assert "J_14_5" in result.columns
