# -*- coding: utf-8 -*-
"""Unit tests for polars_ti/overlap/ssf.py Polars implementation."""

import numpy as np
import polars as pl
import pytest
from _upstream_oracles import super_smoother

import polars_ti as ti
from polars_ti.overlap.ssf import ssf


class TestPlSsf:
    """Tests for pl_ssf - Ehler's Super Smoother Filter."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample data for testing."""
        np.random.seed(42)
        close = 100 + np.random.randn(200).cumsum()
        return {
            "pd_series": close,
            "pl_df": pl.DataFrame({"close": close}),
        }

    def test_returns_expression(self):
        """Returns a Polars expression."""
        result = ssf("close", length=20)
        assert isinstance(result, pl.Expr)

    def test_output_has_correct_alias(self, sample_data):
        """Output column has correct alias."""
        result = sample_data["pl_df"].select(ssf("close", length=20))
        assert result.columns[0] == "SSF_20"

    def test_with_null_values(self):
        """Handles null values gracefully."""
        df = pl.DataFrame({"close": [None] + [100.0] * 49})
        result = df.select(ssf("close", length=20))
        assert result.height == 50

    def test_with_zeros(self):
        """Handles zero values."""
        df = pl.DataFrame({"close": [0.0] * 5 + [100.0] * 45})
        result = df.select(ssf("close", length=20))
        assert result.height == 50

    def test_lazy_execution(self, sample_data):
        """Works with LazyFrame."""
        lazy_df = sample_data["pl_df"].lazy()
        result = lazy_df.select(ssf("close", length=20)).collect()
        assert "SSF_20" in result.columns


@pytest.mark.parametrize("length", [5, 20, 60])
def test_the_filter_angle_is_converted_from_degrees(length):
    prices = 100 * np.exp(np.random.default_rng(8).normal(0, 0.02, 400).cumsum())
    frame = pl.DataFrame({"close": prices})
    expected = super_smoother(prices, length, (prices[0], prices[1]))
    for expression in (ssf("close", length), ti.ma("ssf", pl.col("close"), length)):
        np.testing.assert_allclose(frame.select(expression).to_series(), expected, rtol=1e-12)


@pytest.mark.parametrize("length", [5, 20])
def test_the_filter_approaches_talib_from_another_start(length):
    talib = pytest.importorskip("talib")
    prices = 100 * np.exp(np.random.default_rng(9).normal(0, 0.02, 400).cumsum())
    native = pl.DataFrame({"close": prices}).select(ssf("close", length)).to_series().to_numpy()
    accelerated = talib.SSF(prices, length)
    # The start fades by exp(-1.414 * pi / length) per row.
    np.testing.assert_allclose(native[5 * length :], accelerated[5 * length :], rtol=1e-9)
    np.testing.assert_allclose(native[12 * length :], accelerated[12 * length :], rtol=1e-14)


def test_control_the_everget_filter_keeps_its_values():
    prices = np.array([10.0, 11.0, 13.0, 12.0])
    angle = 3.14159 * 1.414 / 4
    decay = np.exp(-angle)
    turn = 2 * decay * np.cos(angle)
    expected = [10.0, 11.0]
    for row in (2, 3):
        moved = 0.5 * (decay * decay - turn + 1) * (prices[row] + prices[row - 1])
        expected.append(moved + turn * expected[-1] - decay * decay * expected[-2])
    result = pl.DataFrame({"close": prices}).select(ssf("close", 4, everget=True)).to_series()
    np.testing.assert_allclose(result, expected, rtol=1e-14)
