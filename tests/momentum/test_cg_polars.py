# -*- coding: utf-8 -*-
"""Tests for pl_cg - Polars + Numba implementation."""

import math

import numpy as np
import polars as pl
import pytest
from polars_ti.momentum.cg import cg, nb_cg


class TestPlCg:
    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        n = 100
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return pl.DataFrame({"close": close})

    def test_returns_expr(self):
        expr = cg("close")
        assert isinstance(expr, pl.Expr)

    def test_has_cg_column(self, sample_df):
        result = sample_df.select(cg("close"))
        assert "CG_10" in result.columns

    def test_has_valid_values(self, sample_df):
        result = sample_df.select(cg("close"))
        assert result["CG_10"][15:].null_count() == 0

    def test_offset_parameter(self, sample_df):
        result_no_offset = sample_df.select(cg("close", offset=0))
        result_with_offset = sample_df.select(cg("close", offset=5))
        # With offset, values are shifted
        assert result_with_offset["CG_10"].is_nan().sum() > result_no_offset["CG_10"].is_nan().sum()

    def test_lazy_execution(self, sample_df):
        result = sample_df.lazy().select(cg("close")).collect()
        assert "CG_10" in result.columns

    def test_custom_length(self, sample_df):
        result = sample_df.select(cg("close", length=15))
        assert "CG_15" in result.columns

    def test_with_null_values(self):
        df = pl.DataFrame({"close": [100.0, None, 102.0] + [100.0] * 50})
        result = df.select(cg("close"))
        assert result.height == 53

    def test_values_are_negative(self, sample_df):
        """CG values should be negative (formula has negative sign)."""
        result = sample_df.select(cg("close"))
        # Most CG values should be negative
        valid_values = result["CG_10"].filter(~result["CG_10"].is_nan())
        assert valid_values.mean() < 0


def _reference(prices: np.ndarray, length: int) -> list[float]:
    """Ehlers, "The CG Oscillator": the newest price has weight 1, the oldest weight length."""
    values = [math.nan] * len(prices)
    for row in range(length - 1, len(prices)):
        window = prices[row - length + 1 : row + 1]
        weights = range(length, 0, -1)
        values[row] = -math.fsum(weight * price for weight, price in zip(weights, window)) / math.fsum(window)
    return values


def test_the_newest_price_has_the_smallest_weight():
    result = pl.DataFrame({"close": [10.0, 20.0, 40.0, 10.0]}).select(cg("close", 3)).to_series()
    # -(1 * 40 + 2 * 20 + 3 * 10) / 70 and -(1 * 10 + 2 * 40 + 3 * 20) / 70
    np.testing.assert_allclose(result.to_numpy(), [np.nan, np.nan, -11 / 7, -15 / 7], rtol=1e-15)


@pytest.mark.parametrize("length", [2, 10, 60])
def test_cg_equals_the_published_sum(length):
    prices = 100 * np.exp(np.random.default_rng(3).normal(0, 0.02, 400).cumsum())
    np.testing.assert_allclose(nb_cg(prices, length), _reference(prices, length), rtol=4e-15)


def test_extreme_prices_use_the_published_weights():
    # The weighted sum overflows while the plain sum of the second window does not.
    np.testing.assert_allclose(nb_cg(np.array([1e308, 1e308, 0.0]), 3)[-1], -2.5, rtol=1e-15)
    np.testing.assert_allclose(nb_cg(np.array([1e308, 1e307, 0.0]), 3)[-1], -32 / 11, rtol=1e-15)


def test_control_later_prices_never_change_an_earlier_value():
    prices = 100 + np.random.default_rng(4).normal(0, 1, 300).cumsum()
    prices[70] = 1e12
    complete = nb_cg(prices, 10)
    for rows in range(1, len(prices)):
        np.testing.assert_array_equal(nb_cg(prices[:rows], 10), complete[:rows])


def test_control_a_window_with_a_sum_near_zero_has_no_value():
    assert np.isnan(nb_cg(np.array([1.0, -1.0, 0.0, 1.0]), 3)[2:]).all()
