# -*- coding: utf-8 -*-
"""Tests for pl_cti - Polars + Numba implementation."""

import numpy as np
import polars as pl
import pytest
from polars_ti.momentum.cti import cti


class TestPlCti:
    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        n = 100
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return pl.DataFrame({"close": close})

    def test_returns_expr(self):
        expr = cti("close")
        assert isinstance(expr, pl.Expr)

    def test_has_cti_column(self, sample_df):
        result = sample_df.select(cti("close"))
        assert "CTI_12" in result.columns

    def test_has_valid_values(self, sample_df):
        result = sample_df.select(cti("close"))
        assert result["CTI_12"][15:].is_nan().sum() == 0

    def test_offset_parameter(self, sample_df):
        result_no_offset = sample_df.select(cti("close", offset=0))
        result_with_offset = sample_df.select(cti("close", offset=5))
        # offset shifts all values by 5, adding 5 more nulls
        assert result_with_offset["CTI_12"].null_count() > result_no_offset["CTI_12"].null_count()

    def test_lazy_execution(self, sample_df):
        result = sample_df.lazy().select(cti("close")).collect()
        assert "CTI_12" in result.columns

    def test_custom_length(self, sample_df):
        result = sample_df.select(cti("close", length=20))
        assert "CTI_20" in result.columns

    def test_values_in_range(self, sample_df):
        """CTI should be between -1 and 1."""
        result = sample_df.select(cti("close"))
        valid = result["CTI_12"].filter(~result["CTI_12"].is_nan())
        assert valid.min() >= -1.0
        assert valid.max() <= 1.0

    def test_with_null_values(self):
        df = pl.DataFrame({"close": [100.0, None, 102.0] + [100.0] * 50})
        result = df.select(cti("close"))
        assert result.height == 53


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("missing", [None, float("nan"), float("inf"), float("-inf")])
def test_windows_with_a_missing_price_are_missing(missing: float | None, talib: bool) -> None:
    prices: list[float | None] = [100.0 + 0.1 * row + (row % 3) for row in range(40)]
    complete = pl.DataFrame({"close": prices}).select(cti("close", 5, talib=talib)).to_series().to_numpy()
    prices[20] = missing
    result = pl.DataFrame({"close": prices}).select(cti("close", 5, talib=talib)).to_series().to_numpy()
    assert np.isnan(result[[*range(4), *range(20, 25)]]).all()
    np.testing.assert_allclose(result[4:20], complete[4:20], rtol=1e-9)
    np.testing.assert_allclose(result[25:], complete[25:], rtol=1e-9)


@pytest.mark.parametrize("talib", [False, True])
def test_flat_prices_have_no_trend(talib: bool) -> None:
    result = pl.DataFrame({"close": [100.1] * 20}).select(cti("close", 5, talib=talib)).to_series()
    assert result[4:].to_list() == [0.0] * 16
