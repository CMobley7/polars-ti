# -*- coding: utf-8 -*-
"""Tests for pl_kvo."""

import numpy as np
import polars as pl
import pytest
from polars_ti.volume.kvo import kvo


class TestPlKvo:
    @pytest.fixture
    def sample_df(self) -> pl.DataFrame:
        np.random.seed(42)
        n = 100
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        high = close + np.abs(np.random.randn(n) * 0.3)
        low = close - np.abs(np.random.randn(n) * 0.3)
        volume = np.abs(np.random.randn(n) * 1000) + 100
        return pl.DataFrame(
            {
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        )

    def test_returns_list_of_expressions(self, sample_df):
        exprs = kvo("high", "low", "close", "volume")
        assert isinstance(exprs, list)
        assert len(exprs) == 2

    def test_output_has_correct_columns(self, sample_df):
        exprs = kvo("high", "low", "close", "volume")
        result = sample_df.select(exprs)
        assert "KVO_34_55_13" in result.columns
        assert "KVOs_34_55_13" in result.columns

    def test_offset_shifts_result(self, sample_df):
        exprs = kvo("high", "low", "close", "volume", offset=5)
        result = sample_df.select(exprs)
        arr = result["KVO_34_55_13"].to_numpy()
        assert all(np.isnan(arr[:5]))

    def test_with_null_values(self):
        df = pl.DataFrame(
            {
                "high": [None] + [101.0] * 79,
                "low": [None] + [99.0] * 79,
                "close": [None] + [100.0] * 79,
                "volume": [None] + [1000.0] * 79,
            }
        )
        exprs = kvo("high", "low", "close", "volume")
        result = df.select(exprs)
        assert result.height == 80

    def test_lazy_execution(self, sample_df):
        lazy_df = sample_df.lazy()
        exprs = kvo("high", "low", "close", "volume")
        result = lazy_df.select(exprs).collect()
        assert "KVO_34_55_13" in result.columns

    def test_custom_parameters(self, sample_df):
        exprs = kvo("high", "low", "close", "volume", fast=20, slow=40, mamode="sma")
        result = sample_df.select(exprs)
        assert "KVO_20_40_13" in result.columns


def _swinging_candles() -> pl.DataFrame:
    rows = np.arange(150.0)
    close = 100 + 4 * np.sin(rows / 7) + np.sin(rows * 1.7)
    high, low = close + 1 + np.cos(rows) ** 2, close - 1 - np.sin(rows * 0.6) ** 2
    return pl.DataFrame({"high": high, "low": low, "close": close, "volume": 1000 + 300 * np.cos(rows / 3)})


@pytest.mark.parametrize("setting", [{"mamode": "ema"}, {"mamode": "ema", "talib": False}, {"talib": False}])
def test_control_our_formula_keeps_its_numbers(setting):
    """The numbers come from commit 04d9a20, before TA-Lib's formula became the default."""
    line, signal = (
        column.cast(pl.Float64).fill_null(np.nan).to_numpy()
        for column in _swinging_candles().select(kvo("high", "low", "close", "volume", **setting)).iter_columns()
    )
    assert np.flatnonzero(np.isfinite(line))[0] == 55
    assert np.flatnonzero(np.isfinite(signal))[0] == 67
    np.testing.assert_allclose(line[[55, -1]], [-38.11611947553075, -13.605282357206908], rtol=1e-12)
    np.testing.assert_allclose(signal[[67, -1]], [-46.16319679514827, 16.35242632134856], rtol=1e-12)
