# -*- coding: utf-8 -*-
"""Tests for pl_inertia - Polars implementation."""

import numpy as np
import polars as pl
import pytest
from polars_ti.maps import Imports
from polars_ti.momentum.inertia import inertia


class TestPlInertia:
    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        n = 200
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return pl.DataFrame({"close": close})

    def test_returns_expr(self):
        expr = inertia("close")
        assert isinstance(expr, pl.Expr)

    def test_has_inertia_column(self, sample_df):
        result = sample_df.select(inertia("close"))
        assert "INERTIA_20_14" in result.columns

    def test_has_valid_values(self, sample_df):
        result = sample_df.select(inertia("close"))
        assert result["INERTIA_20_14"][55:].null_count() == 0

    def test_offset_parameter(self, sample_df):
        result_no_offset = sample_df.select(inertia("close", offset=0))
        result_with_offset = sample_df.select(inertia("close", offset=5))
        # Offset should add more nulls
        assert result_with_offset["INERTIA_20_14"].null_count() > result_no_offset["INERTIA_20_14"].null_count()

    def test_lazy_execution(self, sample_df):
        result = sample_df.lazy().select(inertia("close")).collect()
        assert "INERTIA_20_14" in result.columns

    def test_custom_lengths(self, sample_df):
        result = sample_df.select(inertia("close", length=10, rvi_length=7))
        assert "INERTIA_10_7" in result.columns


class TestPlInertiaAccessorModes:
    """Regression: the df.ti.inertia accessor must resolve high/low so the
    refined=True and thirds=True modes work (previously raised
    ColumnNotFoundError because high/low were never passed)."""

    @pytest.fixture
    def ohlc_df(self):
        np.random.seed(11)
        n = 200
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        high = close + np.abs(np.random.randn(n)) * 0.3
        low = close - np.abs(np.random.randn(n)) * 0.3
        return pl.DataFrame({"high": high, "low": low, "close": close})

    def test_accessor_default(self, ohlc_df):
        out = ohlc_df.ti.inertia()
        assert out.height == 200

    def test_accessor_refined(self, ohlc_df):
        out = ohlc_df.ti.inertia(refined=True)
        assert out.height == 200

    def test_accessor_thirds(self, ohlc_df):
        out = ohlc_df.ti.inertia(thirds=True)
        assert out.height == 200


def _swinging_candles() -> pl.DataFrame:
    rows = np.arange(150.0)
    close = 100 + 4 * np.sin(rows / 7) + np.sin(rows * 1.7)
    high, low = close + 1 + np.cos(rows) ** 2, close - 1 - np.sin(rows * 0.6) ** 2
    return pl.DataFrame({"high": high, "low": low, "close": close, "volume": 1000 + 300 * np.cos(rows / 3)})


@pytest.mark.parametrize(
    ("setting", "use_talib", "first", "start", "end"),
    [
        ({}, True, 45, 50.568859539738746, 55.91309819511856),
        ({"refined": True}, True, 45, 51.88642169118445, 54.896473908495054),
        ({}, False, 32, 47.862286129133125, 55.91309837045928),
        ({"refined": True}, False, 32, 39.97769550616686, 54.89647409660074),
    ],
)
def test_control_our_formula_keeps_its_numbers(setting, use_talib, first, start, end):
    """The numbers come from commit 04d9a20, before TA-Lib's formula became the default."""
    if use_talib and not Imports["talib"]:
        pytest.skip("requires actual TA-Lib")
    expression = inertia("close", "high", "low", mamode="ema", talib=use_talib, **setting)
    values = _swinging_candles().select(expression).to_series().cast(pl.Float64).fill_null(np.nan).to_numpy()
    assert np.flatnonzero(np.isfinite(values))[0] == first
    np.testing.assert_allclose(values[[first, -1]], [start, end], rtol=1e-11)
