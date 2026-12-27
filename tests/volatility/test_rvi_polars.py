# -*- coding: utf-8 -*-
"""Tests for pl_rvi."""

import numpy as np
import polars as pl
import pytest
from polars_ti.maps import Imports
from polars_ti.volatility.rvi import rvi


class TestPlRvi:
    @pytest.fixture
    def sample_data(self):
        np.random.seed(42)
        n = 100
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        high = close + np.abs(np.random.randn(n) * 0.3)
        low = close - np.abs(np.random.randn(n) * 0.3)
        return {"close": close, "high": high, "low": low}

    def test_returns_expression(self, sample_data):
        result = rvi("close")
        assert isinstance(result, pl.Expr)

    def test_output_has_correct_alias(self, sample_data):
        df = pl.DataFrame(sample_data)
        result = df.select(rvi("close"))
        assert "RVI" in result.columns[0]

    def test_with_null_values(self, sample_data):
        data = sample_data.copy()
        data["close"] = np.array(data["close"])
        data["close"][10:15] = np.nan
        df = pl.DataFrame(data)
        result = df.select(rvi("close"))
        assert result.height == 100

    def test_with_zeros(self, sample_data):
        data = sample_data.copy()
        data["close"] = np.array(data["close"])
        data["close"][50:55] = data["close"][49]  # Flat region (0 diff)
        df = pl.DataFrame(data)
        result = df.select(rvi("close"))
        assert result.height == 100

    def test_lazy_execution(self, sample_data):
        df = pl.DataFrame(sample_data)
        result = df.lazy().select(rvi("close")).collect()
        assert result.height == 100

    def test_mamode_dispatch_restored(self, sample_data):
        """Regression: non-sma/ema mamodes route through the ma() dispatcher.

        Previously any mamode other than 'sma'/'ema' silently fell back to EMA.
        A non-default MA type must now change the output, while the default
        average of our own formula is still the EMA.
        """
        df = pl.DataFrame(sample_data)
        default = df.select(rvi("close", talib=False)).to_numpy().ravel()
        explicit_ema = df.select(rvi("close", mamode="ema", talib=False)).to_numpy().ravel()
        wma = df.select(rvi("close", mamode="wma", talib=False)).to_numpy().ravel()
        rma = df.select(rvi("close", mamode="rma", talib=False)).to_numpy().ravel()

        np.testing.assert_array_equal(np.isnan(default), np.isnan(explicit_ema))
        m = ~np.isnan(default)
        assert np.array_equal(default[m], explicit_ema[m])

        # Non-default MA types now actually change the result.
        assert not np.allclose(default, wma, equal_nan=True)
        assert not np.allclose(default, rma, equal_nan=True)
        # wma is no longer a silent alias of the ema fallback.
        assert not np.allclose(explicit_ema, wma, equal_nan=True)


def _swinging_candles() -> pl.DataFrame:
    rows = np.arange(150.0)
    close = 100 + 4 * np.sin(rows / 7) + np.sin(rows * 1.7)
    high, low = close + 1 + np.cos(rows) ** 2, close - 1 - np.sin(rows * 0.6) ** 2
    return pl.DataFrame({"high": high, "low": low, "close": close, "volume": 1000 + 300 * np.cos(rows / 3)})


OUR_FORMULA = {
    # Mode, use_talib: first row with a value, that value and the last one.
    ("", True): (26, 43.73538815033142, 58.78934785218185),
    ("refined", True): (26, 35.52572410075156, 49.88892276496745),
    ("thirds", True): (26, 38.26227878394484, 52.855731127372245),
    ("", False): (13, 0.0, 58.78934776509772),
    ("refined", False): (13, 0.0, 49.888922682702244),
    ("thirds", False): (13, 0.0, 52.85573104350073),
}


@pytest.mark.parametrize(("mode", "use_talib"), OUR_FORMULA)
def test_control_our_formula_keeps_its_numbers(mode, use_talib):
    """The numbers come from commit 04d9a20, before TA-Lib's formula became the default."""
    if use_talib and not Imports["talib"]:
        pytest.skip("requires actual TA-Lib")
    first, start, end = OUR_FORMULA[mode, use_talib]
    setting = {mode: True} if mode else {}
    for choice in ({"mamode": "ema"},) if use_talib else ({"mamode": "ema"}, {}):
        expression = rvi("close", "high", "low", talib=use_talib, **setting, **choice)
        values = _swinging_candles().select(expression).to_series().to_numpy()
        assert np.flatnonzero(np.isfinite(values))[0] == first
        np.testing.assert_allclose(values[[first, -1]], [start, end], rtol=1e-12)
