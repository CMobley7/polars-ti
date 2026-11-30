# -*- coding: utf-8 -*-
"""Tests for all newly implemented trend Polars indicators."""

import numpy as np
import polars as pl
import pytest

import polars_ti as ti


@pytest.fixture
def ohlcv_df() -> pl.DataFrame:
    """Generate reproducible OHLCV test data."""
    np.random.seed(42)
    n = 200
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_ = close + np.random.randn(n) * 0.1
    volume = np.random.randint(1000, 10000, n).astype(float)
    return pl.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


@pytest.fixture
def pd_ohlcv(ohlcv_df):
    """Pandas DataFrameversion of OHLCV data (no pyarrow needed)."""
    return pl.DataFrame({col: ohlcv_df[col].to_numpy() for col in ohlcv_df.columns})


class TestPlDpo:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.dpo import dpo

        result = ohlcv_df.select(dpo("close"))
        assert result.height == 200


class TestPlQstick:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.qstick import qstick

        result = ohlcv_df.select(qstick("open", "close"))
        assert result.height == 200


class TestPlVhf:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.vhf import vhf

        result = ohlcv_df.select(vhf("close"))
        assert result.height == 200


class TestPlDecay:
    def test_linear(self, ohlcv_df):
        from polars_ti.trend.decay import decay

        result = ohlcv_df.select(decay("close", length=5))
        assert result.height == 200


class TestPlTtmTrend:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.ttm_trend import ttm_trend

        result = ohlcv_df.select(ttm_trend("high", "low", "close"))
        assert result.height == 200


class TestPlTsignals:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.tsignals import tsignals

        trend = pl.col("close") > pl.col("close").rolling_mean(window_size=20)
        result = ohlcv_df.select(tsignals(trend))
        assert result.height == 200


class TestPlChop:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.chop import chop

        result = ohlcv_df.select(chop("high", "low", "close"))
        assert result.height == 200

    @pytest.mark.parametrize("ln", [False, True])
    @pytest.mark.parametrize("requested", [False, True])
    def test_rejects_length_one_at_construction(self, ln, requested):
        with pytest.raises(ValueError, match=r"^length .*>= 2"):
            ti.chop("high", "low", "close", length=1, ln=ln, talib=requested)

    @pytest.mark.parametrize("ln", [False, True])
    @pytest.mark.parametrize("requested", [False, True])
    @pytest.mark.parametrize("period", [2, np.int32(2), np.uint64(2)], ids=["python", "signed", "unsigned"])
    def test_two_bar_window_preserves_one_bar_atr(self, ln, requested, period):
        frame = pl.DataFrame({"high": [11.0] * 5, "low": [9.0] * 5, "close": [10.0] * 5})
        name = f"CHOP{'ln' if ln else ''}_2_1_100.0"
        options = {"length": period, "atr_length": 1, "ln": ln, "talib": requested}
        direct = frame.select(ti.chop("high", "low", "close", **options))
        query = frame.lazy().select(ti.chop(pl.col("high") + 0, "low", "close", **options))
        assert query.collect_schema() == direct.schema == {name: pl.Float64}
        assert query.collect().equals(direct)
        assert direct[name][2:].is_finite().all()
        np.testing.assert_allclose(direct[name][2:].to_numpy(), [100.0] * 3)

    def test_duration_keeps_rolling_window_construction_error(self):
        with pytest.raises(TypeError, match=r"^'numpy.timedelta64' object cannot be interpreted as an integer"):
            ti.chop("high", "low", "close", length=np.timedelta64(2, "ns"))

    @pytest.mark.parametrize("requested", [False, True])
    def test_length_error_propagates_through_accessor_and_study(self, requested):
        frame = pl.DataFrame({"high": [11.0], "low": [9.0], "close": [10.0]})
        study = ti.Study(name="one bar CHOP", ti=[dict(kind="chop", length=1)])
        with pytest.raises(ValueError, match=r"length .*>= 2"):
            frame.ti.chop(length=1, talib=requested)
        with pytest.raises(ValueError, match=r"length .*>= 2"):
            frame.ti.study(study, talib=requested, errors="raise")


class TestPlVortex:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.vortex import vortex

        result = ohlcv_df.select(vortex("high", "low", "close"))
        assert result.height == 200


class TestPlAroon:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.aroon import aroon

        result = ohlcv_df.select(aroon("high", "low"))
        assert result.height == 200


class TestPlAdx:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.adx import adx

        result = ohlcv_df.select(adx("high", "low", "close"))
        assert result.height == 200


class TestPlPsar:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.psar import psar

        result = ohlcv_df.select(psar("high", "low"))
        assert result.height == 200


class TestPlCksp:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.cksp import cksp

        result = ohlcv_df.select(cksp("high", "low", "close"))
        assert result.height == 200


class TestPlRwi:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.rwi import rwi

        result = ohlcv_df.select(rwi("high", "low", "close"))
        assert result.height == 200


class TestPlHtTrendline:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.ht_trendline import ht_trendline

        result = ohlcv_df.select(ht_trendline("close"))
        assert result.height == 200


class TestPlTrama:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.trama import trama

        result = ohlcv_df.select(trama("close"))
        assert result.height == 200


class TestPlTrendflex:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.trendflex import trendflex

        result = ohlcv_df.select(trendflex("close"))
        assert result.height == 200


class TestPlZigzag:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.zigzag import zigzag

        result = ohlcv_df.select(zigzag("high", "low"))
        assert result.height == 200


class TestPlPmax:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.pmax import pmax

        result = ohlcv_df.select(pmax("high", "low", "close"))
        assert result.height == 200


class TestPlAlphatrend:
    def test_returns_expression(self, ohlcv_df):
        from polars_ti.trend.alphatrend import alphatrend

        result = ohlcv_df.select(alphatrend("high", "low", "close"))
        assert result.height == 200
