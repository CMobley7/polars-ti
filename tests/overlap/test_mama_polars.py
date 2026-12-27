# -*- coding: utf-8 -*-
"""Tests for mama."""

import numpy as np
import polars as pl
import pytest
from _upstream_oracles import mama_reference

from polars_ti.maps import Imports
from polars_ti.overlap.mama import mama


def _mama(df, **kwargs):
    """Helper: run mama and return the unnested struct as a flat DataFrame."""
    result = df.select(mama("close", **kwargs))
    return result.unnest(result.columns[0])


class TestPlMama:
    @pytest.fixture
    def sample_df(self) -> pl.DataFrame:
        np.random.seed(42)
        return pl.DataFrame(
            {
                "close": 100 + np.cumsum(np.random.randn(100) * 0.5),
            }
        )

    def test_returns_expression(self, sample_df):
        assert isinstance(mama("close"), pl.Expr)

    def test_columns_present(self, sample_df):
        result = _mama(sample_df)
        assert "MAMA_0.5_0.05" in result.columns
        assert "FAMA_0.5_0.05" in result.columns

    def test_talib_version(self, sample_df):
        result = _mama(sample_df, talib=True)
        assert "MAMA_0.5_0.05" in result.columns

    def test_pure_version(self, sample_df):
        result = _mama(sample_df, talib=False)
        assert "MAMA_0.5_0.05" in result.columns

    def test_custom_limits(self, sample_df):
        result = _mama(sample_df, fastlimit=0.4, slowlimit=0.1)
        assert "MAMA_0.4_0.1" in result.columns
        assert "FAMA_0.4_0.1" in result.columns


WALK = 100 + np.random.default_rng(1).normal(0, 1, 600).cumsum()
MAMA_SERIES = {
    "random walk": WALK,
    "swinging": 100 + 5 * np.sin(np.arange(600) / 4) + np.random.default_rng(2).normal(0, 0.3, 600),
    "flat middle": np.concatenate([WALK[:200], np.full(100, 100.0), WALK[200:]]),
    # The products of such small prices underflow, so on many rows the period
    # can't be calculated and the previous one counts.
    "period unavailable": WALK * 1e-161,
}


@pytest.mark.parametrize("prices", MAMA_SERIES.values(), ids=MAMA_SERIES)
@pytest.mark.parametrize("limits", [(0.5, 0.05), (0.8, 0.2)])
def test_mama_follows_the_published_listing(prices, limits):
    actual = _mama(pl.DataFrame({"close": prices}), fastlimit=limits[0], slowlimit=limits[1])
    for values, expected in zip(actual.iter_columns(), mama_reference(prices, *limits), strict=True):
        np.testing.assert_allclose(values[3:], expected[3:], rtol=1e-9, atol=0)


@pytest.mark.parametrize("price", [20.03, 57.30, 100.01, 60000.01])
def test_a_step_after_a_flat_stretch_counts_at_full_speed(price):
    """Equal prices have no phase, so the first step moves the average at the fast limit."""
    closes = np.append(np.full(510, price), price + 0.01)
    actual = _mama(pl.DataFrame({"close": closes})).row(-1)
    middle = (price + closes[-1]) / 2
    np.testing.assert_allclose(actual, (middle, 0.75 * price + 0.25 * middle), rtol=1e-13)


@pytest.mark.parametrize(("dtype", "tolerance"), [(pl.Float64, 1e-9), (pl.Float32, 1e-6)])
@pytest.mark.parametrize(("level", "unchanged"), [(3_000, 0.6), (10_000, 0.9)])
def test_equal_averages_of_different_prices_cancel(level, unchanged, dtype, tolerance):
    """In whole cents nothing is rounded, so the unit of the price must not change the average."""
    random = np.random.default_rng(3)
    steps = np.where(random.random(3000) < unchanged, 0, np.round(random.normal(0, level * 4e-4, 3000)))
    cents = np.maximum(level + np.cumsum(steps), 100)
    actual = _mama(pl.DataFrame({"close": cents / 100}, schema={"close": dtype}))
    for values, expected in zip(actual.iter_columns(), mama_reference(cents, 0.5, 0.05), strict=True):
        np.testing.assert_allclose(values[3:], expected[3:] / 100, rtol=tolerance, atol=0)


# The price rises by five cents, stands still for 60 candles and rises by ten.
STEP_AFTER_A_PAUSE = np.r_[np.arange(3178, 3183), np.full(60, 3183), 3193] / 100


@pytest.mark.parametrize("choice", [{}, {"talib": True}, {"talib": False}])
def test_every_choice_uses_our_formula(choice, monkeypatch):
    if Imports["talib"]:
        import talib

        def called(*args):
            raise AssertionError("TA-Lib's MAMA was called")

        monkeypatch.setattr(talib, "MAMA", called)
    result = _mama(pl.DataFrame({"close": STEP_AFTER_A_PAUSE}), **choice)
    # Without a phase the average moves at the fast limit, so to the middle of both prices.
    assert result["MAMA_0.5_0.05"][-1] == pytest.approx(31.88, rel=1e-13)


def test_control_talib_still_rounds_after_a_pause():
    """Control: this fails once TA-Lib is corrected. Then ``mama`` can use its MAMA again."""
    talib = pytest.importorskip("talib")
    in_dollars, in_cents = (talib.MAMA(prices)[0][-1] for prices in (STEP_AFTER_A_PAUSE, STEP_AFTER_A_PAUSE * 100))
    assert in_cents / 100 == pytest.approx(31.88, rel=1e-13)
    assert in_dollars == pytest.approx(31.835, rel=1e-6)


@pytest.mark.parametrize("name", ["random walk", "swinging"])
def test_mama_approaches_talib(name):
    talib = pytest.importorskip("talib")
    native = _mama(pl.DataFrame({"close": MAMA_SERIES[name]}))
    for values, expected in zip(native.iter_columns(), talib.MAMA(MAMA_SERIES[name]), strict=True):
        # TA-Lib starts later. FAMA forgets its start slowest: at the slow limit
        # by a factor of 0.975 per row, faster whenever the phase moves quickly.
        np.testing.assert_allclose(values[500:], expected[500:], rtol=1e-11, atol=0)
