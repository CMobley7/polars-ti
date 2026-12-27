# -*- coding: utf-8 -*-
"""Tests for mama."""

import numpy as np
import polars as pl
import pytest
from _upstream_oracles import mama_reference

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
def test_native_mama_follows_the_published_listing(prices, limits):
    actual = _mama(pl.DataFrame({"close": prices}), fastlimit=limits[0], slowlimit=limits[1], talib=False)
    for values, expected in zip(actual.iter_columns(), mama_reference(prices, *limits), strict=True):
        np.testing.assert_allclose(values[3:], expected[3:], rtol=1e-9, atol=0)


@pytest.mark.parametrize("price", [20.03, 57.30, 100.01, 60000.01])
def test_a_step_after_a_flat_stretch_counts_at_full_speed(price):
    """Equal prices have no phase, so the first step moves the average at the fast limit."""
    closes = np.append(np.full(510, price), price + 0.01)
    actual = _mama(pl.DataFrame({"close": closes}), talib=False).row(-1)
    middle = (price + closes[-1]) / 2
    np.testing.assert_allclose(actual, (middle, 0.75 * price + 0.25 * middle), rtol=1e-13)


def test_native_mama_keeps_the_listing_where_talib_rounds():
    """Among equal prices TA-Lib keeps a rounding residue, which then chooses its phase and speed."""
    pytest.importorskip("talib")
    walk = 100 + np.random.default_rng(1).normal(0, 1, 800).cumsum()
    prices = np.concatenate([walk[:400], np.full(100, 100.0), walk[400:]])
    native, accelerated = (
        _mama(pl.DataFrame({"close": prices}), talib=use_talib)["MAMA_0.5_0.05"][500:] for use_talib in (False, True)
    )
    expected = mama_reference(prices, 0.5, 0.05)[0][500:]
    np.testing.assert_allclose(native, expected, rtol=1e-12)
    assert np.max(np.abs(accelerated.to_numpy() - expected)) > 1


@pytest.mark.parametrize("name", ["random walk", "swinging"])
def test_native_mama_approaches_talib(name):
    pytest.importorskip("talib")
    frame = pl.DataFrame({"close": MAMA_SERIES[name]})
    native, accelerated = (_mama(frame, talib=use_talib) for use_talib in (False, True))
    for column in native.columns:
        # TA-Lib starts later. FAMA forgets its start slowest: at the slow limit
        # by a factor of 0.975 per row, faster whenever the phase moves quickly.
        np.testing.assert_allclose(native[column][500:], accelerated[column][500:], rtol=1e-11, atol=0)
