# -*- coding: utf-8 -*-
"""Tests for pl_crsi - Polars + Numba implementation."""

import numpy as np
import polars as pl
import pytest
from polars_ti.momentum.crsi import crsi
from polars_ti.momentum.rsi import rsi


class TestPlCrsi:
    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        n = 200  # Need enough for length_rank=100
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return pl.DataFrame({"close": close})

    def test_returns_expr(self):
        expr = crsi("close")
        assert isinstance(expr, pl.Expr)

    def test_has_crsi_column(self, sample_df):
        result = sample_df.select(crsi("close"))
        assert "CRSI_3_2_100" in result.columns

    def test_has_valid_values(self, sample_df):
        result = sample_df.select(crsi("close"))
        # After warmup (100 + some buffer), should have values
        assert result["CRSI_3_2_100"][120:].is_nan().sum() == 0

    def test_offset_parameter(self, sample_df):
        result_no_offset = sample_df.select(crsi("close", offset=0, talib=False))
        result_with_offset = sample_df.select(crsi("close", offset=5, talib=False))
        assert result_with_offset["CRSI_3_2_100"].null_count() > result_no_offset["CRSI_3_2_100"].null_count()

    def test_lazy_execution(self, sample_df):
        result = sample_df.lazy().select(crsi("close")).collect()
        assert "CRSI_3_2_100" in result.columns

    def test_talib_true(self, sample_df):
        result = sample_df.select(crsi("close", talib=True))
        assert "CRSI_3_2_100" in result.columns

    def test_talib_false(self, sample_df):
        result = sample_df.select(crsi("close", talib=False))
        assert "CRSI_3_2_100" in result.columns

    def test_custom_parameters(self, sample_df):
        result = sample_df.select(crsi("close", length_rsi=5, length_streak=3, length_rank=50))
        assert "CRSI_5_3_50" in result.columns

    def test_values_in_range(self, sample_df):
        """CRSI should be between 0 and 100."""
        result = sample_df.select(crsi("close"))
        valid = result["CRSI_3_2_100"].filter(~result["CRSI_3_2_100"].is_nan())
        assert valid.min() >= 0
        assert valid.max() <= 100

    def test_scalar_parameter(self, sample_df):
        """Restored ``scalar`` param: default unchanged, non-default changes the
        native RSI components (TA-Lib RSI ignores scalar, so test the native path)."""
        col = "CRSI_3_2_100"
        c_def = sample_df.select(crsi("close", talib=False))[col].to_numpy()
        c_hundred = sample_df.select(crsi("close", scalar=100.0, talib=False))[col].to_numpy()
        c_fifty = sample_df.select(crsi("close", scalar=50.0, talib=False))[col].to_numpy()

        assert np.array_equal(c_def, c_hundred, equal_nan=True)
        assert np.nanmax(np.abs(c_fifty - c_def)) > 0.0


# The example printed on p. 7 of the Connors guidebook: closes and streak durations.
# The first day has no streak.
CLOSES = [20.00, 20.50, 20.75, 19.75, 19.50, 19.35, 19.35, 19.40]
STREAKS = [None, 1, 2, -1, -2, -3, 0, 1]


def _reference(closes: list[float | None], streaks: list[int | None], rank: int, talib: bool) -> np.ndarray:
    """Average both RSIs and the share of earlier returns below the newest one."""
    returns = [None] + [
        None if old is None or new is None else (new - old) / old for old, new in zip(closes, closes[1:], strict=False)
    ]
    shares = [np.nan] * len(closes)
    for row in range(rank + 1, len(closes)):
        if returns[row] is not None:
            window = [value for value in returns[row - rank : row] if value is not None]
            shares[row] = 100 * sum(value < returns[row] for value in window) / rank
    frame = pl.DataFrame({"close": closes, "streak": pl.Series(streaks, dtype=pl.Float64)})
    parts = frame.select(rsi("close", 2, talib=talib).alias("price"), rsi("streak", 3, talib=talib).alias("streak"))
    return (parts["price"].to_numpy() + parts["streak"].to_numpy() + shares) / 3


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("whole", [False, True], ids=["float", "whole"])
def test_the_streak_counts_the_days_of_a_run(whole: bool, talib: bool) -> None:
    closes = [*CLOSES, 19.5, 19.7, 19.9, 19.2, 19.1, 19.6]
    streaks = [*STREAKS, 2, 3, 4, -1, -2, 1]
    frame = pl.DataFrame({"close": closes})
    if whole:
        frame = frame.select((pl.col("close") * 100).round().cast(pl.Int64))
    actual = frame.select(crsi("close", 2, 3, 4, talib=talib)).to_series().to_numpy()
    expected = _reference(closes, streaks, 4, talib)
    assert np.isfinite(expected).sum() == 9
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("whole", [False, True], ids=["float", "whole"])
def test_a_missing_price_resets_the_streak(whole: bool) -> None:
    closes = [*CLOSES, None, 19.5, 19.7, 19.9]
    streaks = [*STREAKS, 0, 0, 1, 2]
    frame = pl.DataFrame({"close": closes})
    if whole:
        frame = frame.select((pl.col("close") * 100).round().cast(pl.Int64))
    actual = frame.select(crsi("close", 2, 3, 4, talib=False)).to_series().fill_null(np.nan).to_numpy()
    expected = _reference(closes, streaks, 4, False)
    assert np.isfinite(expected[-2:]).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("missing", [0, 5])
def test_the_rank_waits_for_a_full_window_of_returns(missing: int, talib: bool) -> None:
    """The first price has no return, so 100 returns need 101 earlier rows."""
    prices = 100 + np.random.default_rng(4).normal(size=130).cumsum()
    frame = pl.DataFrame({"close": [None] * missing + prices.tolist()})
    result = frame.select(crsi("close", talib=talib)).to_series()
    assert result.is_finite().fill_null(False).arg_true().to_list() == list(range(missing + 101, missing + 130))
