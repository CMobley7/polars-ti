# -*- coding: utf-8 -*-
"""Tests for pl_avsl."""

from fractions import Fraction

import numpy as np
import polars as pl
import pytest
from polars_ti.volatility.avsl import avsl


class TestPlAvsl:
    @pytest.fixture
    def sample_data(self):
        np.random.seed(42)
        n = 150
        high = 100 + np.cumsum(np.random.randn(n) * 0.5) + np.abs(np.random.randn(n) * 0.3)
        low = high - np.abs(np.random.randn(n) * 0.5) - 0.2
        close = (high + low) / 2 + np.random.randn(n) * 0.1
        volume = np.abs(np.random.randn(n) * 1000000) + 100000
        return {"close": close, "low": low, "volume": volume}

    def test_returns_expression(self, sample_data):
        result = avsl("close", "low", "volume")
        assert isinstance(result, pl.Expr)

    def test_output_has_correct_alias(self, sample_data):
        df = pl.DataFrame(sample_data)
        result = df.select(avsl("close", "low", "volume", fast_period=12, slow_period=26))
        assert "AVSL" in result.columns[0]

    def test_with_null_values(self, sample_data):
        data = sample_data.copy()
        data["close"] = data["close"].copy()
        data["close"][10:15] = np.nan
        df = pl.DataFrame(data)
        result = df.select(avsl("close", "low", "volume"))
        assert result.height == 150

    def test_with_zeros(self, sample_data):
        data = sample_data.copy()
        data["low"] = data["low"].copy()
        data["low"][50:55] = 50.0
        df = pl.DataFrame(data)
        result = df.select(avsl("close", "low", "volume"))
        assert result.height == 150

    def test_lazy_execution(self, sample_data):
        df = pl.DataFrame(sample_data)
        result = df.lazy().select(avsl("close", "low", "volume")).collect()
        assert result.height == 150


def _exact_avsl(close: np.ndarray, low: np.ndarray, volume: np.ndarray, fast: int = 12, slow: int = 26) -> np.ndarray:
    """Calculate the published formula with fractions, so no rounding can choose a sign."""
    prices, lows, traded = ([Fraction(value) for value in column.tolist()] for column in (close, low, volume))

    def mean(values: list[Fraction], row: int, length: int) -> Fraction:
        return sum(values[row - length + 1 : row + 1]) / length

    turnover = [price * amount for price, amount in zip(prices, traded, strict=True)]
    adjusted: dict[int, Fraction] = {}
    raw: dict[int, Fraction] = {}
    result = np.full(len(close), np.nan)
    for row in range(slow - 1, len(close)):
        fast_volume, slow_volume = mean(traded, row, fast), mean(traded, row, slow)
        if not fast_volume or not slow_volume:
            continue
        difference = mean(turnover, row, slow) / slow_volume - mean(prices, row, slow)
        ratio = mean(turnover, row, fast) / fast_volume / mean(prices, row, fast)
        share = fast_volume / slow_volume
        sign = difference if abs(difference) >= 1 else 1 if difference >= 0 else -1
        adjusted[row] = lows[row] / (sign * ratio)
        window = range(row - slow + 1, row + 1)
        if all(index in adjusted for index in window):
            raw[row] = (
                lows[row] - sum(adjusted[index] for index in window) / slow / 100 + 2 * difference * ratio * share**2
            )
        if all(index in raw for index in window):
            result[row] = float(sum(raw[index] for index in window) / slow)
    return result


def _assert_exact(close: np.ndarray, volume: np.ndarray, talib: bool) -> None:
    low = close - 0.5
    frame = pl.DataFrame({"close": close, "low": low, "volume": volume})
    actual = frame.select(avsl("close", "low", "volume", talib=talib)).to_series().to_numpy()
    expected = _exact_avsl(close, low, volume)
    assert np.isfinite(expected).sum() >= 80
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("pause", [0, 9])
def test_rounding_never_chooses_the_sign_of_a_flat_market(pause: int, talib: bool) -> None:
    """Weighted and plain average are equal here, so every window counts as rising."""
    volume = np.round(np.random.default_rng(1).lognormal(0, 1.5, 160), 4)
    _assert_exact(np.full(160, 100.1), np.where(np.arange(160) % 60 < pause, 0, volume), talib)


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize(
    ("prices", "volumes"),
    [
        pytest.param((100_000, 100_000.01), (5_001, 4_999), id="one cent at a high price"),
        pytest.param((100, 100.01), (3, 1), id="more volume at the lower price"),
    ],
)
def test_control_a_small_real_difference_keeps_its_sign(
    prices: tuple[float, float], volumes: tuple[float, float], talib: bool
) -> None:
    """Control: the average weighted by volume lies below the plain one, by 1e-11 of the price or more."""
    _assert_exact(np.tile(prices, 80), np.tile(volumes, 80), talib)
