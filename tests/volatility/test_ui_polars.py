# -*- coding: utf-8 -*-
"""Tests for pl_ui."""

import math
from fractions import Fraction

import numpy as np
import polars as pl
import pytest
from polars_ti.volatility.ui import ui


class TestPlUi:
    @pytest.fixture
    def sample_data(self):
        np.random.seed(42)
        n = 100
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return {"close": close}

    def test_returns_expression(self, sample_data):
        result = ui("close")
        assert isinstance(result, pl.Expr)

    def test_output_has_correct_alias(self, sample_data):
        df = pl.DataFrame(sample_data)
        result = df.select(ui("close"))
        assert "UI" in result.columns[0]

    def test_with_null_values(self, sample_data):
        data = sample_data.copy()
        data["close"] = np.array(data["close"])
        data["close"][10:15] = np.nan
        df = pl.DataFrame(data)
        result = df.select(ui("close"))
        assert result.height == 100

    def test_with_zeros(self, sample_data):
        data = sample_data.copy()
        data["close"] = np.array(data["close"])
        data["close"][50:55] = 0.001  # Near-zero to avoid div/0
        df = pl.DataFrame(data)
        result = df.select(ui("close"))
        assert result.height == 100

    def test_lazy_execution(self, sample_data):
        df = pl.DataFrame(sample_data)
        result = df.lazy().select(ui("close")).collect()
        assert result.height == 100


def _exact_ulcer_index(prices: list[float], length: int) -> list[float | None]:
    """Compute the index from exact fractions; only the last root is rounded."""
    exact = [Fraction(price) for price in prices]
    squares: list[Fraction | None] = [None] * (length - 1)
    for row in range(length - 1, len(exact)):
        peak = max(exact[row - length + 1 : row + 1])
        squares.append((100 * (exact[row] - peak) / peak) ** 2)
    index: list[float | None] = [None] * min(2 * length - 2, len(exact))
    for row in range(2 * length - 2, len(exact)):
        index.append(math.sqrt(sum(squares[row - length + 1 : row + 1]) / length))
    return index


def _random_prices(rows: int, step: float, tick: float | None = None) -> list[float]:
    prices = 100 + np.cumsum(np.random.default_rng(2).normal(0, step, rows))
    return (prices if tick is None else np.round(prices / tick) * tick).tolist()


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("length", [2, 3, 4, 14])
@pytest.mark.parametrize(
    "prices",
    [
        pytest.param(_random_prices(400, 0.5), id="ordinary"),
        pytest.param(_random_prices(400, 0.5, tick=0.25), id="price grid"),
        # Small drawdowns follow a loss of 99 percent, the largest residue a running sum can keep.
        pytest.param([*_random_prices(50, 0.5), 1.0, *_random_prices(300, 0.0005)], id="after a crash"),
    ],
)
def test_ui_equals_exact_arithmetic(prices: list[float], length: int, talib: bool) -> None:
    result = pl.DataFrame({"close": prices}).select(ui("close", length, talib=talib)).to_series().to_list()
    expected = _exact_ulcer_index(prices, length)
    assert [value is None for value in result] == [value is None for value in expected]
    # Windows without a drawdown are exactly zero, never NaN or a rounding residue.
    assert [row for row, value in enumerate(result) if value == 0] == [
        row for row, value in enumerate(expected) if value == 0
    ]
    # The rounding of a drawdown relative to its peak is all that may remain.
    np.testing.assert_allclose(np.array(result, float), np.array(expected, float), rtol=1e-12, atol=2e-14)


def test_ui_without_everget_makes_no_talib_call(monkeypatch: pytest.MonkeyPatch) -> None:
    talib = pytest.importorskip("talib")

    def refuse(*args: object) -> None:
        raise AssertionError("ULCER_ROLL gives other values for a peak of zero")

    monkeypatch.setattr(talib, "ULCER_ROLL", refuse)
    result = pl.DataFrame({"close": [0.0] * 6}).select(ui("close", 2, talib=True)).to_series()
    assert result.null_count() == 2
    assert result.is_nan().sum() == 4
