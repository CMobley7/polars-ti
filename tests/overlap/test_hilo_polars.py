# -*- coding: utf-8 -*-
"""Tests for hilo (Gann HiLo Activator)."""

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.overlap.hilo import hilo


def _hilo(df, **kwargs):
    """Helper: run hilo and return the unnested struct as a flat DataFrame."""
    result = df.select(hilo("high", "low", "close", **kwargs))
    return result.unnest(result.columns[0])


class TestPlHilo:
    """Test suite for the hilo Polars implementation."""

    @pytest.fixture
    def sample_df(self) -> pl.DataFrame:
        """Create sample OHLC DataFrame."""
        np.random.seed(42)
        n = 100
        base = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return pl.DataFrame(
            {
                "high": base + np.abs(np.random.randn(n)),
                "low": base - np.abs(np.random.randn(n)),
                "close": base,
            }
        )

    def test_returns_expression(self, sample_df):
        """hilo() returns a Polars expression."""
        assert isinstance(hilo("high", "low", "close"), pl.Expr)

    def test_returns_dataframe_with_correct_columns(self, sample_df):
        """Test that hilo returns a struct with the expected columns."""
        result = _hilo(sample_df, high_length=13, low_length=21)
        assert "HILO_13_21" in result.columns
        assert "HILOl_13_21" in result.columns
        assert "HILOs_13_21" in result.columns

    def test_preserves_original_columns(self, sample_df):
        """Original columns are preserved when added with with_columns."""
        result = sample_df.with_columns(hilo("high", "low", "close").alias("HILO"))
        assert "high" in result.columns
        assert "low" in result.columns
        assert "close" in result.columns

    def test_custom_lengths(self, sample_df):
        """Test with custom high and low lengths."""
        result = _hilo(sample_df, high_length=10, low_length=15)
        assert "HILO_10_15" in result.columns

    def test_different_mamode(self, sample_df):
        """Test with different MA modes."""
        result_sma = _hilo(sample_df, mamode="sma")
        result_ema = _hilo(sample_df, mamode="ema")

        hilo_sma = result_sma.get_column("HILO_13_21").to_numpy()
        hilo_ema = result_ema.get_column("HILO_13_21").to_numpy()

        mask = ~(np.isnan(hilo_sma) | np.isnan(hilo_ema))
        assert np.any(hilo_sma[mask] != hilo_ema[mask])

    def test_offset_shifts_results(self, sample_df):
        """Test that offset parameter shifts results."""
        result_offset = _hilo(sample_df, offset=5)

        arr = result_offset.get_column("HILO_13_21").to_numpy()
        assert np.isnan(arr[:5]).all()

    def test_hilo_values_are_numeric(self, sample_df):
        """Test that HILO values are numeric."""
        result = _hilo(sample_df)
        hilo_col = result.get_column("HILO_13_21").to_numpy()

        non_null = ~np.isnan(hilo_col)
        assert non_null.sum() > 50

    def test_with_null_values(self):
        """Handles null values gracefully."""
        df = pl.DataFrame(
            {
                "high": [None] + [110.0] * 39,
                "low": [None] + [90.0] * 39,
                "close": [None] + [100.0] * 39,
            }
        )
        result = _hilo(df)
        assert result.height == 40

    def test_with_zeros(self):
        """Handles zero values."""
        df = pl.DataFrame(
            {
                "high": [0.0] * 5 + [110.0] * 35,
                "low": [0.0] * 5 + [90.0] * 35,
                "close": [0.0] * 5 + [100.0] * 35,
            }
        )
        result = _hilo(df)
        assert result.height == 40

    def test_lazy_execution(self, sample_df):
        """Works with LazyFrame."""
        result = sample_df.lazy().select(hilo("high", "low", "close")).collect()
        unnested = result.unnest(result.columns[0])
        assert "HILO_13_21" in unnested.columns


def _branches(frame: pl.DataFrame, **kwargs) -> list[str]:
    """Name each row's decision: above the highs, below the lows, or unchanged."""
    _, long, short = (column.to_numpy() for column in _hilo(frame, **kwargs).iter_columns())
    return [
        "none" if no_long and no_short else "below" if no_long else "above" if no_short else "same"
        for no_long, no_short in zip(np.isnan(long), np.isnan(short), strict=True)
    ]


WEIGHTS = {
    "sma": lambda length: np.ones(length, dtype=int),
    "wma": lambda length: np.arange(1, length + 1),
    "linreg": lambda length: 6 * np.arange(length) - 2 * (length - 2),
    "trima": lambda length: np.convolve(np.ones(length // 2 + 1, dtype=int), np.ones(length // 2 + 1, dtype=int)),
}


def _exact_branches(cents: pl.DataFrame, mode: str, high_length: int = 13, low_length: int = 21) -> list[str]:
    """Decide every row with whole numbers: compare close * total weight with the weighted sum."""
    close = cents["close"].to_numpy()

    def signs(column: str, length: int) -> list[int]:
        weights = WEIGHTS[mode](length)
        sums = np.convolve(cents[column].to_numpy(), weights[::-1], mode="valid")
        return [0] * length + np.sign(close[length:] * weights.sum() - sums[:-1]).tolist()

    branches = []
    has_line = False
    for row, (above, below) in enumerate(zip(signs("high", high_length), signs("low", low_length), strict=True)):
        branch = "above" if above > 0 else "below" if below < 0 else "same"
        # The low average can still be missing on the row that chooses it.
        has_line = has_line if branch == "same" else branch == "below" or row >= low_length - 1
        branches.append(branch if has_line else "none")
    return branches


def _quiet_cents(level: int) -> pl.DataFrame:
    """Return whole cents that mostly stand still, so a close often equals its average."""
    random = np.random.default_rng(level)
    close = level + random.choice([-1, 0, 1], 3000, p=[0.03, 0.94, 0.03]).cumsum()
    return pl.DataFrame({"high": close + (close % 7 == 0), "low": close - (close % 5 == 0), "close": close})


def _in_units(cents: pl.DataFrame, dtype: pl.DataType = pl.Float64) -> pl.DataFrame:
    return cents.select((pl.all() / 100).cast(dtype))


ROUTES = [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not Imports["talib"], reason="requires actual TA-Lib")),
]


@pytest.mark.parametrize("use_talib", ROUTES)
@pytest.mark.parametrize("mode", WEIGHTS)
@pytest.mark.parametrize("level", [500, 10_000, 10_000_000])
def test_rounding_never_chooses_the_side(level, mode, use_talib):
    """At 10,000 cents the native linreg already chose right by chance, that case is a control."""
    cents = _quiet_cents(level)
    expected = _exact_branches(cents, mode)
    assert {"above", "below", "same"} <= set(expected)
    assert _branches(_in_units(cents), mamode=mode, talib=use_talib) == expected


@pytest.mark.parametrize("use_talib", ROUTES)
def test_single_precision_prices_tie_within_their_storage(use_talib):
    cents = _quiet_cents(10_000)
    expected = _exact_branches(cents, "sma")
    assert _branches(_in_units(cents, pl.Float32), talib=use_talib) == expected


@pytest.mark.parametrize("use_talib", ROUTES)
@pytest.mark.parametrize("mode", ["sma", "wma", "trima"])
def test_older_history_never_chooses_the_side(mode, use_talib):
    """Only sma and trima of TA-Lib went wrong here, the other cases are controls."""
    history = 10_000_000 + np.arange(5000) % 10
    close = np.concatenate([history, np.full(27, 10_000_000)])
    cents = pl.DataFrame({"high": close, "low": close, "close": close})
    expected = _exact_branches(cents, mode)
    assert expected[-6:] == ["same"] * 6
    assert _branches(_in_units(cents), mamode=mode, talib=use_talib) == expected


@pytest.mark.parametrize("use_talib", ROUTES)
def test_a_recursive_average_ties_up_to_rounding(use_talib):
    frame = pl.DataFrame({name: [100.1] * 80 for name in ("high", "low", "close")})
    nudged = frame.with_columns(close=pl.lit(100.1 * (1 + 4e-16)))
    assert nudged["close"][0] != 100.1
    assert set(_branches(nudged, mamode="ema", talib=use_talib)[21:]) == {"none"}


@pytest.mark.parametrize("use_talib", ROUTES)
@pytest.mark.parametrize(("odd_price", "side"), [(9_999_999, "above"), (10_000_001, "below")])
def test_control_a_real_small_difference_still_switches_the_side(odd_price, side, use_talib):
    close = np.full(400, 10_000_000)
    close[300] = odd_price
    cents = pl.DataFrame({"high": close, "low": close, "close": close})
    # One cent in 200 candles moves the average by 5e-10 of the price.
    branches = _branches(_in_units(cents), high_length=200, low_length=200, talib=use_talib)
    assert branches[302:] == [side] * 98


@pytest.mark.parametrize("use_talib", ROUTES)
def test_control_infinite_prices_are_compared_as_before(use_talib):
    random = np.random.default_rng(12)
    close = 100 + random.normal(0, 1, 120).cumsum()
    frame = pl.DataFrame({"high": close + 1, "low": close - 1, "close": close})
    close[40], close[60] = np.inf, -np.inf
    frame = frame.with_columns(close=pl.Series(close))
    for column, row in (("high", 80), ("low", 100)):
        values = frame[column].to_numpy().copy()
        values[row] = np.inf
        frame = frame.with_columns(pl.Series(column, values))
    highs = frame.select(ti.sma("high", 13, talib=use_talib)).to_series().cast(pl.Float64).fill_null(np.nan)
    lows = frame.select(ti.sma("low", 21, talib=use_talib)).to_series().cast(pl.Float64).fill_null(np.nan)
    line = [np.nan]
    for row in range(1, len(frame)):
        above, below = close[row] > highs[row - 1], close[row] < lows[row - 1]
        line.append(lows[row] if above else highs[row] if below else line[-1])
    actual = _hilo(frame, talib=use_talib)["HILO_13_21"].to_numpy()
    np.testing.assert_array_equal(actual, line)


def test_an_empty_frame_writes_no_row():
    """Compiled code doesn't check bounds, so the plain Python function has to show the write."""
    from importlib import import_module

    kernel = import_module("polars_ti.overlap.hilo").nb_hilo.py_func
    assert [len(values) for values in kernel(*[np.empty(0)] * 5, 1e-12)] == [0, 0, 0]
    assert _hilo(pl.DataFrame(schema=dict.fromkeys(("high", "low", "close"), pl.Float64))).height == 0
