"""State-machine regressions using independent TA-Lib and band recurrences."""

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.overlap.supertrend import nb_supertrend_bands


@pytest.mark.parametrize(
    "high,low,stops,acceleration,reversals",
    [
        ([3.0, 4.0, 5.0], [1.0, 2.0, 3.0], [np.nan, 1.0, 1.06], [0.02, 0.02, 0.04], [0, 0, 0]),
        ([5.0, 4.0, 3.0], [3.0, 2.0, 1.0], [np.nan, 5.0, 4.94], [0.02, 0.02, 0.04], [0, 0, 0]),
        ([3.0, 4.0, 5.0, 6.0], [1.0, 1.0, 2.0, 2.0], [np.nan, 4.0, 1.0, 1.0], [0.02, 0.02, 0.02, 0.04], [0, 1, 1, 0]),
    ],
)
@pytest.mark.parametrize("talib", [False, True])
def test_psar_seed_touch_and_metadata(
    high: list[float],
    low: list[float],
    stops: list[float],
    acceleration: list[float],
    reversals: list[int],
    talib: bool,
) -> None:
    result = (
        pl.DataFrame({"high": high, "low": low})
        .select(ti.psar("high", "low", talib=talib))
        .to_series()
        .struct.unnest()
        .to_numpy()
    )
    np.testing.assert_allclose(np.where(np.isfinite(result[:, 0]), result[:, 0], result[:, 1]), stops)
    np.testing.assert_allclose(result[:, 2], acceleration)
    np.testing.assert_array_equal(result[:, 3], reversals)


@pytest.mark.parametrize("step", [0.02, 0.1])
@pytest.mark.parametrize("backend", [False, True])
def test_psar_explicit_initial_and_step(step: float, backend: bool) -> None:
    talib = pytest.importorskip("talib")
    high, low = np.arange(10.0) + 3, np.arange(10.0) + 1
    expected = talib.SAREXT(
        high,
        low,
        accelerationinitlong=0.01,
        accelerationlong=step,
        accelerationmaxlong=0.2,
        accelerationinitshort=0.01,
        accelerationshort=step,
        accelerationmaxshort=0.2,
    )
    actual = (
        pl.DataFrame({"high": high, "low": low})
        .select(ti.psar("high", "low", af0=0.01, af=step, talib=backend))
        .to_series()
        .struct.unnest()
        .to_numpy()
    )
    np.testing.assert_allclose(np.where(np.isfinite(actual[:, 0]), actual[:, 0], actual[:, 1]), expected)


def test_supertrend_both_band_ratchets() -> None:
    rng = np.random.default_rng(900)
    close = 10 + rng.normal(size=200).cumsum()
    lower, upper = close - rng.uniform(0.1, 3, len(close)), close + rng.uniform(0.1, 3, len(close))
    final_lower, final_upper = lower.copy(), upper.copy()
    direction = np.ones(len(close))
    line = np.full(len(close), np.nan)
    for index in range(1, len(close)):
        if close[index] > final_upper[index - 1]:
            direction[index] = 1
        elif close[index] < final_lower[index - 1]:
            direction[index] = -1
        else:
            direction[index] = direction[index - 1]
        if lower[index] <= final_lower[index - 1] and close[index - 1] >= final_lower[index - 1]:
            final_lower[index] = final_lower[index - 1]
        if upper[index] >= final_upper[index - 1] and close[index - 1] <= final_upper[index - 1]:
            final_upper[index] = final_upper[index - 1]
        line[index] = final_lower[index] if direction[index] > 0 else final_upper[index]
    actual = nb_supertrend_bands(close, lower, upper, 7)
    for result, expected in zip(
        actual,
        (line, direction, np.where(direction > 0, line, np.nan), np.where(direction < 0, line, np.nan)),
        strict=True,
    ):
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("offset", [-2, 0, 2])
@pytest.mark.parametrize("backend", [False, True])
def test_supertrend_same_atr_and_band_order_as_c(offset: int, backend: bool) -> None:
    talib = pytest.importorskip("talib")
    if not hasattr(talib, "SUPERTREND"):
        pytest.skip("requires C SUPERTREND")
    rng = np.random.default_rng(990)
    close = 100 + rng.normal(size=500).cumsum()
    high, low = close + rng.uniform(0.1, 3.0, len(close)), close - rng.uniform(0.1, 3.0, len(close))
    line, direction = talib.SUPERTREND(high, low, close, timeperiod=7, multiplier=1.0)
    direction = np.where(np.isfinite(line), direction, np.nan)
    frame = pl.DataFrame({"high": high, "low": low, "close": close})
    result = (
        frame.lazy()
        .select(ti.supertrend("high", "low", "close", multiplier=1.0, talib=backend, offset=offset))
        .collect()
        .to_series()
        .struct.unnest()
    )
    expected = (line, direction, np.where(direction > 0, line, np.nan), np.where(direction < 0, line, np.nan))
    for actual, reference in zip(result.iter_columns(), expected, strict=True):
        np.testing.assert_allclose(actual.to_numpy(), pl.Series(reference).shift(offset).to_numpy(), atol=1e-10)


def test_psar_rounding_at_touch_never_mixes_backends() -> None:
    high = [3.8440629494880127, 20.94048814898266, 21.94048814898266]
    low = [2.8440629494880127, 3.8440629494880127, 3.205991453477906]
    frame = pl.DataFrame({"high": high, "low": low})
    long, short, acceleration, reversal = (
        frame.select(ti.psar("high", "low", talib=True)).to_series().struct.unnest().row(2)
    )
    # C builds may use a fused projection one ULP below the touch. Either
    # projection is coherent only when the stop, direction and AF agree.
    if reversal:
        assert np.isnan(long) and short == high[2] and acceleration == 0.02
    else:
        assert long < low[2] and np.isnan(short) and acceleration == 0.04


@pytest.mark.parametrize("column", ["high", "low", "close"])
@pytest.mark.parametrize("missing", [None, np.nan])
@pytest.mark.parametrize("backend", [False, True])
def test_supertrend_atr_starts_after_joint_hlc_prefix(column: str, missing: float | None, backend: bool) -> None:
    close = 50 + np.sin(np.arange(80) / 5)
    frame = pl.DataFrame({"high": close + 1, "low": close - 2, "close": close})
    padded = frame.with_columns(
        pl.when(pl.int_range(pl.len()) < 17).then(pl.lit(missing)).otherwise(pl.col(column)).alias(column)
    )
    expression = ti.supertrend("high", "low", "close", talib=backend)
    expected = frame.slice(17).select(expression).to_series().struct.unnest().to_numpy()
    result = padded.lazy().select(expression).collect().to_series().struct.unnest().to_numpy()
    assert np.isnan(result[:17]).all()
    np.testing.assert_allclose(result[17:], expected, rtol=0, atol=1e-12)
