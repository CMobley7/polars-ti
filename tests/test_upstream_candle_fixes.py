"""Threshold arithmetic examples classified independently by installed C TA-Lib."""

import numpy as np
import polars as pl
import pytest

import polars_ti as ti


@pytest.mark.parametrize(
    "name,opening,high,low,close,classification",
    [
        (
            "cdl_longleggeddoji",
            [0.0] * 11,
            [0.35, 0.79, 2.42, 1.79, 0.37, 1.36, 1.49, 0.56, 2.23, 0.43, 5.1179],
            [0.0] * 10 + [-5.0],
            [0.0] * 10 + [0.1179],
            100,
        ),
        (
            "cdl_shortline",
            [0.0] * 11,
            [
                3.48,
                1.01,
                3.38,
                1.9700000000000002,
                2.21,
                2.85,
                3.28,
                2.8600000000000003,
                2.34,
                2.66,
                0.6514999999999999,
            ],
            [0.0] * 11,
            [1.33, 0.91, 1.82, 0.6, 1.52, 1.81, 0.84, 1.84, 1.81, 0.53, 0.0],
            0,
        ),
        (
            "cdl_doji",
            [0.0] * 11,
            [1.76, 1.03, 1.82, 1.08, 1.24, 2.68, 0.76, 1.91, 0.34, 2.51, 1.1513],
            [0.0] * 10 + [-1.0],
            [0.0] * 10 + [0.15130000000000002],
            100,
        ),
    ],
)
def test_candle_exact_threshold(
    name: str, opening: list[float], high: list[float], low: list[float], close: list[float], classification: int
) -> None:
    frame = pl.DataFrame({"open": opening, "high": high, "low": low, "close": close})
    actual = frame.select(getattr(ti, name)("open", "high", "low", "close", talib=False)).to_numpy()[:, 0]
    assert actual[-1] == classification
    talib = pytest.importorskip("talib")
    expected = getattr(talib, name.replace("_", "").upper())(*map(np.asarray, (opening, high, low, close)))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), None])
@pytest.mark.parametrize("column", ["open", "high", "low", "close"])
def test_doji_current_candle_must_be_finite(bad: float | None, column: str) -> None:
    frame = pl.DataFrame({"open": [1.0] * 12, "high": [2.0] * 12, "low": [0.0] * 12, "close": [1.0] * 12}).with_columns(
        pl.when(pl.int_range(pl.len()) == 11).then(pl.lit(bad)).otherwise(pl.col(column)).alias(column)
    )
    assert frame.select(ti.cdl_doji("open", "high", "low", "close", talib=False)).to_series()[-1] == 0


def test_doji_uses_signed_range_and_custom_threshold() -> None:
    frame = pl.DataFrame({"open": [0.0] * 5, "high": [0.0] * 5, "low": [1.0] * 5, "close": [0.05] * 5})
    assert (
        frame.select(ti.cdl_doji("open", "high", "low", "close", length=2, factor=20.0, scalar=7.0, talib=False))
        .to_series()
        .to_list()
        == [0] * 5
    )


def test_doji_boolean_nullable_warmup_and_empty_schema() -> None:
    frame = pl.DataFrame({name: [1.0] * 4 for name in ("open", "high", "low", "close")})
    expression = ti.cdl_doji("open", "high", "low", "close", length=2, talib=False, asint=False)
    assert frame.select(expression).to_series().to_list() == [None, None, True, True]
    assert frame.head(0).lazy().select(expression).collect().schema == {"CDL_DOJI_2_0.1": pl.Boolean}
