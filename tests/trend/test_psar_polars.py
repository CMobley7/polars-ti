# -*- coding: utf-8 -*-
"""Unit tests for polars_ti/trend/psar.py Polars implementation.

Pins the classic 9258bf6 PSAR fixes:
  * the reversal test uses the GUARDED SAR (after clamping), not the raw
    projection;
  * the guard spans the prior TWO bars' high/low;
  * long/short are reclassified from the combined SAR using close
    (SAR < close -> long, SAR >= close -> short), matching TA-Lib.

TA-Lib's SAR is a single series, so the per-bar combined SAR line
(PSARl where long, else PSARs) is validated against talib.SAR.
"""

import numpy as np
import polars as pl
import pytest

import polars_ti as ti  # noqa: F401 — registers the 'ti' accessor
from polars_ti.trend.psar import psar


def _combined(df: pl.DataFrame) -> np.ndarray:
    out = df.select(psar("high", "low", "close")).unnest("PSAR_0.02_0.2")
    psl = out["PSARl_0.02_0.2"].to_numpy()
    pss = out["PSARs_0.02_0.2"].to_numpy()
    return np.where(~np.isnan(psl), psl, pss), psl, pss


def test_returns_struct_columns():
    df = pl.read_csv("data/SPY_D.csv", try_parse_dates=True).head(200)
    out = df.select(psar("high", "low", "close")).unnest("PSAR_0.02_0.2")
    assert set(out.columns) == {
        "PSARl_0.02_0.2",
        "PSARs_0.02_0.2",
        "PSARaf_0.02_0.2",
        "PSARr_0.02_0.2",
    }


def test_combined_sar_matches_talib():
    """Without a close seed the native stop matches C across the full mask."""
    talib = pytest.importorskip("talib")
    df = pl.read_csv("data/SPY_D.csv", try_parse_dates=True).head(1500)
    high, low = df["high"].to_numpy().astype(float), df["low"].to_numpy().astype(float)
    result = df.select(psar("high", "low")).to_series().struct.unnest().to_numpy()
    combined = np.where(np.isnan(result[:, 0]), result[:, 1], result[:, 0])
    np.testing.assert_allclose(combined, talib.SAR(high, low, acceleration=0.02, maximum=0.2), rtol=0, atol=1e-9)


@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_explicit_close_seeds_initial_stop(offset):
    """A close seed is published before the first AF projection."""
    frame = pl.DataFrame({"high": [3.0, 4.0, 5.0, 6.0], "low": [1.0, 2.0, 3.0, 4.0], "close": [1.5, 3.0, 4.0, 5.0]})
    result = frame.select(psar("high", "low", "close", offset=offset)).to_series().struct.unnest()
    np.testing.assert_allclose(
        result["PSARl_0.02_0.2"].to_numpy(), pl.Series([None, 1.5, 1.55, 1.688]).shift(offset).to_numpy()
    )
    assert np.isnan(result["PSARs_0.02_0.2"].to_numpy()).all()


def test_long_short_close_reclassification():
    """No bar is classified as both long and short, and the split follows close:
    long where combined SAR < close, short where SAR >= close (classic 9258bf6)."""
    df = pl.read_csv("data/SPY_D.csv", try_parse_dates=True).head(1500)
    comb, psl, pss = _combined(df)
    close = df["close"].to_numpy().astype(float)
    both = (~np.isnan(psl)) & (~np.isnan(pss))
    assert int(both.sum()) == 0
    # Where long is set, SAR < close; where short is set, SAR >= close.
    long_mask = ~np.isnan(psl)
    short_mask = ~np.isnan(pss)
    assert np.all(psl[long_mask] < close[long_mask])
    assert np.all(pss[short_mask] >= close[short_mask])


def test_af_parameter_is_honored():
    """`psar(af=...)` must change output when af0 is left at its default.

    Regression for the dead-`af` bug: with a truthy `af0` default the `af`
    step could never take effect, so `psar(af=0.1)` == `psar()`.
    """
    df = pl.read_csv("data/SPY_D.csv", try_parse_dates=True).head(500)
    default = df.select(psar("high", "low", "close"))
    stepped = df.select(psar("high", "low", "close", af=0.1))
    assert not default.equals(stepped)
    # af feeds the column-name props (af0 precedence: af0 else af else 0.02).
    assert stepped.columns[0] == "PSAR_0.1_0.2"


def test_default_output_and_column_name_unchanged():
    """Default psar() keeps its column name and af0=0.02 semantics."""
    df = pl.read_csv("data/SPY_D.csv", try_parse_dates=True).head(500)
    default = df.select(psar("high", "low", "close"))
    assert default.columns[0] == "PSAR_0.02_0.2"
    # af0=0.02 explicitly must equal the default (None -> af -> 0.02).
    explicit = df.select(psar("high", "low", "close", af0=0.02))
    assert default.equals(explicit)
