# -*- coding: utf-8 -*-
"""Regression tests locking the Stage-3 audit fixes.

Each test guards a specific, previously-verified defect. Where a fix restores a
parameter's effect on the default TA-Lib path, the test asserts the parameter now
changes the output (it did NOT before the fix).
"""

import numpy as np
import polars as pl
import pytest

from polars_ti.maps import Imports

requires_talib = pytest.mark.skipif(not Imports["talib"], reason="requires TA-Lib")


def _ohlcv(n: int = 300) -> pl.DataFrame:
    """Deterministic synthetic OHLCV (no RNG state leakage)."""
    t = np.arange(n, dtype=float)
    close = 100 + 10 * np.sin(t / 13.0) + 0.02 * t + 2 * np.sin(t / 2.7) * np.cos(t / 5.1)
    open_ = close + np.sin(t / 3.3)
    high = np.maximum(open_, close) + np.abs(np.sin(t / 1.9)) + 0.5
    low = np.minimum(open_, close) - np.abs(np.cos(t / 2.3)) - 0.5
    vol = 1_000_000 + 50_000 * np.abs(np.sin(t / 7.0)) + 100 * t
    return pl.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol})


def _trix_line(df, **kw):
    from polars_ti.momentum.trix import trix

    length = kw.get("length", 18)
    signal = kw.get("signal", 9)
    return df.select(trix("close", **kw).alias("t")).unnest("t")[f"TRIX_{length}_{signal}"].to_numpy()


# --- H1: trix/trixh honor scalar & drift on the default TA-Lib path -----------
@requires_talib
def test_trix_talib_honors_scalar():
    df = _ohlcv()
    a = _trix_line(df, length=18, signal=9, scalar=100.0, talib=True)
    b = _trix_line(df, length=18, signal=9, scalar=50.0, talib=True)
    assert np.nanmax(np.abs(a - b)) > 1e-6  # scalar had NO effect before the fix


@requires_talib
def test_trix_talib_honors_drift():
    df = _ohlcv()
    a = _trix_line(df, length=18, signal=9, drift=1, talib=True)
    c = _trix_line(df, length=18, signal=9, drift=3, talib=True)
    assert np.nanmax(np.abs(a - c)) > 1e-6


@requires_talib
def test_trix_talib_default_matches_raw_talib():
    """Default (scalar=100, drift=1) must still equal talib.TRIX exactly."""
    import talib

    df = _ohlcv()
    got = _trix_line(df, length=18, signal=9, talib=True)
    ref = talib.TRIX(df["close"].to_numpy().astype(float), timeperiod=18)
    assert np.nanmax(np.abs(got - ref)) == 0.0


@requires_talib
def test_trixh_talib_honors_scalar():
    from polars_ti.momentum.trixh import trixh

    df = _ohlcv()
    a = df.select(trixh("close", length=18, signal=9, scalar=100.0, talib=True))["TRIX_18_9"].to_numpy()
    b = df.select(trixh("close", length=18, signal=9, scalar=50.0, talib=True))["TRIX_18_9"].to_numpy()
    assert np.nanmax(np.abs(a - b)) > 1e-6


# --- M1: roc/cmo/ppo honor scalar on the default TA-Lib path ------------------
@requires_talib
def test_roc_talib_honors_scalar():
    from polars_ti.momentum.roc import roc

    df = _ohlcv()
    a = df.select(roc("close", length=10, scalar=100.0, talib=True)).to_series().to_numpy()
    b = df.select(roc("close", length=10, scalar=50.0, talib=True)).to_series().to_numpy()
    assert np.nanmax(np.abs(a - b)) > 1e-6


@requires_talib
def test_cmo_talib_honors_scalar():
    from polars_ti.momentum.cmo import cmo

    df = _ohlcv()
    a = df.select(cmo("close", length=14, scalar=100.0, talib=True)).to_series().to_numpy()
    b = df.select(cmo("close", length=14, scalar=50.0, talib=True)).to_series().to_numpy()
    assert np.nanmax(np.abs(a - b)) > 1e-6


@requires_talib
def test_ppo_talib_honors_scalar():
    from polars_ti.momentum.ppo import ppo

    df = _ohlcv()
    a = df.select(ppo("close", scalar=100.0, talib=True)).to_series().to_numpy()
    b = df.select(ppo("close", scalar=50.0, talib=True)).to_series().to_numpy()
    assert np.nanmax(np.abs(a - b)) > 1e-6


# --- H2: trama mamode restored ------------------------------------------------
def test_trama_mamode_changes_output_and_does_not_raise():
    from polars_ti.trend.trama import trama

    df = _ohlcv()
    sma = df.select(trama("close", length=10, mamode="sma"))["TRAMA_10"].to_numpy()
    ema = df.select(trama("close", length=10, mamode="ema"))["TRAMA_10"].to_numpy()
    assert np.nanmax(np.abs(sma - ema)) > 1e-9  # mamode now has an effect


def test_trama_default_is_sma():
    from polars_ti.trend.trama import trama

    df = _ohlcv()
    default = df.select(trama("close", length=10))["TRAMA_10"].to_numpy()
    sma = df.select(trama("close", length=10, mamode="sma"))["TRAMA_10"].to_numpy()
    assert np.nanmax(np.abs(default - sma)) == 0.0


# --- H3: nb_non_zero_range guards isolated flat bars element-wise --------------
def test_nb_non_zero_range_element_wise_flat_bar():
    from polars_ti.utils._core import nb_non_zero_range

    x = np.array([10.0, 10.0, 10.0])
    y = np.array([9.0, 10.0, 8.0])  # middle bar is flat (diff == 0)
    out = nb_non_zero_range(x, y)
    eps = np.finfo(np.float64).eps
    assert out[0] == 1.0 and out[2] == 2.0  # non-flat bars unchanged
    assert 0.0 < out[1] <= eps  # the isolated flat bar is now epsilon, not 0


# --- M2: psar does not perform out-of-bounds access for n < 2 -----------------
@pytest.mark.parametrize("n", [0, 1])
def test_psar_short_input_no_crash(n):
    from polars_ti.trend.psar import psar

    df = _ohlcv(50).head(n)
    result = df.select(psar("high", "low", "close"))
    assert result.height == n


# --- M6: vfi nulls a zero denominator instead of a huge finite spike ----------
def test_vfi_zero_volume_yields_null_not_spike():
    from polars_ti.volume.vfi import vfi

    df = _ohlcv(30).with_columns(pl.lit(0.0).alias("volume"))  # all-zero volume
    out = df.select(vfi("close", "volume", length=5)).to_series()
    finite = out.drop_nulls().to_numpy()
    finite = finite[~np.isnan(finite)]
    # No astronomically large finite spike from dividing by ~eps.
    assert finite.size == 0 or np.max(np.abs(finite)) < 1e6


# --- L1: stderr clamps ddof >= length instead of returning all-NaN ------------
def test_stderr_ddof_ge_length_clamped():
    from polars_ti.statistics.stderr import stderr

    df = _ohlcv(30)
    out = df.select(stderr("close", length=5, ddof=5)).to_series().to_numpy()
    assert np.isfinite(out).any()  # was entirely NaN before the clamp


# --- M4: cdl_z full=True differs from the rolling default ---------------------
def test_cdl_z_full_differs_from_rolling():
    from polars_ti.candles.cdl_z import cdl_z

    df = _ohlcv(120)
    rolling = df.select(cdl_z("open", "high", "low", "close", length=30, full=False))
    full = df.select(cdl_z("open", "high", "low", "close", length=30, full=True))
    a = rolling["close_Z_30_1"].to_numpy()
    b = full["close_Z_30_1"].to_numpy()
    assert np.nanmax(np.abs(a - b)) > 1e-6


# --- M7: signed_series honors its initial argument ----------------------------
def test_signed_series_uses_initial():
    from polars_ti.utils._core import signed_series

    s = pl.Series("x", [3.0, 2.0, 2.0, 1.0, 1.0, 5.0, 6.0, 6.0, 7.0, 5.0])
    out = signed_series(s, initial=99, lag=1)
    assert out[0] == 99  # first element was always None/NaN before the fix


# --- F12 (Stage-4 crash sweep): kama OOB write / SIGABRT on short input -------
def test_kama_short_frame_no_crash():
    """kama on a frame shorter than length must return all-NaN, not corrupt the
    heap (nb_kama wrote result[length-1] out of bounds -> free(): invalid next
    size / SIGABRT)."""
    from polars_ti.overlap.kama import kama

    df = pl.DataFrame({"close": [100.0, 101.0, 102.0]})  # n=3 < default length 10
    out = df.select(kama("close", talib=False)).to_series().to_numpy()
    assert out.shape[0] == 3
    assert bool(np.all(np.isnan(out)))


# --- Stage-4 r3: pvr row 0 is deterministic category 1 (was null) ------------
def test_pvr_first_row_is_category_one():
    """pvr's first bar must be category 1 (baseline .diff().fillna(0)), not null."""
    from polars_ti.volume.pvr import pvr

    df = pl.DataFrame({"close": [100.0, 100.5, 101.0, 100.0, 101.5], "volume": [500.0, 600, 400, 300, 700]})
    out = df.select(pvr("close", "volume")).to_series().to_numpy()
    assert out[0] == 1.0


# --- Stage-4 r4: kvo interior flat bar must not poison the TA-Lib EMA --------
def test_kvo_flat_bar_does_not_truncate_series():
    """An unchanged hlc3 bar (diff==0) must map to 0.0, not null. A null flows
    into the default TA-Lib EMA and NaN-poisons the entire tail (df.ti.kvo()
    collapsed to ~50 valid values on real data). Row 0 (null diff) stays null."""
    from polars_ti.volume.kvo import kvo

    t = np.arange(200.0)
    c = 100 + np.sin(t / 9) + 0.05 * t
    h, low = c + 1, c - 1
    for col in (c, h, low):
        col[120] = col[119]  # flat hlc3 bar mid-series
    df = pl.DataFrame({"high": h, "low": low, "close": c, "volume": 1e6 + 50 * t})
    arr = df.select(kvo("high", "low", "close", "volume")).to_series(0).to_numpy()
    valid = ~np.isnan(arr)
    assert int(np.max(np.where(valid)[0])) >= 190  # not truncated at the flat bar


# --- ddof: stdev/variance default is ddof=0 (population, TA-Lib convention) ----
@requires_talib
def test_stdev_variance_default_ddof_is_population():
    """Default stdev/variance now use ddof=0 (population) matching talib.STDDEV/VAR,
    not pandas-ta's inherited ddof=1. Callers can still pass ddof=1."""
    import talib as _talib

    from polars_ti.statistics.stdev import stdev
    from polars_ti.statistics.variance import variance

    c = 100 + np.sin(np.arange(200.0) / 7) + 0.05 * np.arange(200.0)
    df = pl.DataFrame({"close": c})
    ns = df.select(stdev("close", length=30, talib=False)).to_series().to_numpy()
    nv = df.select(variance("close", length=30, talib=False)).to_series().to_numpy()
    assert np.nanmax(np.abs(ns - _talib.STDDEV(c, 30))[40:]) < 1e-9
    assert np.nanmax(np.abs(nv - _talib.VAR(c, 30))[40:]) < 1e-8
    # ddof=1 still available and differs
    ns1 = df.select(stdev("close", length=30, ddof=1, talib=False)).to_series().to_numpy()
    assert np.nanmax(np.abs(ns - ns1)[40:]) > 1e-6


# --- API consistency: aroon exposes talib and routes to talib.AROON -----------
@requires_talib
def test_aroon_talib_routes_and_native_matches():
    import talib as _talib

    from polars_ti.trend.aroon import aroon

    c = 100 + np.cumsum(np.sin(np.arange(300.0) / 5))
    hi = c + 1.0
    lo = c - 1.0
    df = pl.DataFrame({"high": hi, "low": lo})
    tt = df.select(aroon("high", "low", length=14, talib=True).alias("a")).unnest("a")
    nn = df.select(aroon("high", "low", length=14, talib=False).alias("a")).unnest("a")
    d, u = _talib.AROON(hi, lo, 14)
    assert np.nanmax(np.abs(tt["AROOND"].to_numpy() - d)[20:]) < 1e-9  # routes to talib
    assert np.nanmax(np.abs(nn["AROOND"].to_numpy() - d)[20:]) < 1e-9  # native matches too


# --- perf: trix/natr route to the dedicated talib fn (fast path) at defaults ---
@requires_talib
def test_trix_natr_route_to_dedicated_talib_fn():
    import talib as _talib

    from polars_ti.momentum.trix import trix
    from polars_ti.volatility.natr import natr

    df = _ohlcv(400)
    c = df["close"].to_numpy()
    tx = df.select(trix("close", length=30, signal=9, talib=True).alias("t")).unnest("t")["TRIX_30_9"].to_numpy()
    assert np.nanmax(np.abs(tx - _talib.TRIX(c, 30))[80:]) == 0.0  # dedicated talib.TRIX
    # non-default scalar falls back to composition and is honored
    tx50 = df.select(trix("close", length=30, scalar=50.0, talib=True).alias("t")).unnest("t")["TRIX_30_9"].to_numpy()
    assert abs(np.nanmedian(tx50[100:] / tx[100:]) - 0.5) < 1e-6
    h, lo = df["high"].to_numpy(), df["low"].to_numpy()
    nt = df.select(natr("high", "low", "close", length=14, talib=True)).to_series().to_numpy()
    assert np.nanmax(np.abs(nt - _talib.NATR(h, lo, c, 14))[40:]) == 0.0  # dedicated talib.NATR


# --- psar routes its SAR line to talib.SAR without an all-null PSARaf ----------
@requires_talib
def test_psar_talib_routes_compatible_sar_and_keeps_native_metadata(monkeypatch):
    import talib

    from polars_ti.trend.psar import psar

    df = _ohlcv(400)
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    oracle = talib.SAR(high, low, acceleration=0.02, maximum=0.2)
    calls = []
    original = talib.SAR

    def recording_sar(high, low, *, acceleration, maximum):
        calls.append((acceleration, maximum))
        return original(high, low, acceleration=acceleration, maximum=maximum)

    monkeypatch.setattr(talib, "SAR", recording_sar)
    result = df.select(psar("high", "low", talib=True)).to_series().struct.unnest().to_numpy()
    combined = np.where(np.isnan(result[:, 0]), result[:, 1], result[:, 0])
    np.testing.assert_array_equal(combined, oracle)
    native = df.select(psar("high", "low", talib=False)).to_series().struct.unnest().to_numpy()
    np.testing.assert_array_equal(result[:, 2:], native[:, 2:])
    for options in ({"close": "close"}, {"af0": 0.01, "af": 0.1}):
        np.testing.assert_array_equal(
            df.select(psar("high", "low", talib=True, **options)).to_series().struct.unnest().to_numpy(),
            df.select(psar("high", "low", talib=False, **options)).to_series().struct.unnest().to_numpy(),
        )
    assert calls == [(0.02, 0.2)]


# --- honor-params: atr/natr/adx/adxr/stdev/variance honor their param on talib -
@requires_talib
def test_talib_path_honors_params():
    import talib as _talib

    import polars_ti as ti

    df = _ohlcv(500)
    # atr/natr honor mamode (talib path falls back to native for non-rma)
    a_rma = df.select(ti.atr("high", "low", "close", mamode="rma", talib=True)).to_series().to_numpy()
    a_sma = df.select(ti.atr("high", "low", "close", mamode="sma", talib=True)).to_series().to_numpy()
    assert np.nanmax(np.abs(a_rma - a_sma)[40:]) > 1e-6
    # stdev/variance honor ddof on the talib path
    s0 = df.select(ti.stdev("close", length=14, ddof=0, talib=True)).to_series().to_numpy()
    s1 = df.select(ti.stdev("close", length=14, ddof=1, talib=True)).to_series().to_numpy()
    assert np.nanmax(np.abs(s0 - s1)[40:]) > 1e-6
    # adx/adxr honor scalar on the talib path (linear rescale; exact 2x)
    a1 = df.select(ti.adx("high", "low", "close", scalar=100.0, talib=True).alias("a")).unnest("a")
    a2 = df.select(ti.adx("high", "low", "close", scalar=50.0, talib=True).alias("a")).unnest("a")
    ac = [c for c in a1.columns if c.startswith("ADX_")][0]
    assert abs(np.nanmedian((a1[ac].to_numpy() / a2[ac].to_numpy())[60:]) - 2.0) < 1e-6


def test_cksp_atrts_talib_equals_native_after_honoring_mamode():
    import polars_ti as ti

    df = _ohlcv(500)
    for fn, args in [(ti.cksp, ("high", "low", "close")), (ti.atrts, ("high", "low", "close"))]:
        t = df.select(fn(*args, talib=True).alias("x")).to_series(0)
        n = df.select(fn(*args, talib=False).alias("x")).to_series(0)
        tt = t.struct.unnest() if t.dtype == pl.Struct else pl.DataFrame({"x": t})
        nn = n.struct.unnest() if n.dtype == pl.Struct else pl.DataFrame({"x": n})
        c0 = tt.columns[0]
        assert np.nanmax(np.abs(tt[c0].to_numpy() - nn[c0].to_numpy())[40:]) < 1e-9


# --- honor-params (round 2): dx/bbands/ema/t3/tema/rsi honor their param on talib
def _first_col(expr, df):
    s = df.select(expr.alias("x")).to_series(0)
    if s.dtype == pl.Struct:
        u = s.struct.unnest()
        return u[u.columns[0]].to_numpy()
    return s.to_numpy()


@requires_talib
def test_dx_talib_honors_scalar_mamode_drift():
    import polars_ti as ti

    df = _ohlcv(500)
    # scalar: linear rescale, exact 2x on the TA-Lib path (was ignored before).
    d100 = _first_col(ti.dx("high", "low", "close", scalar=100.0, talib=True), df)
    d50 = _first_col(ti.dx("high", "low", "close", scalar=50.0, talib=True), df)
    assert np.nanmax(np.abs(d100 - d50)[40:]) > 1e-6
    assert abs(np.nanmedian((d100 / d50)[60:]) - 2.0) < 1e-9
    # mamode/drift: non-default falls back to native, so talib==native exactly.
    for kw in ({"mamode": "sma"}, {"drift": 2}):
        t = _first_col(ti.dx("high", "low", "close", talib=True, **kw), df)
        n = _first_col(ti.dx("high", "low", "close", talib=False, **kw), df)
        # non-default now changes the output vs the default talib path
        base = _first_col(ti.dx("high", "low", "close", talib=True), df)
        assert np.nanmax(np.abs(t - base)[40:]) > 1e-6
        # and equals the native path (talib route guarded off for non-default)
        assert np.nanmax(np.abs(t - n)[40:]) < 1e-9


@requires_talib
def test_bbands_talib_honors_ddof():
    import polars_ti as ti

    df = _ohlcv(500)
    b0 = _first_col(ti.bbands("close", length=14, ddof=0, talib=True), df)
    b1 = _first_col(ti.bbands("close", length=14, ddof=1, talib=True), df)
    assert np.nanmax(np.abs(b0 - b1)[40:]) > 1e-6  # ddof was ignored before
    # ddof=1 falls back to native (TA-Lib BBANDS is population-only) -> equal
    n1 = _first_col(ti.bbands("close", length=14, ddof=1, talib=False), df)
    assert np.nanmax(np.abs(b1 - n1)[40:]) < 1e-9


@requires_talib
@pytest.mark.parametrize("fn", ["ema", "t3", "tema"])
def test_ema_family_talib_honors_presma(fn):
    import polars_ti as ti

    df = _ohlcv(500)
    f = getattr(ti, fn)
    on = _first_col(f("close", presma=True, talib=True), df)
    off = _first_col(f("close", presma=False, talib=True), df)
    assert np.nanmax(np.abs(on - off)[40:]) > 1e-6  # presma was ignored before
    # presma=False falls back to native, so talib==native exactly
    nat = _first_col(f("close", presma=False, talib=False), df)
    assert np.nanmax(np.abs(off - nat)[40:]) < 1e-9


@requires_talib
def test_rsi_talib_honors_scalar_and_mamode():
    import polars_ti as ti

    df = _ohlcv(500)
    # scalar: linear rescale, exact 2x on the TA-Lib path (was ignored before).
    r100 = _first_col(ti.rsi("close", scalar=100.0, talib=True), df)
    r50 = _first_col(ti.rsi("close", scalar=50.0, talib=True), df)
    assert np.nanmax(np.abs(r100 - r50)[40:]) > 1e-6
    assert abs(np.nanmedian((r100 / r50)[60:]) - 2.0) < 1e-9
    # mamode: non-default falls back to native (TA-Lib RSI is Wilder-only) -> equal
    t = _first_col(ti.rsi("close", mamode="sma", talib=True), df)
    n = _first_col(ti.rsi("close", mamode="sma", talib=False), df)
    assert np.nanmax(np.abs(t - r100)[40:]) > 1e-6  # changed vs default talib path
    assert np.nanmax(np.abs(t - n)[40:]) < 1e-9


# --- None-input guards: return None (like hl2) instead of raising AttributeError
def test_ohlc4_none_input_returns_none():
    import polars_ti as ti

    assert ti.ohlc4(None, "high", "low", "close") is None
    assert ti.ohlc4("open", "high", "low", None) is None


def test_cdl_doji_none_input_returns_none():
    import polars_ti as ti

    assert ti.cdl_doji(None, "high", "low", "close") is None
    assert ti.cdl_doji("open", None, "low", "close") is None


def test_psar_none_input_returns_none():
    import polars_ti as ti

    assert ti.psar(None, "low", "close") is None
    assert ti.psar("high", None, "close") is None


# --- H-mem: nb_idiff negative-period heap OOB (SIGSEGV) ------------------------
def test_nb_idiff_negative_period_is_safe():
    """A negative shift must not read past the array end (was heap OOB/SIGSEGV).

    Negative k is an invalid difference period, so the kernel returns all NaN
    rather than indexing x[i + |k|] out of bounds. Non-negative k is unchanged.
    """
    from polars_ti.utils._numba import nb_idiff

    x = np.arange(5, dtype=np.float64)
    assert np.all(np.isnan(nb_idiff(x, -10)))
    assert np.all(np.isnan(nb_idiff(x, -1)))
    # k == 0 -> all zeros (x[i] - x[i]); k in [1, n) -> standard diff with k NaNs.
    assert np.array_equal(nb_idiff(x, 0), np.zeros(5))
    d2 = nb_idiff(x, 2)
    assert np.all(np.isnan(d2[:2])) and np.array_equal(d2[2:], np.full(3, 2.0))
    # k >= n -> all NaN (empty diff), still in-bounds.
    assert np.all(np.isnan(nb_idiff(x, 5)))


@pytest.mark.parametrize("indicator", ["exhc", "mom"])
@pytest.mark.parametrize("n", [1, 3, 5, 8])
def test_idiff_indicators_raise_on_negative_length(indicator, n):
    """exhc/mom (nb_idiff callers) must raise ValueError, never SIGSEGV, on a
    negative length. v_pos_int fails fast before the kernel; the nb_idiff NaN
    guard remains as defense-in-depth for any direct kernel caller."""
    import polars_ti as ti  # noqa: F401 — registers 'ti'

    df = pl.DataFrame({"high": [2.0] * n, "low": [1.0] * n, "close": [1.5] * n})
    with pytest.raises(ValueError):
        getattr(df.ti, indicator)(length=-10)


# --- H-perf: avwap O(n) incremental VWAP == the old O(n^2) recompute ----------
def test_nb_avwap_incremental_matches_bruteforce():
    """The O(n) incremental _nb_avwap must equal the O(n^2) recompute-from-anchor
    reference, both with pivots (oscillating data) and without (monotonic data,
    the worst case that was fully quadratic)."""
    from polars_ti.volume.avwap import _nb_avwap

    def brute(close, volume, pivots):
        n = len(close)
        out = np.full(n, np.nan)
        last_pivot = 0
        for i in range(n):
            if pivots[i]:
                last_pivot = i
            vp = v = 0.0
            for j in range(last_pivot, i + 1):
                vp += volume[j] * close[j]
                v += volume[j]
            if v > 0:
                out[i] = vp / v
        return out

    rng = np.random.default_rng(0)
    for pivots in (
        np.zeros(200, dtype=bool),  # no pivots: monotonic worst case
        (np.arange(200) % 17 == 0),  # periodic pivots
        rng.random(200) < 0.1,  # sparse random pivots
    ):
        close = np.cumsum(rng.standard_normal(200)) + 100
        volume = rng.random(200) * 1000 + 1
        got = _nb_avwap(close, volume, pivots)
        want = brute(close, volume, pivots)
        assert np.allclose(got, want, equal_nan=True, atol=1e-9)
