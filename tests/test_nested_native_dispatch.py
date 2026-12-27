"""Verification of nested native dispatch (talib=False) and positive C controls."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.maps import Imports

FrameRunner = Callable[[pl.DataFrame], pl.DataFrame]
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _ohlcv_frame(rows: int = 80) -> pl.DataFrame:
    rng = np.random.default_rng(20261212)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.8, rows))
    high = close + np.abs(rng.normal(0.6, 0.2, rows)) + 0.1
    low = close - np.abs(rng.normal(0.6, 0.2, rows)) - 0.1
    open_ = close + rng.normal(0.0, 0.2, rows)
    volume = rng.uniform(1000.0, 5000.0, rows)
    return pl.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def _install_talib_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import talib

    calls: list[str] = []
    for name in dir(talib):
        attr = getattr(talib, name)
        if callable(attr) and not name.startswith("_") and name.isupper():

            def make_wrapper(fn_name: str, original: Callable[_P, _R]) -> Callable[_P, _R]:
                def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
                    calls.append(fn_name)
                    return original(*args, **kwargs)

                return wrapper

            monkeypatch.setattr(talib, name, make_wrapper(name, attr))
    return calls


_NATIVE_CASES: list[tuple[str, FrameRunner]] = [
    ("bbands-default", lambda df: df.select(ti.bbands("close", length=5, ddof=0, talib=False))),
    ("bbands-ddof1", lambda df: df.select(ti.bbands("close", length=3, ddof=1, talib=False))),
    ("bbands-sma", lambda df: df.select(ti.bbands("close", length=5, mamode="sma", talib=False))),
    ("bbands-ema", lambda df: df.select(ti.bbands("close", length=5, mamode="ema", talib=False))),
    ("aberration", lambda df: df.select(ti.aberration("high", "low", "close", talib=False))),
    ("halftrend", lambda df: df.select(ti.halftrend("high", "low", "close", talib=False))),
    ("inertia-simple", lambda df: df.select(ti.inertia("close", talib=False))),
    ("inertia-refined", lambda df: df.select(ti.inertia("close", "high", "low", refined=True, talib=False))),
    ("inertia-thirds", lambda df: df.select(ti.inertia("close", "high", "low", thirds=True, talib=False))),
    ("dx-rma", lambda df: df.select(ti.dx("high", "low", "close", mamode="rma", talib=False))),
    ("dx-sma", lambda df: df.select(ti.dx("high", "low", "close", mamode="sma", talib=False))),
    ("dx-ema", lambda df: df.select(ti.dx("high", "low", "close", mamode="ema", talib=False))),
    ("dx-wma", lambda df: df.select(ti.dx("high", "low", "close", mamode="wma", talib=False))),
    ("dx-midpoint", lambda df: df.select(ti.dx("high", "low", "close", mamode="midpoint", talib=False))),
    ("dx-drift2", lambda df: df.select(ti.dx("high", "low", "close", drift=2, talib=False))),
    ("kvo", lambda df: df.select(ti.kvo("high", "low", "close", "volume", talib=False))),
    ("cdl_pattern-all", lambda df: ti.cdl_pattern(df, name="all", talib=False)),
    ("cdl_pattern-doji", lambda df: ti.cdl_pattern(df, name="doji", talib=False)),
    ("vortex", lambda df: df.select(ti.vortex("high", "low", "close", talib=False))),
    ("ttm_trend", lambda df: df.select(ti.ttm_trend("high", "low", "close", talib=False))),
    ("wb_tsv-sma", lambda df: df.select(ti.wb_tsv("close", "volume", length=1, signal=2, mamode="sma", talib=False))),
    (
        "wb_tsv-midpoint",
        lambda df: df.select(ti.wb_tsv("close", "volume", length=1, signal=2, mamode="midpoint", talib=False)),
    ),
    ("wb_tsv-ema", lambda df: df.select(ti.wb_tsv("close", "volume", length=1, signal=2, mamode="ema", talib=False))),
    ("squeeze", lambda df: df.select(ti.squeeze("high", "low", "close", talib=False))),
    ("squeeze-lazybear", lambda df: df.select(ti.squeeze("high", "low", "close", lazybear=True, talib=False))),
    ("squeeze_pro", lambda df: df.select(ti.squeeze_pro("high", "low", "close", talib=False))),
    ("alligator", lambda df: df.select(ti.alligator("close", talib=False))),
    ("ao", lambda df: df.select(ti.ao("high", "low", talib=False))),
    ("avsl", lambda df: df.select(ti.avsl("close", "low", "volume", talib=False))),
    ("coppock", lambda df: df.select(ti.coppock("close", talib=False))),
    ("dsp", lambda df: df.select(ti.dsp("close", talib=False))),
    ("eom", lambda df: df.select(ti.eom("high", "low", "close", "volume", talib=False))),
    ("eri", lambda df: df.select(ti.eri("high", "low", "close", talib=False))),
    ("kst", lambda df: df.select(ti.kst("close", talib=False))),
    ("pvi", lambda df: df.select(ti.pvi("close", "volume", length=5, talib=False))),
    ("rmi-rma", lambda df: df.select(ti.rmi("close", mamode="rma", talib=False))),
    ("rmi-sma", lambda df: df.select(ti.rmi("close", mamode="sma", talib=False))),
    ("rmi-midpoint", lambda df: df.select(ti.rmi("close", mamode="midpoint", talib=False))),
    ("stc", lambda df: df.select(ti.stc("close", talib=False))),
    ("ui-everget", lambda df: df.select(ti.ui("close", everget=True, talib=False))),
    ("vhm", lambda df: df.select(ti.vhm("volume", length=5, talib=False))),
    ("vwap", lambda df: df.select(ti.vwap("high", "low", "close", "volume", talib=False))),
    ("vwma", lambda df: df.select(ti.vwma("close", "volume", talib=False))),
    ("vwmacd", lambda df: df.select(ti.vwmacd("close", "volume", talib=False))),
    ("chop", lambda df: df.select(ti.chop("high", "low", "close", talib=False))),
    ("qqe", lambda df: df.select(ti.qqe("close", talib=False))),
    ("stochrsi", lambda df: df.select(ti.stochrsi("close", talib=False))),
    ("ema", lambda df: df.select(ti.ema("close", talib=False))),
    ("aobv", lambda df: df.select(ti.aobv("close", "volume", talib=False))),
]


@pytest.mark.parametrize("case_id,runner", _NATIVE_CASES, ids=[c[0] for c in _NATIVE_CASES])
def test_explicit_native_makes_zero_c_calls(case_id: str, runner: FrameRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit talib=False must invoke zero TA-Lib C functions even when TA-Lib is installed."""
    if not Imports["talib"]:
        pytest.skip("requires genuine TA-Lib to spy on C dispatch")
    calls = _install_talib_spy(monkeypatch)
    df = _ohlcv_frame()
    runner(df)
    assert calls == [], f"{case_id} leaked TA-Lib C calls under talib=False: {sorted(set(calls))}"


def test_all_study_native_makes_zero_c_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """AllStudy with talib=False must invoke zero TA-Lib C functions and cover all catalog outputs."""
    if not Imports["talib"]:
        pytest.skip("requires genuine TA-Lib to spy on C dispatch")
    calls = _install_talib_spy(monkeypatch)
    df = _ohlcv_frame().with_columns(
        pl.col("close").rolling_mean(10).alias("fast"),
        pl.col("close").rolling_mean(20).alias("slow"),
        (pl.col("close") > pl.col("close").rolling_mean(20)).cast(pl.Int64).alias("trend"),
        pl.col("close").alias("signal"),
        pl.lit(70.0).alias("above"),
        pl.lit(30.0).alias("below"),
        pl.col("open").alias("benchmark"),
        pl.lit(14.0).alias("periods"),
    )
    result = df.ti.study(ti.AllStudy, talib=False, errors="raise")
    assert calls == [], f"AllStudy(talib=False) leaked TA-Lib C calls: {sorted(set(calls))}"
    assert result.shape == (80, 307)
    assert len(set(result.columns) - set(df.columns)) == 294


_POSITIVE_C_CONTROLS: list[tuple[str, FrameRunner, set[str]]] = [
    ("bbands", lambda df: df.select(ti.bbands("close", length=5, talib=True)), {"BBANDS"}),
    ("bbands-ddof1", lambda df: df.select(ti.bbands("close", length=3, ddof=1, talib=True)), {"SMA"}),
    ("aberration", lambda df: df.select(ti.aberration("high", "low", "close", talib=True)), {"TYPPRICE", "SMA", "ATR"}),
    ("halftrend", lambda df: df.select(ti.halftrend("high", "low", "close", talib=True)), {"SMA", "ATR"}),
    ("inertia", lambda df: df.select(ti.inertia("close", talib=True)), {"RVI", "LINEARREG"}),
    ("inertia-ema", lambda df: df.select(ti.inertia("close", mamode="ema", talib=True)), {"STDDEV", "LINEARREG"}),
    ("dx-ema", lambda df: df.select(ti.dx("high", "low", "close", mamode="ema", talib=True)), {"EMA"}),
    ("kvo", lambda df: df.select(ti.kvo("high", "low", "close", "volume", talib=True)), {"KVO"}),
    (
        "kvo-ema",
        lambda df: df.select(ti.kvo("high", "low", "close", "volume", mamode="ema", talib=True)),
        {"TYPPRICE", "EMA"},
    ),
    ("cdl_pattern-doji", lambda df: ti.cdl_pattern(df, name="doji", talib=True), {"CDLDOJI"}),
    ("vortex", lambda df: df.select(ti.vortex("high", "low", "close")), {"TRANGE"}),
    ("ttm_trend", lambda df: df.select(ti.ttm_trend("high", "low", "close")), {"MEDPRICE"}),
    ("wb_tsv-sma", lambda df: df.select(ti.wb_tsv("close", "volume", length=1, signal=2, mamode="sma")), {"SMA"}),
    (
        "wb_tsv-midpoint",
        lambda df: df.select(ti.wb_tsv("close", "volume", length=1, signal=2, mamode="midpoint")),
        {"MIDPOINT"},
    ),
    ("squeeze", lambda df: df.select(ti.squeeze("high", "low", "close")), {"SMA", "TRANGE"}),
    ("squeeze_pro", lambda df: df.select(ti.squeeze_pro("high", "low", "close")), {"SMA", "TRANGE"}),
    ("chop-talib", lambda df: df.select(ti.chop("high", "low", "close", talib=True)), {"ATR"}),
]


@pytest.mark.parametrize(
    "case_id,runner,expected_calls",
    _POSITIVE_C_CONTROLS,
    ids=[c[0] for c in _POSITIVE_C_CONTROLS],
)
def test_default_or_talib_true_invokes_expected_c_controls(
    case_id: str,
    runner: FrameRunner,
    expected_calls: set[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default / talib=True routes must still dispatch to TA-Lib C kernels."""
    if not Imports["talib"]:
        pytest.skip("requires genuine TA-Lib for positive C controls")
    calls = _install_talib_spy(monkeypatch)
    df = _ohlcv_frame()
    runner(df)
    assert expected_calls <= set(calls), f"{case_id} missing expected C calls {expected_calls}; saw {set(calls)}"


@pytest.mark.parametrize("gap", [None, math.nan], ids=["null", "nan"])
def test_native_composed_indicators_match_native_leaves_and_recover_after_gap(gap: float | None) -> None:
    """Verify native outputs match native leaf compositions and recover after interior gaps."""
    close_vals = [1.0, 2.0, 4.0, 5.0, 6.0, gap, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]
    frame = pl.DataFrame(
        {
            "high": [v + 2.0 if v is not None and math.isfinite(v) else gap for v in close_vals],
            "low": [v - 2.0 if v is not None and math.isfinite(v) else gap for v in close_vals],
            "close": close_vals,
            "volume": [10, 20, 15, 12, 18, 10, 25, 30, 18, 22, 16, 12],
        }
    )

    # 1. BBANDS (talib=False) center must equal native SMA and recover after gap.
    bands = frame.select(ti.bbands("close", length=3, talib=False)).to_series()
    native_sma = frame.select(ti.sma("close", length=3, talib=False)).to_series()
    assert bands.struct.field("BBM_3_2.0").equals(native_sma)
    assert math.isfinite(bands.struct.field("BBM_3_2.0")[-1])
    if Imports["talib"]:
        c_bands = frame.select(ti.bbands("close", length=3, talib=True)).to_series()
        assert math.isnan(c_bands.struct.field("BBM_3_2.0")[-1])
        c_ddof1 = frame.select(ti.bbands("close", length=3, ddof=1, talib=True)).to_series()
        assert math.isnan(c_ddof1.struct.field("BBM_3_2.0")[-1])

    # 2. Aberration (talib=False) matches native HLC3 + SMA + ATR and recovers ZG.
    aber = frame.select(ti.aberration("high", "low", "close", length=3, atr_length=3, talib=False)).to_series()
    expected_zg = frame.select(ti.sma(ti.hlc3("high", "low", "close", talib=False), length=3, talib=False)).to_series()
    expected_atr = frame.select(ti.atr("high", "low", "close", length=3, talib=False)).to_series()
    assert aber.struct.field("ABER_ZG_3_3").equals(expected_zg)
    assert aber.struct.field("ABER_ATR_3_3").equals(expected_atr)
    assert math.isfinite(aber.struct.field("ABER_ZG_3_3")[-1])

    # 3. HalfTrend (talib=False) matches native SMA + ATR feeds and recovers after gap.
    from polars_ti.volatility.halftrend import nb_halftrend

    ht = frame.select(ti.halftrend("high", "low", "close", atr_length=3, amplitude=2, talib=False)).to_series()
    ht_inputs = frame.select(
        ti.atr("high", "low", "close", length=3, mamode="rma", talib=False).alias("atr"),
        ti.sma("high", length=2, talib=False).alias("hma"),
        ti.sma("low", length=2, talib=False).alias("lma"),
        pl.col("high").rolling_max(window_size=2, min_samples=1).alias("hh"),
        pl.col("low").rolling_min(window_size=2, min_samples=1).alias("ll"),
    )
    nb_out = nb_halftrend(
        frame["high"].to_numpy(),
        frame["low"].to_numpy(),
        frame["close"].to_numpy(),
        ht_inputs["atr"].to_numpy(),
        ht_inputs["hma"].to_numpy(),
        ht_inputs["lma"].to_numpy(),
        ht_inputs["hh"].to_numpy(),
        ht_inputs["ll"].to_numpy(),
        3,
        2,
        0.3,
    )
    np.testing.assert_array_equal(ht.struct.field("HT_atr_high_3_2_2").to_numpy(), nb_out[0])
    assert math.isfinite(ht.struct.field("HT_atr_high_3_2_2")[-1])
    if Imports["talib"]:
        ht_c = frame.select(ti.halftrend("high", "low", "close", atr_length=3, amplitude=2, talib=True)).to_series()
        assert math.isnan(ht_c.struct.field("HT_atr_high_3_2_2")[-1])

    # 4. Inertia (talib=False) matches native RVI + LINREG.
    inert = frame.select(ti.inertia("close", length=3, rvi_length=3, talib=False)).to_series()
    rvi_native = frame.select(ti.rvi("close", length=3, talib=False).alias("rvi"))
    linreg_native = rvi_native.select(ti.linreg("rvi", length=3, talib=False)).to_series()
    assert inert.equals(linreg_native, check_names=False)

    # 5. DX (talib=False, mamode="sma") recovers and matches native MA; talib=True (rma) stays NaN.
    dx_native = frame.select(ti.dx("high", "low", "close", length=3, mamode="sma", talib=False)).to_series()
    up = pl.col("high") - pl.col("high").shift(1)
    dn = pl.col("low").shift(1) - pl.col("low")
    pos_raw = pl.when((up > dn) & (up > 0)).then(up).otherwise(0.0)
    neg_raw = pl.when((dn > up) & (dn > 0)).then(dn).otherwise(0.0)
    expected_dx = frame.select(
        100.0
        * (ti.ma("sma", pos_raw, length=3, talib=False) - ti.ma("sma", neg_raw, length=3, talib=False)).abs()
        / (ti.ma("sma", pos_raw, length=3, talib=False) + ti.ma("sma", neg_raw, length=3, talib=False))
    ).to_series()
    assert dx_native.equals(expected_dx, check_names=False)
    assert math.isfinite(dx_native[-1])
    assert dx_native[:2].null_count() == 2
    if Imports["talib"]:
        dx_c_sma = frame.select(ti.dx("high", "low", "close", length=3, mamode="sma", talib=True)).to_series()
        assert dx_c_sma.null_count() == 0
        assert math.isnan(dx_c_sma[0])

    # 6. WB_TSV (talib=False) recovers after the gap and matches native SMA/MIDPOINT.
    for mode in ("sma", "midpoint"):
        raw_n, sig_n, rat_n = frame.select(
            ti.wb_tsv("close", "volume", length=1, signal=2, mamode=mode, talib=False)
        ).get_columns()
        assert math.isfinite(sig_n[-1]) and math.isfinite(rat_n[-1])
        expected_sig = (
            frame.with_columns(raw_n.alias("_raw_tsv"))
            .select(ti.ma(mode, "_raw_tsv", length=2, talib=False))
            .to_series()
        )
        assert sig_n.equals(expected_sig, check_names=False)
        if Imports["talib"] and mode == "sma":
            sig_c = frame.select(
                ti.wb_tsv("close", "volume", length=1, signal=2, mamode="sma", talib=True)[1]
            ).to_series()
            assert math.isnan(sig_c[-1])

    # 7. Vortex (talib=False) and TTM Trend (talib=False) recover and match native leaves.
    vtx = frame.select(ti.vortex("high", "low", "close", length=2, talib=False)).to_series()
    assert math.isfinite(vtx.struct.field("VTXP_2")[-1])
    if gap is None:
        tr_native = frame.select(ti.true_range("high", "low", "close", talib=False).alias("tr"))
        vmp = (pl.col("high") - pl.col("low").shift()).abs()
        vmm = (pl.col("low") - pl.col("high").shift()).abs()
        expected_vtx = frame.with_columns(tr_native).select(
            (vmp.rolling_sum(2) / pl.col("tr").rolling_sum(2)).alias("VTXP_2"),
            (vmm.rolling_sum(2) / pl.col("tr").rolling_sum(2)).alias("VTXM_2"),
        )
        assert vtx.struct.field("VTXP_2")[-1] == expected_vtx["VTXP_2"][-1]
        assert vtx.struct.field("VTXM_2")[-1] == expected_vtx["VTXM_2"][-1]
    assert frame.select(ti.ttm_trend("high", "low", "close", length=2, talib=False)).to_series()[-1] == 1


def test_wb_tsv_explicit_native_retains_bounds_gap_recovery_and_fallback() -> None:
    """Bounded integer WB_TSV with talib=False keeps exact raw, recovers gaps, and matches native MA."""
    rail = pl.DataFrame(
        {"p": [127, -128, -127, None, 16, 23, 25, 28, 30], "v": [8] * 9},
        schema={"p": pl.Int8, "v": pl.Int8},
    )
    expected_raw = [None, -2040, 8, None, None, 56, 16, 24, 16]
    for mode in ("sma", "midpoint"):
        out = rail.select(ti.wb_tsv("p", "v", length=1, signal=2, mamode=mode, talib=False))
        assert out["TSV_1_2"].dtype == pl.Int64
        assert out["TSV_1_2"].to_list() == expected_raw
        assert out["TSVs_1_2"].to_list() == [None, None, -1016.0, None, None, None, 36.0, 20.0, 20.0]
        assert out["TSVr_1_2"][-1] == 16 / 20.0
    if Imports["talib"]:
        c_sma = rail.select(ti.wb_tsv("p", "v", length=1, signal=2, mamode="sma", talib=True))
        assert all(math.isnan(v) for v in c_sma["TSVs_1_2"].to_list()[3:])
    # Fallback on non-exact mode (ema) preserves historical raw and honors talib=False.
    ema_out = rail.select(ti.wb_tsv("p", "v", length=1, signal=2, mamode="ema", talib=False))
    daily = pl.col("p").diff(1)
    gate = pl.when(daily > 0).then(1).when(daily < 0).then(-1).otherwise(0).abs()
    hist_raw = (pl.col("v") * gate * pl.col("p").diff(1)).rolling_sum(1, min_samples=1)
    expected_hist = rail.select(
        hist_raw.alias("TSV_1_2"),
        ti.ma("ema", hist_raw, 2, talib=False).alias("TSVs_1_2"),
    )
    assert ema_out["TSV_1_2"].equals(expected_hist["TSV_1_2"])
    assert ema_out["TSVs_1_2"].equals(expected_hist["TSVs_1_2"])
    assert math.isfinite(ema_out["TSVs_1_2"][-1])


def test_positional_calls_accessors_and_study_compatibility() -> None:
    """Adding keyword-only talib must preserve positional calls, accessors, and Study."""
    df = _ohlcv_frame(30)
    assert df.select(ti.vortex("high", "low", "close", 14, 1, 0)).equals(df.select(ti.vortex("high", "low", "close")))
    assert df.select(ti.ttm_trend("high", "low", "close", 6, 0)).equals(df.select(ti.ttm_trend("high", "low", "close")))
    assert df.select(ti.wb_tsv("close", "volume", 1, 2, "sma", 1, 0)).equals(
        df.select(ti.wb_tsv("close", "volume", length=1, signal=2, mamode="sma", drift=1, offset=0))
    )
    assert df.ti.vortex(talib=False).equals(df.select(ti.vortex("high", "low", "close", talib=False)))
    assert df.ti.vortex(talib=False).unnest("VTX_14").columns == ["VTXP_14", "VTXM_14"]
    assert df.ti.ttm_trend(talib=False).equals(df.select(ti.ttm_trend("high", "low", "close", talib=False)))
    assert df.ti.wb_tsv(length=1, signal=2, talib=False).equals(
        df.select(ti.wb_tsv("close", "volume", length=1, signal=2, talib=False))
    )
    study = ti.Study(
        name="native_composed",
        ti=[
            {"kind": "vortex", "length": 3},
            {"kind": "ttm_trend", "length": 3},
            {"kind": "wb_tsv", "length": 1, "signal": 2},
            {"kind": "bbands", "length": 3},
        ],
    )
    studied = df.ti.study(study, talib=False, errors="raise")
    assert studied["TTM_TRND_3"].equals(
        df.select(ti.ttm_trend("high", "low", "close", length=3, talib=False)).to_series()
    )
    assert studied["TSVs_1_2"].equals(
        df.select(ti.wb_tsv("close", "volume", length=1, signal=2, talib=False)[1]).to_series()
    )
