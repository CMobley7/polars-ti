"""Independent rolling-engine witnesses for dependency compatibility."""

import math
from collections.abc import Callable
from fractions import Fraction
from typing import Literal, ParamSpec, TypeVar

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils._polars import POLARS_21

ENGINES: tuple[Literal["auto", "streaming", "in-memory"], ...] = ("auto", "streaming", "in-memory")
HIGH, LOW, CLOSE = (pl.col(name) for name in ("high", "low", "close"))


def _rounded_terms(terms: pl.Series, width: int) -> pl.Series:
    """Return exact IEEE-754 float64 window sums independently of ``polars_ti.utils._rolling``."""
    values = terms.cast(pl.Float64).to_list()
    out: list[float | None] = []
    for index in range(len(values)):
        if index + 1 < width:
            out.append(None)
            continue
        window = values[index + 1 - width : index + 1]
        if any(item is None for item in window):
            out.append(None)
            continue
        finite_window = [float(item) for item in window if item is not None]
        if any(math.isnan(item) for item in finite_window):
            out.append(float("nan"))
            continue
        has_pos_inf = any(math.isinf(item) and item > 0.0 for item in finite_window)
        has_neg_inf = any(math.isinf(item) and item < 0.0 for item in finite_window)
        if has_pos_inf or has_neg_inf:
            out.append(
                float("nan") if has_pos_inf and has_neg_inf else (float("inf") if has_pos_inf else float("-inf"))
            )
            continue
        if all(item == 0.0 and math.copysign(1.0, item) < 0.0 for item in finite_window):
            out.append(-0.0)
            continue
        out.append(float(sum(Fraction(item) for item in finite_window)))
    return pl.Series(terms.name, out, dtype=pl.Float64)


def _prices(operand: str, dtype: pl.DataType, extreme: bool) -> dict[str, list[int | None]]:
    base = [90 + row % 17 + row % 3 for row in range(208)]
    values: dict[str, list[int | None]] = {
        "high": [value + 4 for value in base],
        "low": [value - 3 for value in base],
        "close": list(base),
    }
    leg = values[operand]
    for row in (0, 79, 207):
        leg[row] = None
    if extreme:
        leg[5:11] = [
            2**53 + 1,
            2**53 + 3,
            2**80 + 1,
            2**127 - 1,
            -(2**127) if dtype == pl.Int128 else 2**128 - 1,
            2**54 + 2,
        ]
    return values


def _as_floats(values: dict[str, list[int | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            name: pl.Series([None if value is None else float(value) for value in series], dtype=pl.Float64)
            for name, series in values.items()
        }
    )


@pytest.mark.parametrize("operand", ["high", "close"])
@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
@pytest.mark.parametrize("extreme", [False, True], ids=["ordinary", "extreme"])
def test_native_uo_matches_independent_same_engine_rolling(operand: str, dtype: pl.DataType, extreme: bool) -> None:
    values = _prices(operand, dtype, extreme)
    floating = _as_floats(values)
    wide = floating.with_columns(pl.Series(operand, values[operand], dtype=dtype))
    previous = CLOSE.shift()
    bottom, top = pl.min_horizontal(LOW, previous), pl.max_horizontal(HIGH, previous)
    pressure, spread = CLOSE - bottom, top - bottom
    sums = [(pressure.rolling_sum(window), spread.rolling_sum(window)) for window in (7, 14, 28)]
    fast, medium, slow = (buy / width for buy, width in sums)
    formula = (100.0 * (4.0 * fast + 2.0 * medium + slow) / 7.0).alias("UO_7_14_28")
    rational = 100 * (4 * Fraction(21, 49) + 2 * Fraction(42, 98) + Fraction(84, 207)) / 7
    assert rational == Fraction(143800, 3381)
    historical, streaming = {
        ("close", pl.Int128): (8.305966064586753, 37.104152005629835),
        ("close", pl.UInt128): (47.188013136288994, 43.44651653764954),
        ("high", pl.Int128): (39.83882783882785, 42.06802721088435),
        ("high", pl.UInt128): (39.17965545529122, 41.952085181898845),
    }[(operand, dtype)]
    expected_null_spans = ((0, 28), (79, 107), (207, 208)) if operand == "close" else ((0, 28),)
    expected_null_rows = [row for start, stop in expected_null_spans for row in range(start, stop)]
    for engine in ENGINES:
        independent = floating.lazy().select(formula).collect(engine=engine)
        for source in (wide, floating):
            kwargs = {"talib": False} if Imports["talib"] else {}
            actual = source.lazy().select(ti.uo(HIGH, LOW, CLOSE, **kwargs)).collect(engine=engine)
            assert_frame_equal(actual, independent, check_exact=True)
            assert actual.to_series().is_null().arg_true().to_list() == expected_null_rows
            if extreme:
                if engine == "in-memory":
                    assert actual.item(203, 0) == historical
                elif POLARS_21 and pl.thread_pool_size() == 2:
                    # The archived morsel boundary is specific to two workers.
                    assert actual.item(203, 0) == streaming


_CONTEXTS = [
    *(("vortex", operand, dtype) for operand in ("high", "low", "close") for dtype in (pl.Int128, pl.UInt128)),
    *(("chop", "close", dtype) for dtype in (pl.Int128, pl.UInt128)),
    *(("ttm_trend", operand, pl.Int128) for operand in ("high", "low")),
]


@pytest.mark.parametrize(("route", "operand", "dtype"), _CONTEXTS)
@pytest.mark.parametrize("extreme", [False, True], ids=["ordinary", "extreme"])
def test_mixed_wide_callbacks_match_independent_rolling_terms(
    route: str, operand: str, dtype: pl.DataType, extreme: bool
) -> None:
    talib = pytest.importorskip("talib")
    values = _prices(operand, dtype, extreme)
    floating = _as_floats(values)
    wide = floating.with_columns(pl.Series(operand, values[operand], dtype=dtype))
    high, low, close = (
        np.fromiter((np.nan if value is None else float(value) for value in values[name]), dtype=np.float64)
        for name in ("high", "low", "close")
    )
    if route == "chop":
        atr_terms = pl.Series("atr", talib.ATR(high, low, close, timeperiod=1))
        floating = floating.with_columns(_rounded_terms(atr_terms, 14).alias("atr_sum"))
        log_base = pl.lit(10.0).log()
        span = HIGH.rolling_max(14) - LOW.rolling_min(14)
        reference = (
            100.0 * (pl.col("atr_sum").log() / log_base - span.log() / log_base) / (pl.lit(14.0).log() / log_base)
        )
        public = ti.chop(HIGH, LOW, CLOSE, talib=True)
        row_104: object = float.fromhex("0x1.c697f2d199c37p+5")
    elif route == "vortex":
        tr_terms = pl.Series("range", talib.TRANGE(high, low, close))
        pos_terms = floating.select((HIGH - LOW.shift()).abs().alias("pos"))["pos"]
        neg_terms = floating.select((LOW - HIGH.shift()).abs().alias("neg"))["neg"]
        floating = floating.with_columns(
            _rounded_terms(tr_terms, 14).alias("span"),
            _rounded_terms(pos_terms, 14).alias("positive"),
            _rounded_terms(neg_terms, 14).alias("negative"),
        )
        reference = pl.struct(
            (pl.col("positive") / pl.col("span")).alias("VTXP_14"),
            (pl.col("negative") / pl.col("span")).alias("VTXM_14"),
        )
        public = ti.vortex(HIGH, LOW, CLOSE, talib=True)
        row_104 = {"VTXP_14": 17 / 16, "VTXM_14": 99 / 112}
    else:
        mid_terms = pl.Series("mid", talib.MEDPRICE(high, low))
        floating = floating.with_columns(_rounded_terms(mid_terms, 6).alias("mid_sum"))
        threshold = pl.col("mid_sum") / 6.0
        complete = (HIGH.is_finite() & LOW.is_finite()).fill_null(False).cast(pl.UInt32).rolling_sum(6) == 6
        reference = pl.when(CLOSE.is_finite() & complete).then(pl.when(CLOSE > threshold).then(1).otherwise(-1))
        public = ti.ttm_trend(HIGH, LOW, CLOSE, talib=True)
        row_104 = -1
    expected = floating.lazy().select(reference.alias("result")).collect(engine="in-memory")
    for engine in ENGINES:
        for source in (floating, wide):
            actual = source.lazy().select(public.alias("result")).collect(engine=engine)
            assert_frame_equal(actual, expected, check_exact=True)
            if extreme:
                assert actual.item(104, 0) == row_104


def test_chop_atr_gap_recovery_retains_the_selected_provider() -> None:
    highs: list[float | None] = [102.0 + (i % 5) for i in range(40)]
    lows: list[float | None] = [98.0 + (i % 3) for i in range(40)]
    closes: list[float | None] = [100.0 + (i % 4) for i in range(40)]
    highs[12] = None
    lows[12] = None
    closes[12] = None
    highs[5] = 1e18
    lows[5] = 1e18 - 5.0
    closes[5] = 1e18 - 2.0
    frame = pl.DataFrame({"high": highs, "low": lows, "close": closes})
    providers: list[bool] = [False, True] if Imports["talib"] else [False]
    log_base = pl.lit(10.0).log()
    span = HIGH.rolling_max(5) - LOW.rolling_min(5)
    atr_by_provider: dict[bool, pl.Series] = {}
    for use_talib in providers:
        atr_terms = frame.select(ti.atr(HIGH, LOW, CLOSE, length=1, talib=use_talib).alias("atr"))["atr"]
        atr_by_provider[use_talib] = atr_terms
        ref_frame = frame.with_columns(_rounded_terms(atr_terms, 5).alias("atr_sum"))
        expected = ref_frame.select(
            (
                100.0 * (pl.col("atr_sum").log() / log_base - span.log() / log_base) / (pl.lit(5.0).log() / log_base)
            ).alias("result")
        )
        for engine in ENGINES:
            actual = (
                frame.lazy()
                .select(ti.chop(HIGH, LOW, CLOSE, length=5, atr_length=1, talib=use_talib).alias("result"))
                .collect(engine=engine)
            )
            assert_frame_equal(actual, expected, check_exact=True)
    if Imports["talib"]:
        # Verify post-gap semantics differ between TA-Lib C ATR (NaN propagation) and native ATR (null gap),
        # proving chop forwards talib without falling back across the gap.
        native_chop = frame.select(ti.chop(HIGH, LOW, CLOSE, length=5, atr_length=1, talib=False).alias("result"))[
            "result"
        ]
        c_chop = frame.select(ti.chop(HIGH, LOW, CLOSE, length=5, atr_length=1, talib=True).alias("result"))["result"]
        assert atr_by_provider[False][12:].is_finite().all()
        assert atr_by_provider[True][12:].is_nan().all()
        assert native_chop[12:17].is_null().all() and c_chop[12:17].is_null().all()
        assert native_chop[17:].is_finite().all()
        assert c_chop[17:].is_nan().all()
        assert not native_chop.equals(c_chop)


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
@pytest.mark.parametrize("extreme", [False, True], ids=["partial", "extreme"])
def test_native_bbands_preserves_endpoint_deviation_and_squeeze_thresholds(dtype: pl.DataType, extreme: bool) -> None:
    talib = pytest.importorskip("talib")
    values = _prices("close", dtype, extreme)
    close = pl.Series("close", values["close"], dtype=dtype)
    frame = _as_floats(values).with_columns(close)
    floating = np.fromiter((np.nan if item is None else float(item) for item in values["close"]), dtype=np.float64)
    native_mid = frame.select(ti.sma(CLOSE, length=5, talib=False).alias("mid"))["mid"]
    deviation = close.rolling_std(window_size=5, min_samples=5, ddof=0)

    def _bbands_reference(midpoint: pl.Series) -> pl.DataFrame:
        lower, upper = midpoint - 2 * deviation, midpoint + 2 * deviation
        width = upper - lower
        return pl.DataFrame(
            {
                "close": close,
                "BBL_5_2.0": lower,
                "BBM_5_2.0": midpoint,
                "BBU_5_2.0": upper,
                "width": width,
            }
        ).select(
            "BBL_5_2.0",
            "BBM_5_2.0",
            "BBU_5_2.0",
            pl.when(pl.col("BBM_5_2.0") != 0).then(100 * pl.col("width") / pl.col("BBM_5_2.0")).alias("BBB_5_2.0"),
            pl.when(pl.col("width") != 0).then((CLOSE - pl.col("BBL_5_2.0")) / pl.col("width")).alias("BBP_5_2.0"),
        )

    native_ref = _bbands_reference(native_mid)
    c_upper, c_mid, c_lower = talib.BBANDS(floating, timeperiod=5, nbdevup=2.0, nbdevdn=2.0, matype=0)
    c_ulr = c_upper - c_lower
    c_bbb = np.full_like(c_ulr, np.nan, dtype=np.float64)
    c_bbp = np.full_like(c_ulr, np.nan, dtype=np.float64)
    np.divide(100 * c_ulr, c_mid, out=c_bbb, where=c_mid != 0)
    np.divide(floating - c_lower, c_ulr, out=c_bbp, where=c_ulr != 0)
    c_ref = pl.DataFrame(
        {
            "BBL_5_2.0": c_lower,
            "BBM_5_2.0": c_mid,
            "BBU_5_2.0": c_upper,
            "BBB_5_2.0": c_bbb,
            "BBP_5_2.0": c_bbp,
        }
    )
    for engine in ENGINES:
        actual_native = (
            frame.lazy().select(ti.bbands(CLOSE, talib=False).alias("result")).collect(engine=engine).unnest("result")
        )
        assert_frame_equal(actual_native, native_ref, check_exact=True)
        actual_c = (
            frame.lazy().select(ti.bbands(CLOSE, talib=True).alias("result")).collect(engine=engine).unnest("result")
        )
        assert_frame_equal(actual_c, c_ref, check_exact=True)
    if not (extreme and dtype == pl.UInt128):
        return
    assert native_ref["BBP_5_2.0"][15:79].null_count() == (64 if pl.__version__ == "1.41.1" else 0)
    true_range = talib.TRANGE(frame["high"].to_numpy(), frame["low"].to_numpy(), floating)
    center = talib.SMA(floating, timeperiod=20)[30]
    span = talib.SMA(true_range, timeperiod=20)[30]
    dev = close.rolling_std(window_size=20, min_samples=20, ddof=0)[30]
    bottom, top = center - 2 * dev, center + 2 * dev
    flags = [
        (
            int(bottom > center - scale * span and top < center + scale * span),
            int(bottom < center - scale * span and top > center + scale * span),
        )
        for scale in (1, 1.5, 2)
    ]
    for engine in ENGINES:
        for route in (ti.squeeze, ti.squeeze_pro):
            staged = (
                frame.lazy().select(route(HIGH, LOW, CLOSE).alias("result")).collect(engine=engine).unnest("result")
            )
            if route is ti.squeeze:
                assert (staged["SQZ_ON"][30], staged["SQZ_OFF"][30]) == flags[1]
            else:
                assert tuple(
                    staged[name][30] for name in ("SQZPRO_ON_WIDE", "SQZPRO_ON_NORMAL", "SQZPRO_ON_NARROW")
                ) == tuple(flag[0] for flag in reversed(flags))
                assert staged["SQZPRO_OFF"][30] == flags[0][1]


_P = ParamSpec("_P")
_R = TypeVar("_R")


def test_squeeze_and_squeeze_pro_retain_c_center_containment_and_native_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default/talib=True Squeeze retains C SMA center alignment while talib=False makes zero C calls."""
    closes = [100.1, 100.2, 100.3, 100.15, 100.27]
    frame = pl.DataFrame(
        {
            "high": [value + 0.5 for value in closes],
            "low": [value - 0.5 for value in closes],
            "close": closes,
        }
    )
    sc = float.fromhex("0x1.eb851eb852600p-5")

    for engine in ENGINES:
        native_sqz = (
            frame.lazy()
            .select(
                ti.squeeze(
                    HIGH,
                    LOW,
                    CLOSE,
                    bb_length=2,
                    bb_std=1.0,
                    kc_length=2,
                    kc_scalar=sc,
                    use_tr=False,
                    talib=False,
                ).alias("result")
            )
            .collect(engine=engine)
            .unnest("result")
        )
        assert native_sqz["SQZ_ON"][-1] == 1
        assert native_sqz["SQZ_NO"][-1] == 0

        native_pro = (
            frame.lazy()
            .select(
                ti.squeeze_pro(
                    HIGH,
                    LOW,
                    CLOSE,
                    bb_length=2,
                    bb_std=1.0,
                    kc_length=2,
                    kc_scalar_wide=sc,
                    kc_scalar_normal=sc / 2.0,
                    kc_scalar_narrow=sc / 3.0,
                    use_tr=False,
                    talib=False,
                ).alias("result")
            )
            .collect(engine=engine)
            .unnest("result")
        )
        assert native_pro["SQZPRO_ON_WIDE"][-1] == 1
        assert native_pro["SQZPRO_NO"][-1] == 0

    if not Imports["talib"]:
        return

    import talib

    for engine in ENGINES:
        for use_talib in (None, True):
            sqz_expr = (
                ti.squeeze(HIGH, LOW, CLOSE, bb_length=2, bb_std=1.0, kc_length=2, kc_scalar=sc, use_tr=False)
                if use_talib is None
                else ti.squeeze(
                    HIGH, LOW, CLOSE, bb_length=2, bb_std=1.0, kc_length=2, kc_scalar=sc, use_tr=False, talib=use_talib
                )
            )
            sqz_out = frame.lazy().select(sqz_expr.alias("result")).collect(engine=engine).unnest("result")
            assert sqz_out["SQZ_ON"][-1] == 1
            assert sqz_out["SQZ_NO"][-1] == 0

            pro_expr = (
                ti.squeeze_pro(
                    HIGH,
                    LOW,
                    CLOSE,
                    bb_length=2,
                    bb_std=1.0,
                    kc_length=2,
                    kc_scalar_wide=sc,
                    kc_scalar_normal=sc / 2.0,
                    kc_scalar_narrow=sc / 3.0,
                    use_tr=False,
                )
                if use_talib is None
                else ti.squeeze_pro(
                    HIGH,
                    LOW,
                    CLOSE,
                    bb_length=2,
                    bb_std=1.0,
                    kc_length=2,
                    kc_scalar_wide=sc,
                    kc_scalar_normal=sc / 2.0,
                    kc_scalar_narrow=sc / 3.0,
                    use_tr=False,
                    talib=use_talib,
                )
            )
            pro_out = frame.lazy().select(pro_expr.alias("result")).collect(engine=engine).unnest("result")
            assert pro_out["SQZPRO_ON_WIDE"][-1] == 1
            assert pro_out["SQZPRO_NO"][-1] == 0

    calls: list[str] = []

    def make_wrapper(fn_name: str, original: Callable[_P, _R]) -> Callable[_P, _R]:
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            calls.append(fn_name)
            return original(*args, **kwargs)

        return wrapper

    for name in dir(talib):
        attr = getattr(talib, name)
        if callable(attr) and not name.startswith("_") and name.isupper():
            monkeypatch.setattr(talib, name, make_wrapper(name, attr))

    frame.select(
        ti.squeeze(HIGH, LOW, CLOSE, bb_length=2, bb_std=1.0, kc_length=2, kc_scalar=sc, use_tr=False, talib=False)
    )
    frame.select(
        ti.squeeze_pro(
            HIGH,
            LOW,
            CLOSE,
            bb_length=2,
            bb_std=1.0,
            kc_length=2,
            kc_scalar_wide=sc,
            kc_scalar_normal=sc / 2.0,
            kc_scalar_narrow=sc / 3.0,
            use_tr=False,
            talib=False,
        )
    )
    assert calls == []
