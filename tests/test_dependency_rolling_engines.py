"""Independent rolling-engine witnesses for dependency compatibility."""

from fractions import Fraction
from typing import Literal

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils._polars import POLARS_21

ENGINES: tuple[Literal["auto", "streaming", "in-memory"], ...] = ("auto", "streaming", "in-memory")
HIGH, LOW, CLOSE = (pl.col(name) for name in ("high", "low", "close"))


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
        floating = floating.with_columns(pl.Series("atr", talib.ATR(high, low, close, timeperiod=1)))
        log_base = pl.lit(10.0).log()
        span = HIGH.rolling_max(14) - LOW.rolling_min(14)
        reference = (
            100.0
            * (pl.col("atr").rolling_sum(14).log() / log_base - span.log() / log_base)
            / (pl.lit(14.0).log() / log_base)
        )
        public = ti.chop(HIGH, LOW, CLOSE, talib=True)
        row_104 = float.fromhex("0x1.c697f2d199c37p+5")
    elif route == "vortex":
        floating = floating.with_columns(pl.Series("range", talib.TRANGE(high, low, close)))
        span = pl.col("range").rolling_sum(14)
        positive = (HIGH - LOW.shift()).abs().rolling_sum(14)
        negative = (LOW - HIGH.shift()).abs().rolling_sum(14)
        reference = pl.struct((positive / span).alias("VTXP_14"), (negative / span).alias("VTXM_14"))
        public = ti.vortex(HIGH, LOW, CLOSE)
        row_104 = {"VTXP_14": 17 / 16, "VTXM_14": 99 / 112}
    else:
        floating = floating.with_columns(pl.Series("mid", talib.MEDPRICE(high, low)))
        threshold = pl.col("mid").rolling_mean(6)
        complete = (HIGH.is_finite() & LOW.is_finite()).fill_null(False).cast(pl.UInt32).rolling_sum(6) == 6
        reference = pl.when(CLOSE.is_finite() & complete).then(pl.when(CLOSE > threshold).then(1).otherwise(-1))
        public = ti.ttm_trend(HIGH, LOW, CLOSE)
        row_104 = -1
    for engine in ENGINES:
        expected = floating.lazy().select(reference.alias("result")).collect(engine=engine)
        actual = wide.lazy().select(public.alias("result")).collect(engine=engine)
        assert_frame_equal(actual, expected, check_exact=True)
        if extreme and POLARS_21 and engine != "in-memory":
            assert actual.item(104, 0) == row_104


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
@pytest.mark.parametrize("extreme", [False, True], ids=["partial", "extreme"])
def test_native_bbands_preserves_endpoint_deviation_and_squeeze_thresholds(dtype: pl.DataType, extreme: bool) -> None:
    talib = pytest.importorskip("talib")
    values = _prices("close", dtype, extreme)
    close = pl.Series("close", values["close"], dtype=dtype)
    frame = _as_floats(values).with_columns(close)
    floating = np.fromiter((np.nan if item is None else float(item) for item in values["close"]), dtype=np.float64)
    midpoint = pl.Series("mid", talib.SMA(floating, timeperiod=5))
    deviation = close.rolling_std(window_size=5, min_samples=5, ddof=0)
    lower, upper = midpoint - 2 * deviation, midpoint + 2 * deviation
    width = upper - lower
    reference = pl.DataFrame(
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
    for engine in ENGINES:
        actual = (
            frame.lazy().select(ti.bbands(CLOSE, talib=False).alias("result")).collect(engine=engine).unnest("result")
        )
        assert_frame_equal(actual, reference, check_exact=True)
    if not (extreme and dtype == pl.UInt128):
        return
    assert reference["BBP_5_2.0"][15:79].null_count() == (64 if pl.__version__ == "1.41.1" else 0)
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
