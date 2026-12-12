"""Independent finite-window regressions for Vortex, CHOP, and TTM Trend."""

import math
from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product

from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports

EngineName = Literal["auto", "streaming", "in-memory"]
PRICES = ("high", "low", "close")
ENGINES: tuple[EngineName, ...] = ("auto", "streaming", "in-memory")
PLAIN = (103.0, 97.0, 99.0)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("route", ["vortex", "chop", "ttm"])
def test_six_positive_bars_forget_expired_spikes(route: str, engine: EngineName) -> None:
    """A valid positive tape must recover once both transients leave."""
    tail = [(127.0, 122.0, 125.0), (113.0, 106.0, 111.0), (103.0, 93.0, 97.0)] if route == "vortex" else [PLAIN] * 3
    close = 99.0 if route == "vortex" else 100.0
    rows = [PLAIN, (2.0**127, 97.0, close), (2.0**57, 97.0, close), *tail]
    frame = pl.DataFrame(rows, schema=PRICES, orient="row")
    expressions = {
        "vortex": ti.vortex(*PRICES, length=2),
        "chop": ti.chop(*PRICES, length=2, talib=True),
        "ttm": ti.ttm_trend(*PRICES, length=2),
    }
    expected = {
        "vortex": {"VTXP_2": float(Fraction(12, 37)), "VTXM_2": float(Fraction(41, 37))},
        "chop": 100.0,
        "ttm": -1,
    }[route]
    assert frame.tail(3).lazy().select(expressions[route]).collect(engine=engine).item(-1, 0) == expected
    assert frame.lazy().select(expressions[route]).collect(engine=engine).item(-1, 0) == expected


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("length", [3, 5, 6, 7, 9, 14, 56])
def test_ttm_constant_midpoint_uses_true_division(length: int, engine: EngineName) -> None:
    """Check the two rounds and reject multiplication by a rounded inverse."""
    price = next(
        cents / 100
        for cents in range(1, 1000)
        if (cents / 100 > float(Fraction(float(Fraction(cents / 100) * length)) / length))
        != (cents / 100 > float(Fraction(float(Fraction(cents / 100) * length)) * Fraction(float(Fraction(1, length)))))
    )
    summed = float(Fraction(price) * length)
    threshold = float(Fraction(summed) / length)
    reciprocal = float(Fraction(summed) * Fraction(float(Fraction(1, length))))
    assert (price > threshold) != (price > reciprocal)

    mid = ti.hl2("high", "low")
    trend = ti.ttm_trend(*PRICES, length=length)
    for test_close, expected in (
        (price, 1 if price > threshold else -1),
        (threshold, -1),
        (math.nextafter(threshold, math.inf), 1),
    ):
        closes = [price] * (length - 1) + [test_close]
        bars = pl.DataFrame({"group": [0] * length, "high": [price] * length, "low": [price] * length, "close": closes})
        plans = [
            bars.lazy().select(mid.alias("mid"), trend.alias("flag")),
            bars.lazy()
            .group_by("group")
            .agg(mid.alias("mid"), trend.alias("flag"))
            .drop("group")
            .explode("mid", "flag"),
        ]
        for plan in plans:
            observed = plan.collect(engine=engine)
            assert observed.schema == {"mid": pl.Float64, "flag": pl.Int32}
            assert observed["mid"].to_list() == [price] * length
            assert observed["flag"].to_list() == [None] * (length - 1) + [expected]


@pytest.mark.parametrize(("drift", "offset"), list(product((-1, 0, 1), repeat=2)))
def test_vortex_signed_prefix_dependency(drift: int, offset: int) -> None:
    """Compare rows whose sources exist in both domains."""
    bars = pl.DataFrame([(12.0 + i, 8.0 + i, 10.0 + i) for i in range(8)], schema=PRICES, orient="row")
    expr = ti.vortex(*PRICES, length=2, drift=drift, offset=offset)
    for cutoff in (3, 4, 7):
        prefix = bars.head(cutoff).select(expr).to_series().to_list()
        full = bars.select(expr).to_series().to_list()
        common = min(cutoff, cutoff + offset - max(0, -drift))

        def words(rows: list[dict[str, float | None]]) -> list[tuple[str | None, ...]]:
            return [tuple(value.hex() if value is not None else None for value in row.values()) for row in rows]

        assert words(prefix[:common]) == words(full[:common])
    if (drift, offset) == (-1, 0):
        assert bars.head(3).select(expr).item(2, 0) == {"VTXP_2": None, "VTXM_2": None}
        assert bars.head(4).select(expr).item(2, 0) == {"VTXP_2": 0.75, "VTXM_2": 1.25}


def test_vortex_drift_zero_crop_preserves_joint_c_start() -> None:
    """The lag row alone does not preserve joint C initialization."""
    pytest.importorskip("talib")
    bars = pl.DataFrame([(12, 8, 10), (None, 8, 10), (14, 10, 12), (15, 11, 13)], schema=PRICES, orient="row")
    tr = ti.true_range(*PRICES)
    vortex = ti.vortex(*PRICES, length=2, drift=0)
    full = bars.select(tr, vortex)
    crop = bars.slice(1).select(tr, vortex)
    assert full.to_series().tail(2).to_list() == [4.0, 4.0]
    assert math.isnan(crop.item(-2, 0)) and crop.item(-1, 0) == 4.0
    assert full.item(-1, 1) == {"VTXP_2": 1.0, "VTXM_2": 1.0}
    assert all(math.isnan(value) for value in crop.item(-1, 1).values())


@pytest.mark.parametrize("nan_gap", [False, True])
@pytest.mark.parametrize("atr_length", [1, 2])
def test_native_chop_uses_realized_atr_history(nan_gap: bool, atr_length: int) -> None:
    """Compare conditioned ATR windows across native gap and restart inputs."""
    gap = float("nan") if nan_gap else None
    expr = ti.chop(*PRICES, length=2, atr_length=atr_length, ln=True)
    atr = ti.atr(*PRICES, length=atr_length, talib=False)
    outputs = []
    for high in (15.0, 25.0):
        bars = pl.DataFrame(
            {"high": [12.0, high, 12.0, 12.0, 12.0], "low": [8.0] * 5, "close": [10.0, gap, gap, 10.0, 10.0]}
        )
        if atr_length > 1:
            bars = pl.concat([bars, bars.tail(2), bars.tail(2)])
        actual = bars.select(expr).item(-1, 0)
        terms = bars.select(atr).to_series().tail(2).to_list()
        summed = float(sum(map(Fraction, terms)))
        expected = 100 * (math.log(summed) - math.log(4.0)) / math.log(2.0)
        assert actual == pytest.approx(expected, abs=1e-12, rel=0)
        outputs.append((terms, actual))
    if atr_length == 1:
        assert [terms for terms, _ in outputs] == [[7.0, 4.0], [17.0, 4.0]]
        assert outputs[0] != outputs[1]
    else:
        assert all(math.isfinite(actual) for _, actual in outputs)


@pytest.mark.parametrize("offset", [-2, 0, 2])
@pytest.mark.parametrize("route", ["chop", "ttm"])
def test_floating_trend_signed_offsets(offset: int, route: str) -> None:
    """Signed output shifts preserve the original observation horizon."""
    bars = pl.DataFrame([(120.0 + i, 80.0 + i, 99.0 + i) for i in range(12)], schema=PRICES, orient="row")
    indicator = ti.chop if route == "chop" else ti.ttm_trend
    base = bars.select(indicator(*PRICES, length=3)).to_series()
    shifted = indicator(*PRICES, length=3, offset=offset)
    assert bars.select(shifted).to_series().equals(base.shift(offset))
    compared = min(8, 8 + offset)
    assert bars.head(8).select(shifted).head(compared).equals(bars.select(shifted).head(compared))


def test_ttm_overflow_of_partial_sums_recovers_subnormal_residual() -> None:
    """Distinguish intermediate overflow from overflow of the exact sum."""
    import sys

    maximum = sys.float_info.max
    tiny = float.fromhex("0x0.0000000000001p-1022")
    mids = [maximum / 2] * 4 + [-maximum / 2] * 4 + [16 * tiny]
    assert float(sum(map(Fraction, mids))) == 16 * tiny
    bars = pl.DataFrame({"high": mids, "low": mids, "close": mids[:-1] + [2 * tiny]})
    assert bars.select(ti.ttm_trend(*PRICES, length=9)).item(-1, 0) == -1
    for sign in (1, -1):
        flat = pl.DataFrame({"high": [sign * 9e307] * 6, "low": [sign * 7e307] * 6, "close": [sign * 8.5e307] * 6})
        assert flat.select(ti.ttm_trend(*PRICES, length=6)).item(-1, 0) == (-1 if sign > 0 else 1)


def _round_binary32(exact: Fraction) -> float:
    """Round using exact distances to adjacent Float32 candidates."""
    largest = Fraction(float(np.finfo(np.float32).max))
    if abs(exact) >= largest + 2**103:
        return math.copysign(math.inf, exact)
    if abs(exact) > largest:
        return math.copysign(float(largest), exact)
    estimate = np.float32(float(exact))
    with np.errstate(over="ignore"):
        candidates = (
            estimate,
            np.nextafter(estimate, np.float32(-math.inf)),
            np.nextafter(estimate, np.float32(math.inf)),
        )
    finite = [value for value in candidates if np.isfinite(value)]
    chosen = min(finite, key=lambda value: (abs(exact - Fraction(float(value))), int(value.view(np.uint32)) & 1))
    return float(chosen)


def _round_binary64(exact: Fraction) -> float:
    """Permit IEEE overflow in the independent rational reference."""
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


@pytest.mark.parametrize("mode", ENGINES)
def test_window_indicators_group_scan_rechunk_and_append(mode: EngineName, tmp_path: Path) -> None:
    """Require the same determinate words across materialization topologies."""
    prices = [90.0 + row % 17 + row % 3 for row in range(208)]
    high = [price + 4 for price in prices]
    high[5:7] = [2.0**127, 2.0**57]
    frame = pl.DataFrame({"high": high, "low": [price - 3 for price in prices], "close": prices}).with_row_index("key")
    exprs = [ti.vortex(*PRICES), ti.chop(*PRICES), ti.ttm_trend(*PRICES)]
    full = frame.lazy().select("key", *exprs).collect(engine=mode)
    for cutoff in (105, 106, 119):
        prefix = frame.head(cutoff).lazy().select("key", *exprs).collect(engine=mode)
        assert_frame_equal(prefix, full.head(cutoff), check_exact=True)
    crop = frame.slice(81).lazy().select("key", *exprs).collect(engine=mode)
    assert_frame_equal(crop.slice(15), full.slice(96), check_exact=True)

    chunked = pl.concat([frame.head(15), frame.slice(15, 80), frame.slice(95)], rechunk=False)
    assert_frame_equal(chunked.lazy().select("key", *exprs).collect(engine=mode), full, check_exact=True)
    grouped = pl.concat([chunked.with_columns(pl.lit(key).alias("group")) for key in (1, 2)])
    scan = tmp_path / "bars.parquet"
    grouped.write_parquet(scan, row_group_size=32)
    key_names = full.columns
    result = (
        pl.scan_parquet(scan)
        .group_by("group")
        .agg("key", *exprs)
        .explode(*key_names)
        .sort("group", "key")
        .collect(engine=mode)
    )
    for key in (1, 2):
        assert_frame_equal(result.filter(pl.col("group") == key).drop("group"), full, check_exact=True)


def test_vortex_shifted_price_expressions_have_composed_horizon() -> None:
    """A leading price expression moves the observable boundary."""
    frame = pl.DataFrame([(12.0 + row, 8.0 + row, 10.0 + row) for row in range(9)], schema=PRICES, orient="row")
    expr = ti.vortex(pl.col("high").shift(-1), "low", "close", length=2, drift=-1, offset=1)
    first = frame.head(6).select(expr)
    final = frame.select(expr)
    assert_frame_equal(first.head(5), final.head(5), check_exact=True)
    assert first.row(5) != final.row(5)


def test_ttm_threshold_neighbors_round_sum_then_mean() -> None:
    """The six-word witness distinguishes two rounding stages from one."""
    mids = [
        float.fromhex("0x" + word)
        for word in (
            "1.0ad5e47f81f1fp+7",
            "1.2940714983218p+7",
            "1.0085b16359c1ap+7",
            "1.65a320046e329p+7",
            "1.2d01ca6fbbd6ep+7",
            "1.d75b77295d262p+6",
        )
    ]
    exact = sum(map(Fraction, mids))
    threshold = float(Fraction(float(exact)) / 6)
    once = float(exact / 6)
    assert threshold.hex() == "0x1.1dd27233893d9p+7" and once == math.nextafter(threshold, math.inf)
    for close, flag in [(threshold, -1), (once, 1), (math.nextafter(once, math.inf), 1)]:
        frame = pl.DataFrame(
            {"high": [220.0] * 6, "low": [2 * mid - 220 for mid in mids], "close": mids[:-1] + [close]}
        )
        for mode in ENGINES:
            actual = frame.lazy().select(ti.ttm_trend(*PRICES)).collect(engine=mode).to_series().to_list()
            assert actual == [None] * 5 + [flag]


def test_float32_public_promotions_and_thresholds() -> None:
    """Retain Float32 movements and the bindings' declared output types."""
    data = pl.DataFrame(
        {
            "high": [1.0, np.float32(1 + 2**-23), np.float32(1 + 2**-22)],
            "low": [0.0, 0.0, 0.0],
            "close": [0.5, 0.5, 0.5],
        },
        schema=dict.fromkeys(PRICES, pl.Float32),
    )
    expected_vortex = pl.Float64 if Imports["talib"] else pl.Float32
    assert data.select(ti.vortex(*PRICES, length=2)).unnest("VTX_2").dtypes == [expected_vortex] * 2
    assert data.select(ti.chop(*PRICES, length=2)).to_series().dtype == pl.Float64

    mids = [float(np.float32(1 + 2**-23)), float(np.float32(1 + 2**-22))]
    for close_dtype in (pl.Float32, pl.Float64):
        frame = pl.DataFrame(
            {
                "high": pl.Series(mids, dtype=pl.Float32),
                "low": pl.Series(mids, dtype=pl.Float32),
                "close": pl.Series(mids, dtype=close_dtype),
            }
        )
        result = frame.select(ti.ttm_trend(*PRICES, length=2)).to_series()
        assert result.dtype == pl.Int32 and result.to_list() == [None, 1 if Imports["talib"] else -1]


def test_public_exception_classes_and_large_empty_windows() -> None:
    """Keep overflow-produced thresholds distinct from invalid source rows."""
    large = 1e308
    bars = pl.DataFrame(
        {
            "high": [large, -large, 5.0, 5.0, math.nan, 5.0, 5.0],
            "low": [large, -large, 3.0, 3.0, 3.0, 3.0, 3.0],
            "close": [large, -large, 4.0, 5.0, 4.0, 4.0, 5.0],
        }
    )
    assert bars.select(ti.ttm_trend(*PRICES, length=2)).to_series().to_list() == [None, -1, 1, 1, None, None, 1]
    flat = pl.DataFrame(dict.fromkeys(PRICES, [1.0] * 5))
    assert math.isnan(flat.select(ti.chop(*PRICES, length=2)).item(-1, 0))
    assert all(math.isnan(value) for value in flat.select(ti.vortex(*PRICES, length=2)).item(-1, 0).values())
    for route in (ti.vortex, ti.chop, ti.ttm_trend):
        expr = route(*PRICES, length=10**9)
        assert flat.head(0).select(expr).height == 0
        assert flat.head(2).select(expr).height == 2


@pytest.mark.parametrize("ln", [False, True])
@pytest.mark.parametrize("length", [2, 7, 14, 56])
def test_chop_conditioned_chain_and_high_precision_bound(ln: bool, length: int) -> None:
    """Keep the original log chain shape after rounding each ATR window."""
    from decimal import Decimal as Dec
    from decimal import localcontext as ctx

    frame = pl.DataFrame(
        [(150.0 + row / 9, 100.0 - row / 19, 125.0 + row / 13) for row in range(72)],
        schema=PRICES,
        orient="row",
    )
    scale = 123.75
    atr = frame.select(ti.atr(*PRICES, length=1, talib=False)).to_series().to_list()
    sums: list[float | None] = []
    spans: list[float | None] = []
    for row in range(frame.height):
        if row < length - 1:
            sums.append(None)
            spans.append(None)
        else:
            start = row - length + 1
            values = atr[start : row + 1]
            sums.append(math.nan if any(math.isnan(value) for value in values) else float(sum(map(Fraction, values))))
            spans.append(max(frame["high"][start : row + 1]) - min(frame["low"][start : row + 1]))
    staged = pl.DataFrame({"sum": sums, "span": spans})
    a, w, base, duration = pl.col("sum").log(), pl.col("span").log(), pl.lit(10.0).log(), pl.lit(float(length)).log()
    expected = scale * (a - w) / duration if ln else scale * (a / base - w / base) / (duration / base)
    public = ti.chop(*PRICES, length=length, ln=ln, scalar=scale)
    projected = frame.select(public).to_series()
    assert projected.equals(staged.select(expected).to_series())
    with ctx() as context:
        context.prec = 100
        for total, width, actual in zip(sums, spans, projected.to_list(), strict=True):
            if total is None or width is None or not math.isfinite(total):
                continue
            log_a, log_w, log_l = Dec(total).ln(), Dec(width).ln(), Dec(length).ln()
            high_precision = float(Dec(scale) * (log_a - log_w) / log_l)
            bound = 16 * 2**-53 * scale * float((1 + abs(log_a) + abs(log_w)) / log_l) + 4 * math.ulp(high_precision)
            assert abs(actual - high_precision) <= bound


def test_vortex_rounds_each_sum_before_dividing() -> None:
    """A half-ULP in the movement sum must not flow through the ratio."""
    small = 2.0**-53
    bars = pl.DataFrame([(0.0, 0.0, 0.0), (1.0, 0.0, 1.0), (small, -1.0, 0.0)], schema=PRICES, orient="row")
    staged = 1.0 / 3.0
    assert float((Fraction(1) + Fraction(small)) / 3) == math.nextafter(staged, math.inf)
    for mode in ENGINES:
        result = bars.lazy().select(ti.vortex(*PRICES, length=2)).collect(engine=mode).item(-1, 0)
        assert result["VTXP_2"].hex() == staged.hex()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("float_close", [False, True], ids=["decimal-close", "float-close"])
def test_decimal_ttm_recovers_after_expired_terms(engine: EngineName, float_close: bool) -> None:
    """A supported Decimal midpoint entering a Float64 mean forgets expired terms."""
    dtype = pl.Decimal(38, 32)
    with localcontext() as context:
        context.prec = 60
        prices = [Decimal(value).scaleb(-32) for value in (100, 2**117, 2**47, 100, 100, 100, 100, 100)]
    represented = list(map(float, prices))
    frame = pl.DataFrame(
        {
            "high": pl.Series(prices, dtype=dtype),
            "low": pl.Series(prices, dtype=dtype),
            "close": pl.Series(represented, dtype=pl.Float64) if float_close else pl.Series(prices, dtype=dtype),
        }
    )
    mid = ti.hl2("high", "low")
    query = frame.lazy().select(
        mid.rolling_mean(1).alias("mid"),
        ti.ttm_trend(*PRICES, length=2).alias("flag"),
    )
    result = query.collect(engine=engine)
    assert query.collect_schema() == result.schema == {"mid": pl.Float64, "flag": pl.Int32}
    assert [value.hex() for value in result["mid"]] == [value.hex() for value in represented]
    thresholds = [float(Fraction(float(Fraction(a) + Fraction(b))) / 2) for a, b in zip(represented, represented[1:])]
    assert [value.hex() for value in thresholds[3:]] == ["0x1.4484bfeebc2a0p-100"] * 4
    expected = [
        None,
        *(1 if close > threshold else -1 for close, threshold in zip(represented[1:], thresholds, strict=True)),
    ]
    assert expected == [None, 1, -1, -1, -1, -1, -1, -1]
    assert result["flag"].to_list() == expected
    if float_close:
        recovered_threshold = thresholds[-1]
        for test_close, flag in ((recovered_threshold, -1), (math.nextafter(recovered_threshold, math.inf), 1)):
            tweaked = frame.with_columns(pl.Series("close", represented[:-1] + [test_close], dtype=pl.Float64))
            assert tweaked.lazy().select(ti.ttm_trend(*PRICES, length=2)).collect(engine=engine).item(-1, 0) == flag


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("length", [1, 2])
@pytest.mark.parametrize("route", ["vortex", "ttm_trend"])
@pytest.mark.parametrize("literal", [False, True], ids=["first", "literal"])
def test_scalar_prices_preserve_group_broadcast(route: str, literal: bool, length: int, engine: EngineName) -> None:
    """Scalar price expressions retain the parent group cardinality."""
    if Imports["talib"]:
        pytest.skip("The native scalar witness has no C provider callback")
    bars = pl.DataFrame(
        {
            "g": [0, 0, 1, 1, 1],
            "high": [12.0, 13.0, 14.0, 15.0, 16.0],
            "low": [8.0, 9.0, 10.0, 11.0, 12.0],
            "close": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    )
    prices = tuple(map(pl.lit, (12.0, 8.0, 10.0))) if literal else tuple(pl.col(name).first() for name in PRICES)
    expr = getattr(ti, route)(*prices, length=length)
    plan = bars.lazy().select(expr.over("g"))
    result = plan.collect(engine=engine)
    assert plan.collect_schema() == result.schema
    if route == "ttm_trend":
        assert result.schema == {f"TTM_TRND_{length}": pl.Int32}
        assert result.to_series().to_list() == ([-1] if length == 1 else [None]) * 5
    else:
        fields = {f"VTXP_{length}": pl.Float64, f"VTXM_{length}": pl.Float64}
        assert result.schema == {f"VTX_{length}": pl.Struct(fields)}
        assert result.to_series().to_list() == [dict.fromkeys(fields)] * 5


@pytest.mark.parametrize("engine", ENGINES)
def test_ttm_strict_binary64_tie_and_staged_period_three(engine: EngineName) -> None:
    """Keep both rounding stages before strict comparison against the typed close."""
    lower, upper = 1 + 2.0**-52, 1 + 2 * 2.0**-52
    tie = pl.DataFrame(dict.fromkeys(PRICES, [lower, upper]))
    expr = ti.ttm_trend(*PRICES, length=2)
    assert tie.lazy().select(expr).collect(engine=engine).to_series().to_list() == [None, -1]
    assert (
        tie.with_columns(pl.Series("close", [lower, math.nextafter(upper, math.inf)]))
        .lazy()
        .select(expr)
        .collect(engine=engine)
        .item(-1, 0)
        == 1
    )
    mids = [1.0, 2.0**-53, 0.0]
    summed = float(sum(map(Fraction, mids)))
    quotient = float(Fraction(summed) / 3)
    assert quotient.hex() == "0x1.5555555555555p-2"
    for close, flag in ((quotient, -1), (math.nextafter(quotient, math.inf), 1)):
        frame = pl.DataFrame({"high": mids, "low": mids, "close": [1.0, 1.0, close]})
        assert frame.lazy().select(ti.ttm_trend(*PRICES, length=3)).collect(engine=engine).item(-1, 0) == flag


def test_nondyadic_float32_public_reductions() -> None:
    """Grade emitted words using represented upstream terms and independent sums."""
    from polars_ti.utils._price import price_difference

    high, low, close = map(pl.col, PRICES)
    frame = pl.DataFrame(
        {
            "high": [11.21, 12.34, 11.58, 13.43, 12.25],
            "low": [8.37, 9.97, 9.48, 11.35, 10.13],
            "close": [10.07, 11.21, 10.02, 12.42, 11.12],
        },
        schema=dict.fromkeys(PRICES, pl.Float32),
    )
    positive = price_difference(high, low.shift(), absolute=True)
    negative = price_difference(low, high.shift(), absolute=True)
    terms = frame.select(
        positive.alias("p"),
        negative.alias("m"),
        ti.true_range(high, low, close).alias("tr"),
        ti.atr(high, low, close, length=1, talib=False).alias("atr"),
        ti.hl2(high, low).alias("mid"),
    )

    def sum_words(name: str) -> pl.Series:
        series = terms[name]
        round_to = _round_binary32 if series.dtype == pl.Float32 else _round_binary64
        values: list[float | None] = [None, None]
        for start in range(terms.height - 1):
            if start == 0:
                continue
            values.append(round_to(sum(map(Fraction, series.slice(start, 2)), Fraction(0))))
        return pl.Series(name, values, dtype=series.dtype)

    stage = frame.with_columns([sum_words(name) for name in ("p", "m", "tr", "atr", "mid")])
    ratio = stage.select((pl.col("p") / pl.col("tr")).alias("VTXP_2"), (pl.col("m") / pl.col("tr")).alias("VTXM_2"))
    actual = frame.select(ti.vortex(*PRICES, length=2)).unnest("VTX_2")
    assert_frame_equal(actual.slice(2), ratio.slice(2), check_exact=True)

    log_ten = pl.lit(10.0).log()
    width = high.rolling_max(2) - low.rolling_min(2)
    formula = 100.0 * (pl.col("atr").log() / log_ten - width.log() / log_ten) / (pl.lit(2.0).log() / log_ten)
    expected_chop = stage.select(formula.alias("value"))
    assert_frame_equal(
        frame.select(ti.chop(*PRICES, length=2).alias("value")).slice(2), expected_chop.slice(2), check_exact=True
    )

    summed = stage["mid"][-1]
    round_to = _round_binary64 if Imports["talib"] else _round_binary32
    threshold = round_to(Fraction(summed) / 2)
    test_close = float(np.float32(threshold))
    next_price = float(np.nextafter(np.float32(test_close), np.float32(math.inf)))
    for price in (test_close, next_price):
        bars = frame.with_columns(pl.Series("close", frame["close"].head(4).to_list() + [price], dtype=pl.Float32))
        expected = 1 if price > threshold else -1
        assert bars.select(ti.ttm_trend(*PRICES, length=2)).item(-1, 0) == expected


@pytest.mark.parametrize("route", [ti.vortex, ti.ttm_trend], ids=["vortex", "ttm_trend"])
@pytest.mark.parametrize("scalar", [False, True], ids=["row", "scalar"])
def test_schema_dependent_prices_keep_window_shape(route: Callable[..., pl.Expr], scalar: bool) -> None:
    """Preserve cardinality when price expression metadata needs the input schema."""
    frame = pl.LazyFrame(
        {
            "g": [0, 0, 1, 1, 1],
            "high": [12.0, 13.0, 14.0, 15.0, 16.0],
            "low": [8.0, 9.0, 10.0, 11.0, 12.0],
            "close": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    )
    columns = tuple(map(pl.col, PRICES))
    prices = tuple(column.first() for column in columns) if scalar else columns
    typed = tuple(
        pl.when(pl.dtype_of(column).matches(cs.by_dtype(pl.Float64))).then(price).otherwise(price.cast(pl.Float64))
        for column, price in zip(columns, prices, strict=True)
    )
    expected, actual = route(*prices, length=2), route(*typed, length=2)
    for left, right in (
        (frame.select(expected), frame.select(actual)),
        (frame.select(expected.over("g")), frame.select(actual.over("g"))),
        (frame.group_by("g").agg(expected).sort("g"), frame.group_by("g").agg(actual).sort("g")),
    ):
        assert left.collect_schema() == right.collect_schema()
        try:
            reference = left.collect()
        except pl.exceptions.ShapeError as error:
            with pytest.raises(pl.exceptions.ShapeError) as actual_error:
                right.collect()
            assert str(actual_error.value) == str(error)
        else:
            result = right.collect()
            assert right.collect_schema() == result.schema
            assert_frame_equal(result, reference, check_exact=True)


def _selector_prices(positional: bool) -> tuple[pl.Expr, ...]:
    if positional:
        return tuple(pl.nth(index) for index in (1, 2, 3))
    return tuple(cs.by_name(name).as_expr() for name in PRICES)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("route", [ti.vortex, ti.ttm_trend], ids=["vortex", "ttm_trend"])
@pytest.mark.parametrize("scalar", [False, True], ids=["row", "scalar"])
@pytest.mark.parametrize("positional", [True, False], ids=["nth", "named"])
def test_selector_prices_keep_window_shape(
    positional: bool, scalar: bool, route: Callable[..., pl.Expr], engine: EngineName
) -> None:
    """Resolve price selectors with the real schema and preserve group shape."""
    frame = pl.LazyFrame(
        {
            "g": [0, 0, 1, 1, 1],
            "high": [12.0, 13.0, 14.0, 15.0, 16.0],
            "low": [8.0, 9.0, 10.0, 11.0, 12.0],
            "close": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    )
    columns, selectors = tuple(map(pl.col, PRICES)), _selector_prices(positional)
    if scalar:
        columns = tuple(column.first() for column in columns)
        selectors = tuple(selector.first() for selector in selectors)
    expected, actual = route(*columns, length=1), route(*selectors, length=1)
    for left, right in (
        (frame.select(expected), frame.select(actual)),
        (frame.select(expected.over("g")), frame.select(actual.over("g"))),
        (frame.group_by("g").agg(expected).sort("g"), frame.group_by("g").agg(actual).sort("g")),
    ):
        assert left.collect_schema() == right.collect_schema()
        try:
            reference = left.collect(engine=engine)
        except pl.exceptions.ShapeError as error:
            with pytest.raises(pl.exceptions.ShapeError) as actual_error:
                right.collect(engine=engine)
            assert str(actual_error.value) == str(error)
        else:
            result = right.collect(engine=engine)
            assert right.collect_schema() == result.schema
            assert_frame_equal(result, reference, check_exact=True)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("route", ["vortex", "ttm"])
@pytest.mark.parametrize("positional", [True, False], ids=["nth", "named"])
def test_selector_prices_forget_expired_spikes(positional: bool, route: str, engine: EngineName) -> None:
    """Selector-resolved vectors still require the exact rolling reducer."""
    tail = [(127.0, 122.0, 125.0), (113.0, 106.0, 111.0), (103.0, 93.0, 97.0)] if route == "vortex" else [PLAIN] * 3
    rows = [PLAIN, (2.0**127, 97.0, 100.0), (2.0**57, 97.0, 100.0), *tail]
    frame = pl.DataFrame({"g": [0] * len(rows), **dict(zip(PRICES, zip(*rows, strict=True), strict=True))})
    high_p, low_p, close_p = _selector_prices(positional)
    expected: dict[str, float] | int
    if route == "vortex":
        expression = ti.vortex(high_p, low_p, close_p, length=2)
        expected = {"VTXP_2": float(Fraction(12, 37)), "VTXM_2": float(Fraction(41, 37))}
    else:
        expression = ti.ttm_trend(high_p, low_p, close_p, length=2)
        expected = -1
    assert frame.lazy().select(expression.over("g")).collect(engine=engine).item(-1, 0) == expected


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("literal", [False, True])
def test_scalar_group_aggregation_uses_parent_output_kind(dtype: pl.DataType, literal: bool) -> None:
    """Keep scalar group outputs and the binding's original list or error paths."""
    prices = (
        tuple(pl.lit(value, dtype=dtype) for value in (12.0, 8.0, 10.0))
        if literal
        else tuple(pl.col(name).first() for name in PRICES)
    )
    frame = pl.DataFrame(
        {
            "g": [0, 0, 1, 1, 1],
            "high": [12.0, 13.0, 14.0, 15.0, 16.0],
            "low": [8.0, 9.0, 10.0, 11.0, 12.0],
            "close": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    ).cast(dict.fromkeys(PRICES, dtype))
    high_p, low_p, close_p = prices
    expr = ti.ttm_trend(high_p, low_p, close_p, length=1)
    agg = frame.lazy().group_by("g").agg(expr).sort("g")
    result = agg.collect()
    assert agg.collect_schema() == result.schema
    if Imports["talib"]:
        assert result.schema["TTM_TRND_1"] == pl.List(pl.Int32)
        assert result["TTM_TRND_1"].to_list() == [[-1], [-1]]
        with pytest.raises(pl.exceptions.ShapeError, match="expressions must have matching group lengths"):
            frame.lazy().select(expr.over("g")).collect()
    else:
        assert result.schema["TTM_TRND_1"] == pl.Int32
        assert result["TTM_TRND_1"].to_list() == [-1, -1]
        over = frame.lazy().select(expr.over("g"))
        assert over.collect().to_series().to_list() == [-1] * 5


def test_vortex_legs_independent_and_zero_denominator() -> None:
    """Verify VTXP/VTXM ordering, independent leg drift vs TR, and zero denominator."""
    bars = pl.DataFrame(
        {
            "high": [10.0, 14.0, 16.0, 15.0, 18.0],
            "low": [8.0, 9.0, 11.0, 12.0, 13.0],
            "close": [9.0, 12.0, 14.0, 13.0, 17.0],
        }
    )
    out = bars.select(ti.vortex(*PRICES, length=2, drift=2)).to_series()
    assert out.struct.fields == ["VTXP_2", "VTXM_2"]
    assert out.struct.field("VTXP_2")[0] is None and out.struct.field("VTXP_2")[1] is None
    # At row 3 (window rows 2, 3): drift=2 uses low[0]=8.0, low[1]=9.0 for VMP;
    # high[0]=10.0, high[1]=14.0 for VMM; TR still uses close.shift(1).
    vmp_sum = abs(16.0 - 8.0) + abs(15.0 - 9.0)
    vmm_sum = abs(11.0 - 10.0) + abs(12.0 - 14.0)
    tr_sum = max(16.0 - 11.0, abs(16.0 - 12.0), abs(11.0 - 12.0)) + max(15.0 - 12.0, abs(15.0 - 14.0), abs(12.0 - 14.0))
    assert out[3] == {"VTXP_2": vmp_sum / tr_sum, "VTXM_2": vmm_sum / tr_sum}

    flat = pl.DataFrame({"high": [5.0] * 4, "low": [5.0] * 4, "close": [5.0] * 4})
    flat_out = flat.select(ti.vortex(*PRICES, length=2)).to_series()
    assert math.isnan(flat_out[-1]["VTXP_2"]) and math.isnan(flat_out[-1]["VTXM_2"])


def test_chop_flat_width_scalar_and_longer_atr_lookback() -> None:
    """Verify CHOP log modes, custom scalar, flat width, offset, and atr_length > 1."""
    bars = pl.DataFrame(
        {
            "high": [12.0, 14.0, 16.0, 15.0, 18.0, 20.0, 19.0, 21.0],
            "low": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
            "close": [11.0, 13.0, 15.0, 14.0, 17.0, 18.0, 17.0, 19.0],
        }
    )
    for ln in (False, True):
        scale = 50.0
        out = bars.select(ti.chop(*PRICES, length=3, atr_length=2, ln=ln, scalar=scale, offset=1)).to_series()
        assert out.name == f"CHOP{'ln' if ln else ''}_3_2_50.0"
        assert out[:3].is_null().all()
        assert out[3:5].is_nan().all()
        assert out[5:].is_finite().all()
        atr_vals = bars.select(ti.atr(*PRICES, length=2, talib=False)).to_series().to_list()
        for row in range(5, bars.height):
            src = row - 1
            atr_total = float(sum(map(Fraction, atr_vals[src - 2 : src + 1])))
            span = max(bars["high"][src - 2 : src + 1]) - min(bars["low"][src - 2 : src + 1])
            expected = scale * (math.log(atr_total) - math.log(span)) / math.log(3.0)
            assert out[row] == pytest.approx(expected, rel=1e-13, abs=1e-12)
    flat = pl.DataFrame({"high": [10.0] * 5, "low": [10.0] * 5, "close": [10.0] * 5})
    assert math.isnan(flat.select(ti.chop(*PRICES, length=3)).item(-1, 0))


def test_ttm_earlier_missing_close_independent_of_midpoint_window() -> None:
    """Earlier missing close must not invalidate later TTM rows when high/low window is finite."""
    bars = pl.DataFrame(
        {
            "high": [12.0, 12.0, 12.0, 12.0, 12.0],
            "low": [8.0, 8.0, 8.0, 8.0, 8.0],
            "close": [11.0, None, math.nan, 11.0, 9.0],
        }
    )
    assert bars.select(ti.ttm_trend(*PRICES, length=3)).to_series().to_list() == [None, None, None, 1, -1]
    missing_high = bars.with_columns(pl.Series("high", [12.0, None, 12.0, 12.0, 12.0]))
    assert missing_high.select(ti.ttm_trend(*PRICES, length=3)).to_series().to_list() == [None, None, None, None, -1]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("use_talib", [False, True])
def test_ttm_overflow_signed_cancellation_preserves_small_magnitude(engine: EngineName, use_talib: bool) -> None:
    """Overflow cancellation must retain small-term magnitude across a half-ULP tie."""
    import sys

    half_max = sys.float_info.max / 2.0
    mids = [
        half_max,
        half_max,
        half_max,
        half_max,
        -half_max,
        -half_max,
        -half_max,
        -half_max,
        2.0**1014,
        2.0**961,
        math.nextafter(1.0, math.inf),
        -1.0,
        -0.5,
    ]
    exact_sum = float(sum(map(Fraction, mids), Fraction(0)))
    assert exact_sum.hex() == "0x1.0000000000000p+1014"
    threshold = float(Fraction(exact_sum) / 13)
    assert threshold.hex() == "0x1.3b13b13b13b14p+1010"
    above_close = float.fromhex("0x1.3b13b13b13b15p+1010")
    assert above_close == math.nextafter(threshold, math.inf)

    for final_close, expected in ((above_close, 1), (threshold, -1)):
        bars = pl.DataFrame({"high": mids, "low": mids, "close": [*mids[:-1], final_close]})
        actual = (
            bars.lazy().select(ti.ttm_trend(*PRICES, length=13, talib=use_talib)).collect(engine=engine).item(-1, 0)
        )
        assert actual == expected
