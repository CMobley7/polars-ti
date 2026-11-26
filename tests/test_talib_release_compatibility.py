"""Compatibility of accelerated price adapters with the shipped TA-Lib release."""

from importlib.metadata import version

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.maps import Imports

pytestmark = pytest.mark.skipif(not Imports["talib"], reason="requires the genuine optional binding")


def test_packaged_binding_distinguishes_distribution_and_module_versions() -> None:
    import talib

    identity = version("TA-Lib"), talib.__version__, talib.__ta_version__.split()[0]
    assert identity in {("0.8.0", "0.8.0", b"0.8.1"), ("0.8.3.post1", "0.8.3", b"0.8.3")}


@pytest.mark.parametrize("precision", [4, 8])
@pytest.mark.parametrize("name", ["EMA", "RSI", "KAMA"])
def test_automatic_stabilization_matches_period_specific_fixed_delay(name: str, precision: int) -> None:
    import talib
    from talib import abstract

    if not hasattr(talib, f"UNSTABLE_AUTO_PREC_{precision}"):
        pytest.skip("this wheel provides fixed unstable periods only")
    changes = [8, 2, 5, 1, 6, 1, 8, 2] * 38
    frame = pl.DataFrame({"p": changes, "h": [v + 4 for v in changes], "l": [v - 1 for v in changes]})
    frame = frame.with_columns(pl.lit(7, pl.Int64).alias("volume"))
    outputs = {
        "EMA": [
            *ti.tsi("p", 1, 3, 1),
            ti.zlma("p", 3),
            ti.ema("p", 3, gap_policy="restart"),
            ti.efi("p", "volume", 3),
            ti.thermo("h", "l", 3, mamode="ema"),
            ti.smc("p", "h", "l", "p", abr_length=1, vol_length=3, mamode="ema"),
        ],
        "RSI": [ti.rsi("p", 3)],
        "KAMA": [ti.kama("p", 3, gap_policy="restart")],
    }[name]
    original = talib.get_unstable_period(name)
    try:
        talib.set_unstable_period(name, 0)
        function = abstract.Function(name)
        function.set_parameters({"timeperiod": 3})
        stable = function.lookback
        automatic = getattr(talib, f"UNSTABLE_AUTO_PREC_{precision}")
        talib.set_unstable_period(name, automatic)
        lookback = function.lookback
        assert lookback == {"EMA": (17, 31), "RSI": (33, 60), "KAMA": (103, 203)}[name][precision == 8]
        direct = getattr(talib, name)(np.asarray(changes, dtype=np.float64), timeperiod=3)
        assert np.flatnonzero(np.isfinite(direct))[0] == lookback
        automatic_result = frame.select(outputs)
        talib.set_unstable_period(name, lookback - stable)
        fixed_result = frame.select(outputs)
        assert automatic_result.schema == fixed_result.schema
        assert automatic_result.equals(fixed_result)
    finally:
        talib.set_unstable_period(name, original)


@pytest.mark.parametrize("prices", [[4, 4, 4, 4, 5, 6, 7, 7, 7], [10, 11, 9, None, 8, 10, 9, 11, 8]])
def test_wide_accelerated_rsi_matches_centered_c_neutral_thresholds(prices: list[int | None]) -> None:
    import talib

    centered = np.asarray(prices, dtype=np.float64)
    expected = talib.RSI(centered, timeperiod=2)
    wide = pl.Series("p", [None if v is None else 2**63 + v for v in prices], dtype=pl.UInt64)
    result = wide.to_frame().select(ti.rsi("p", 2)).to_series()
    assert result.null_count() == 0
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=2e-15, atol=0)
    np.testing.assert_array_equal(result.to_numpy() < 30, expected < 30)
    neutral = 0.0 if talib.__ta_version__.split()[0] == b"0.8.1" else 50.0
    if None in prices:
        np.testing.assert_array_equal(expected[3:], np.full(len(prices) - 3, neutral))
    else:
        np.testing.assert_array_equal(expected[2:4], [neutral, neutral])


@pytest.mark.parametrize("matype", [0, 1])
def test_accelerated_mavp_respects_new_upper_boundary(matype: int) -> None:
    import talib

    values = np.arange(10_004, dtype=np.float64)
    periods = np.full_like(values, 2.0)
    frame = pl.DataFrame({"close": values, "periods": periods})
    result = frame.select(ti.mavp("close", "periods", max_period=10_000, matype=matype)).to_series().to_numpy()
    assert np.isnan(result[:9999]).all()
    np.testing.assert_array_equal(result[9999:], values[9999:] - 0.5)
    if talib.__ta_version__.split()[0] == b"0.8.1":
        legacy = frame.select(ti.mavp("close", "periods", max_period=10_001, matype=matype)).to_series().to_numpy()
        assert np.isnan(legacy[:10_000]).all()
        np.testing.assert_array_equal(legacy[10_000:], values[10_000:] - 0.5)
    else:
        with pytest.raises(Exception, match="TA_BAD_PARAM") as direct:
            talib.MAVP(values, periods, minperiod=2, maxperiod=10_001, matype=matype)
        with pytest.raises(type(direct.value), match="TA_BAD_PARAM"):
            frame.select(ti.mavp("close", "periods", max_period=10_001, matype=matype))
    if matype == 0:
        native = frame.select(ti.mavp("close", "periods", max_period=10_001, talib=False)).to_series().to_numpy()
        assert np.isnan(native[:10_000]).all()
        np.testing.assert_array_equal(native[10_000:], values[10_000:] - 0.5)


@pytest.mark.parametrize("mode", ["sma", "wma", "trima"])
def test_ppo_zero_only_slow_window_after_fractional_values(mode: str) -> None:
    import talib

    prices = np.array([0.1, 0.2, 0.3, 0.4, 0.55, 0.33] * 4 + [0.0] * 20) * 10**8
    output = pl.DataFrame({"price": prices}).select(ti.ppo("price", 3, 7, 2, mamode=mode)).to_series()
    line = output.struct.unnest().to_series().to_numpy()
    direct = talib.PPO(prices, fastperiod=3, slowperiod=7, matype=getattr(talib.MA_Type, mode.upper()))
    np.testing.assert_array_equal(line, direct)
    if talib.__ta_version__.split()[0] != b"0.8.1":
        np.testing.assert_array_equal(line[-10:], np.zeros(10))


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("dtype", [pl.Float64, pl.UInt64])
@pytest.mark.parametrize("mode", ["ema", "sma", "wma", "trima", "midpoint", "kama", "unknown"])
def test_selected_ma_preserves_empty_period_diagnostics(mode: str, dtype: pl.DataType, engine: str) -> None:
    import talib

    kernel = getattr(talib, "EMA" if mode in ("kama", "unknown") else mode.upper())
    with pytest.raises(Exception, match="TA_BAD_PARAM") as direct:
        kernel(np.ones(1), timeperiod=100_001)
    frame = pl.Series("close", [], dtype=dtype).to_frame().lazy()
    for expression in (ti.ma(mode, "close", length=100_001), ti.zlma("close", length=100_001, mamode=mode)):
        query = frame.select(expression)
        assert query.collect_schema().dtypes() == [pl.Float64]
        with pytest.raises(type(direct.value), match="TA_BAD_PARAM") as public:
            query.collect(engine=engine)
        assert str(public.value).splitlines()[0] == str(direct.value).splitlines()[0]
    for expression in (ti.ma(mode, "close", length=100_000), ti.zlma("close", length=100_000, mamode=mode)):
        result = frame.select(expression).collect(engine=engine)
        assert result.shape == (0, 1) and result.dtypes == [pl.Float64]


@pytest.mark.parametrize("unstable", [0, 2])
def test_loaded_core_governs_wide_updates_and_restart_publication(unstable: int) -> None:
    import talib

    variations = [0, 5, 1, 2, 3, 4, 7, 0, 2]
    frame = pl.DataFrame({"close": pl.Series([2**63 + x for x in variations], dtype=pl.UInt64)})
    changes = np.r_[np.nan, np.diff(variations)]
    before = {name: talib.get_unstable_period(name) for name in ("EMA", "KAMA", "RSI")}
    try:
        for name in before:
            talib.set_unstable_period(name, unstable)
        with np.errstate(invalid="ignore", divide="ignore"):
            direct = 100 * talib.EMA(changes, 2) / talib.EMA(np.abs(changes), 2)
        output = frame.select(ti.tsi("close", 1, 2, 1))
        for signal in output:
            np.testing.assert_allclose(signal.to_numpy(), direct, rtol=1e-14, atol=0)
        flat = pl.Series("flat", [2**63] * len(variations), dtype=pl.UInt64)
        rsi = flat.to_frame().select(ti.rsi("flat", 2)).to_series()
        np.testing.assert_array_equal(rsi.to_numpy(), talib.RSI(np.zeros(len(variations)), timeperiod=2))
        for name, expr in (("EMA", ti.ema), ("KAMA", ti.kama)):
            real = np.asarray(variations, dtype=np.float64)
            result = pl.DataFrame({"close": real}).select(expr("close", 2, gap_policy="restart")).to_series()
            np.testing.assert_array_equal(result.to_numpy(), getattr(talib, name)(real, timeperiod=2))
    finally:
        for name, prior in before.items():
            talib.set_unstable_period(name, prior)


def test_python312_finite_ema_step_rounds_once() -> None:
    import math
    import sys
    from fractions import Fraction

    if sys.version_info >= (3, 13):
        pytest.skip("Python 3.13 and later provide math.fma")
    from polars_ti.utils._integer_momentum import _fused_step

    almost_one = math.nextafter(1.0, 0.0)
    tiny = math.ulp(0.0)
    for left, right, addend in (
        (almost_one, almost_one, -(almost_one * almost_one)),
        (1.0, 1.0, 2.0**-53),
        (almost_one, 2.0**64, -(2.0**64)),
        (-tiny, 0.5, 0.0),
        (-tiny, 1.5, tiny),
        (tiny, 1.5, 0.0),
        (-0.0, 1.0, -0.0),
    ):
        exact = float(Fraction(left) * Fraction(right) + Fraction(addend))
        assert _fused_step(left, right, addend).hex() == exact.hex()
