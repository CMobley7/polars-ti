"""Definition regressions for the confirmed November 2026 numerical defects."""

import numpy as np
import polars as pl
import pytest
from _upstream_oracles import stochastic_cycle

import polars_ti as ti


def values(frame: pl.DataFrame, expression: pl.Expr) -> np.ndarray:
    return frame.select(expression).to_series().to_numpy()


def rolling_mean(source: np.ndarray, length: int) -> np.ndarray:
    result = np.full(len(source), np.nan)
    for index in range(length - 1, len(source)):
        result[index] = np.mean(source[index - length + 1 : index + 1])
    return result


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_fosc_previous_forecast(talib: bool, offset: int) -> None:
    frame = pl.DataFrame({"close": np.arange(1.0, 31.0)})
    expected = pl.Series([None] * 5 + [0.0] * 25).shift(offset).to_numpy()
    np.testing.assert_allclose(
        values(frame, ti.fosc("close", length=5, talib=talib, offset=offset)), expected, atol=1e-12
    )


@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_dpo_causal_definition(offset: int) -> None:
    close = 30 + np.sin(np.arange(60.0)) + np.arange(60.0) / 10
    frame = pl.DataFrame({"close": close})
    expected = np.r_[np.full(4, np.nan), close[:-4]] - rolling_mean(close, 6)
    np.testing.assert_allclose(
        values(frame, ti.dpo("close", length=6, centered=False, offset=offset)),
        pl.Series(expected).shift(offset).to_numpy(),
    )
    np.testing.assert_allclose(values(frame, ti.dpo("close", length=6, lookahead=False)), expected)
    np.testing.assert_allclose(values(frame, ti.dpo("close", length=6)), pl.Series(expected).shift(-4).to_numpy())


@pytest.mark.parametrize("length,initial", [(1, 1000.0), (2, 70.0)])
@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_nvi_compounds(length: int, initial: float, offset: int) -> None:
    close = np.array([100.0, 110.0, 121.0, 133.1, 140.0, 150.0])
    volume = np.array([400.0, 300.0, 200.0, 100.0, 100.0, 200.0])
    expected = np.full(len(close), initial)
    for index in range(1, len(close)):
        expected[index] = expected[index - 1]
        if index >= length and volume[index] < volume[index - 1]:
            expected[index] *= close[index] / close[index - length]
    frame = pl.DataFrame({"close": close, "volume": volume})
    np.testing.assert_allclose(
        values(frame, ti.nvi("close", "volume", length=length, initial=initial, offset=offset)),
        pl.Series(expected).shift(offset).to_numpy(),
    )


@pytest.mark.parametrize("drift", [1, 2])
@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_pvt_fractional_returns(drift: int, offset: int) -> None:
    close = np.array([100.0, 110.0, 121.0, 133.1, 140.0])
    volume = np.array([400.0, 300.0, 200.0, 100.0, 50.0])
    expected = np.r_[np.full(drift, np.nan), np.cumsum((close[drift:] / close[:-drift] - 1) * volume[drift:])]
    frame = pl.DataFrame({"close": close, "volume": volume})
    np.testing.assert_allclose(
        values(frame, ti.pvt("close", "volume", drift=drift, offset=offset)),
        pl.Series(expected).shift(offset).to_numpy(),
    )


@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_kst_weighted_percentage_roc(offset: int) -> None:
    close = 30 + np.arange(80.0) / 10 + np.cos(np.arange(80.0))
    expected = np.zeros(len(close))
    for weight, (period, smoothing) in enumerate(zip((2, 3, 5, 7), (3, 2, 4, 3), strict=True), 1):
        rate = np.r_[np.full(period, np.nan), 100 * (close[period:] / close[:-period] - 1)]
        expected += weight * rolling_mean(rate, smoothing)
    frame = pl.DataFrame({"close": close})
    result = (
        frame.select(
            ti.kst("close", signal=3, roc1=2, roc2=3, roc3=5, roc4=7, sma1=3, sma2=2, sma3=4, sma4=3, offset=offset)
        )
        .to_series()
        .struct.unnest()
    )
    for actual, reference in zip(result.iter_columns(), (expected, rolling_mean(expected, 3)), strict=True):
        np.testing.assert_allclose(actual.to_numpy(), pl.Series(reference).shift(offset).to_numpy(), atol=1e-12)


def test_stc_complete_nested_windows_and_translation() -> None:
    from polars_ti.momentum.stc import nb_schaff_tc

    source = np.r_[np.full(4, np.nan), np.sin(np.arange(100.0)) - 5]
    expected = stochastic_cycle(source, 7, 0.3)
    for actual, reference in zip(nb_schaff_tc(source, 7, 0.3), expected, strict=True):
        np.testing.assert_allclose(actual, reference, atol=1e-12)
    for actual, reference in zip(nb_schaff_tc(source + 20, 7, 0.3), expected, strict=True):
        np.testing.assert_allclose(actual, reference, atol=1e-12)
    frame = pl.DataFrame({"close": 100 + np.sin(np.arange(100.0))})
    result = frame.select(ti.stc("close", tclength=7, fast=3, slow=8, factor=0.3)).to_series().struct.unnest()
    expected = stochastic_cycle(result.to_numpy()[:, 1], 7, 0.3)
    np.testing.assert_allclose(result.to_numpy()[:, 0], expected[0], atol=1e-12)
    np.testing.assert_allclose(result.to_numpy()[:, 2], expected[1], atol=1e-12)


@pytest.mark.parametrize("legacy", [False, True])
def test_ebsw_source_recurrence(legacy: bool) -> None:
    close = 50 + np.cos(np.arange(100.0) / 3)
    length, bars = 40, 10
    angle = 360 / length if legacy else 2 * np.pi / length
    alpha = (1 - np.sin(angle)) / np.cos(angle)
    decay = np.exp(-np.sqrt(2) * np.pi / bars)
    second = 2 * decay * np.cos(np.sqrt(2) * (180 if legacy else np.pi) / bars)
    third = -(decay**2)
    first = 1 - second - third
    previous_hp = 0.0
    history = [0.0, 0.0, 0.0]
    expected = np.full(len(close), np.nan)
    for index in range(11, len(close)):
        hp = (1 + alpha) / 2 * (close[index] - close[index - 1]) + alpha * previous_hp
        filtered = first / 2 * (hp + previous_hp) + second * history[-1] + third * history[-2]
        history = history[1:] + [filtered]
        power = np.mean(np.square(history))
        if index >= length and power > 0:
            expected[index] = np.mean(history) / np.sqrt(power)
        previous_hp = hp
    frame = pl.DataFrame({"close": close})
    actual = values(frame, ti.ebsw("close", initial_version=legacy))
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(
        values(frame.with_columns(pl.col("close") + 500), ti.ebsw("close", initial_version=legacy)),
        expected,
        atol=1e-10,
    )
    assert np.isnan(values(pl.DataFrame({"close": np.ones(100)}), ti.ebsw("close"))).all()


@pytest.mark.parametrize("mamode", ["sma", "ema"])
def test_vfi_signed_capped_volume(mamode: str) -> None:
    rng = np.random.default_rng(813)
    close = 100 + np.cumsum(rng.normal(size=160))
    high = close + rng.uniform(0.1, 3, len(close))
    low = close - rng.uniform(0.1, 2, len(close))
    volume = rng.uniform(100, 1000, len(close))
    typical = (high + low + close) / 3
    logarithm = np.r_[np.nan, np.diff(np.log(typical))]
    flow = np.full(len(close), np.nan)
    raw = flow.copy()
    for index in range(30, len(close)):
        average = np.mean(volume[index - 20 : index])
        cutoff = 0.2 * np.std(logarithm[index - 29 : index + 1], ddof=0) * close[index]
        capped = min(volume[index], 2.5 * average)
        movement = typical[index] - typical[index - 1]
        flow[index] = capped if movement > cutoff else -capped if movement < -cutoff else 0
        raw[index] = np.sum(flow[index - 19 : index + 1]) / average
    expected = rolling_mean(raw, 3)
    if mamode == "ema":
        first = np.flatnonzero(np.isfinite(expected))[0]
        for index in range(first + 1, len(close)):
            expected[index] = 0.5 * (raw[index] + expected[index - 1])
    frame = pl.DataFrame({"high": high, "low": low, "close": close, "volume": volume})
    actual = values(frame, ti.vfi("close", "volume", length=20, mamode=mamode, high="high", low="low"))
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    np.testing.assert_allclose(frame.ti.vfi(length=20, mamode=mamode).to_series().to_numpy(), expected, atol=1e-10)
    proxy = values(frame, ti.vfi("close", "volume", length=20, mamode=mamode))
    np.testing.assert_allclose(
        values(frame, ti.vfi("close", "volume", length=20, mamode=mamode, high="close", low="close")), proxy, atol=1e-10
    )
    np.testing.assert_allclose(
        frame.select("close", "volume").ti.vfi(length=20, mamode=mamode).to_series().to_numpy(), proxy, atol=1e-10
    )
    with pytest.raises(ValueError, match="both"):
        ti.vfi("close", "volume", high="high")


def average_reference(data: np.ndarray, length: int, mode: str) -> np.ndarray:
    if mode == "wma":
        weights = np.arange(1.0, length + 1)
        result = np.full(len(data), np.nan)
        for index in range(length - 1, len(data)):
            result[index] = np.average(data[index - length + 1 : index + 1], weights=weights)
        return result
    if mode == "dema":
        first = ema_reference(data, length)
        return 2 * first - ema_reference(first, length)
    raise ValueError(mode)


def ema_reference(data: np.ndarray, length: int, presma: bool = True) -> np.ndarray:
    result = np.full(len(data), np.nan)
    first = int(np.flatnonzero(np.isfinite(data))[0])
    start = first + length - 1 if presma else first
    result[start] = np.mean(data[first : start + 1])
    for index in range(start + 1, len(data)):
        result[index] = result[index - 1] + 2 / (length + 1) * (data[index] - result[index - 1])
    return result


@pytest.mark.parametrize("mode", ["wma", "dema"])
@pytest.mark.parametrize("backend", [False, True])
@pytest.mark.parametrize("offset", [-2, 2])
def test_ppo_uses_requested_average(mode: str, backend: bool, offset: int) -> None:
    close = 30 + np.arange(100.0) / 10 + np.sin(np.arange(100.0))
    if backend:
        talib = pytest.importorskip("talib")
        expected_line = talib.PPO(close, fastperiod=5, slowperiod=10, matype={"wma": 2, "dema": 3}[mode]) * 0.4
    else:
        fast = average_reference(close, 5, mode)
        slow = average_reference(close, 10, mode)
        expected_line = 40 * (fast - slow) / slow
    expected_signal = ema_reference(expected_line, 4, presma=backend)
    actual = (
        pl.DataFrame({"close": close})
        .select(ti.ppo("close", fast=5, slow=10, signal=4, scalar=40, mamode=mode, talib=backend, offset=offset))
        .to_series()
        .struct.unnest()
    )
    for values_, expected in zip(
        actual.iter_columns(), (expected_line, expected_signal, expected_line - expected_signal), strict=True
    ):
        np.testing.assert_allclose(values_.to_numpy(), pl.Series(expected).shift(offset).to_numpy(), atol=1e-10)


def test_apo_hma_falls_back_and_unknown_mode_is_rejected() -> None:
    close = 30 + np.arange(80.0) / 10 + np.sin(np.arange(80.0))

    def hma_reference(length: int) -> np.ndarray:
        return average_reference(
            2 * average_reference(close, length // 2, "wma") - average_reference(close, length, "wma"),
            int(np.sqrt(length)),
            "wma",
        )

    frame = pl.DataFrame({"close": close})
    expected = hma_reference(5) - hma_reference(10)
    np.testing.assert_allclose(
        values(frame, ti.apo("close", fast=5, slow=10, mamode="hma", talib=True)), expected, atol=1e-10
    )
    with pytest.raises(ValueError, match="unsupported"):
        ti.ppo("close", mamode="typo", talib=False)
    with pytest.raises(ValueError, match="unsupported"):
        ti.apo("close", mamode="typo", talib=False)


def test_short_native_stc_and_vfi_do_not_publish_early_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    from polars_ti.maps import Imports

    monkeypatch.setitem(Imports, "talib", False)
    frame = pl.DataFrame({"close": np.arange(1.0, 33.0), "volume": np.full(32, 10.0)})
    cycle = frame.head(5).select(ti.stc("close", tclength=2, fast=2, slow=6)).to_series().struct.unnest()
    assert np.isnan(cycle.to_numpy()).all()
    assert np.isnan(values(frame, ti.vfi("close", "volume", length=1))).all()
    assert frame.head(0).lazy().select(ti.vfi("close", "volume")).collect().height == 0


@pytest.mark.parametrize("missing", [None, np.nan, 0.0, -1.0])
@pytest.mark.parametrize("offset", [-2, 2])
def test_vfi_missing_or_nonpositive_price_cannot_add_flow(missing: float | None, offset: int) -> None:
    close = np.arange(1.0, 125.0) + 30
    source = pl.DataFrame({"close": close, "volume": np.full(len(close), 10.0)})
    source = source.with_columns(
        pl.when(pl.int_range(pl.len()) == 60).then(pl.lit(missing)).otherwise(pl.col("close")).alias("close")
    )
    expected = np.ones(len(close))
    expected[:36] = np.nan
    # Row 60 invalidates its own and the following log change. Another 29
    # rows are needed for volatility, then 4 for the flow and 2 for the SMA.
    expected[60:97] = np.nan
    actual = values(source, ti.vfi("close", "volume", length=5, coef=0.0, mamode="sma", offset=offset))
    np.testing.assert_allclose(actual, pl.Series(expected * 5).shift(offset).to_numpy())


def test_vfi_accessor_column_pair_selection() -> None:
    close = 100 + np.sin(np.arange(80.0) / 4)
    source = pl.DataFrame({"close": close, "volume": np.arange(80.0) + 1, "HIGH": close + 1.5, "LOW": close - 0.5})
    expected = values(source, ti.vfi("close", "volume", length=5, high="HIGH", low="LOW"))
    np.testing.assert_allclose(source.ti.vfi(length=5).to_series().to_numpy(), expected)
    custom = source.rename({"HIGH": "peak", "LOW": "floor"})
    np.testing.assert_allclose(custom.ti.vfi("peak", "floor", length=5).to_series().to_numpy(), expected)
    with pytest.raises(ValueError, match="both"):
        source.drop("LOW").ti.vfi()
    with pytest.raises(KeyError, match="missing"):
        custom.ti.vfi("peak", "missing")


def test_vfi_ema_waits_for_first_complete_smoothing_window() -> None:
    close = np.arange(1.0, 125.0) + 30
    close[36] = np.nan
    volume = np.arange(1.0, len(close) + 1) ** 1.3
    expected = np.full(len(close), np.nan)
    raw = np.array(
        [sum(volume[index - 4 : index + 1]) / np.mean(volume[index - 5 : index]) for index in range(71, len(close))]
    )
    expected[73:] = ema_reference(raw, 3)[2:]
    source = pl.DataFrame({"close": close, "volume": volume})
    actual = values(source, ti.vfi("close", "volume", length=5, coef=0.0))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
