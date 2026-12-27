"""Prefix, scaling and zero-range regression contracts from independent audit."""

import inspect

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti


def frame(rows: int = 180) -> pl.DataFrame:
    rng = np.random.default_rng(83106)
    close = 100 + rng.normal(size=rows).cumsum()
    return pl.DataFrame(
        {
            "open": close + 0.2,
            "high": close + 2,
            "low": close - 1,
            "close": close,
            "volume": rng.uniform(100, 1000, len(close)),
        }
    )


@pytest.mark.parametrize("name", ["ha", "obv", "aobv", "rsx", "ebsw", "psar", "supertrend", "mfi", "psl", "kvo"])
@pytest.mark.parametrize("missing", [None, float("nan")])
@pytest.mark.parametrize("talib", [False, True])
def test_leading_prefix_invariance(name: str, missing: float | None, talib: bool) -> None:
    source = frame()
    arguments = {
        "ha": ("open", "high", "low", "close"),
        "obv": ("close", "volume"),
        "aobv": ("close", "volume"),
        "rsx": ("close",),
        "ebsw": ("close",),
        "psar": ("high", "low"),
        "supertrend": ("high", "low", "close"),
        "mfi": ("high", "low", "close", "volume"),
        "psl": ("close",),
        "kvo": ("high", "low", "close", "volume"),
    }[name]
    keywords = {"talib": talib} if name in {"obv", "aobv", "psar", "supertrend", "mfi", "kvo"} else {}
    expression = getattr(ti, name)(*arguments, **keywords)
    baseline = source.select(expression)
    padded = pl.concat(
        [pl.DataFrame({column: [missing] * 17 for column in source.columns}, schema=source.schema), source]
    )
    result = padded.lazy().select(expression).collect().slice(17)
    if isinstance(baseline.dtypes[0], pl.Struct):
        baseline = baseline.to_series().struct.unnest()
        result = result.to_series().struct.unnest()
    np.testing.assert_allclose(result.to_numpy(), baseline.to_numpy(), atol=1e-9)


HLC = ("high", "low", "close")
# Indicators that start an EMA with a mean by default.
MEAN_START = {
    "adosc": (*HLC, "volume"),
    "amat": ("close",),
    "aobv": ("close", "volume"),
    "dema": ("close",),
    "dsp": ("close",),
    "efi": ("close", "volume"),
    "ema": ("close",),
    "eri": HLC,
    "kc": HLC,
    "kvo": (*HLC, "volume"),
    "macd": ("close",),
    "mmar": ("close",),
    "pgo": HLC,
    "ppo": ("close",),
    "pvi": ("close", "volume"),
    "pvo": ("volume",),
    "qqe": ("close",),
    "smi": ("close",),
    "t3": ("close",),
    "tema": ("close",),
    "thermo": ("high", "low"),
    "tmo": ("open", "close"),
    "trix": ("close",),
    "trixh": ("close",),
    "tsi": ("close",),
    "zlma": ("close",),
}
# Indicators that do so with mamode="ema".
MEAN_START_ON_REQUEST = {
    "accbands": HLC,
    "alphatrend": HLC,
    "apo": ("close",),
    "atr": HLC,
    "bbands": ("close",),
    "bias": ("close",),
    "chandelier_exit": HLC,
    "dx": HLC,
    "hilo": HLC,
    "natr": HLC,
    "ott": ("close",),
    "ppo": ("close",),
    "qstick": ("open", "close"),
    "rmi": ("close",),
    "smc": ("open", *HLC),
    "squeeze": HLC,
    "squeeze_pro": HLC,
    "stoch": HLC,
    "stochf": HLC,
    "stochrsi": ("close",),
    "supertrend": HLC,
    "wb_tsv": ("close", "volume"),
}


def _fields(source: pl.DataFrame, result: pl.Expr | list[pl.Expr]) -> pl.DataFrame:
    """Expose every published field as one column."""
    expressions = result if isinstance(result, list) else [result]
    columns = source.select(expression.alias(str(index)) for index, expression in enumerate(expressions))
    fields = [
        column.struct.unnest() if isinstance(column.dtype, pl.Struct) else column.to_frame()
        for column in columns.iter_columns()
    ]
    return pl.concat(fields, how="horizontal")


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("whole", [False, True], ids=["float", "whole"])
@pytest.mark.parametrize(
    ("name", "columns", "settings"),
    [
        *(pytest.param(name, columns, {}, id=name) for name, columns in MEAN_START.items()),
        *(
            pytest.param(name, columns, {"mamode": "ema"}, id=f"{name}-ema")
            for name, columns in MEAN_START_ON_REQUEST.items()
        ),
    ],
)
def test_later_candles_never_change_a_short_history(
    name: str, columns: tuple[str, ...], settings: dict[str, object], whole: bool, talib: bool
) -> None:
    """An average that starts with a mean publishes nothing before that mean exists.

    Averages that TA-Lib calculates always waited, so most cases with talib=True are controls.
    So is ppo with talib=False, whose signal starts from the first value on purpose.
    """
    build = getattr(ti, name)
    # The high-volatility flag of SMC needs candles of different size.
    source = frame(300).with_columns(pl.col("high") + (pl.col("volume") / 200) ** 2)
    if "talib" in inspect.signature(build).parameters:
        settings = {**settings, "talib": talib}
    if whole:
        source = source.with_columns((pl.all() * 100).round().cast(pl.Int64))
    complete = _fields(source, build(*columns, **settings))
    # SMC fills the early rows of its other fields from later ones on purpose.
    published = cs.starts_with("SMChv") if name == "smc" else cs.all()
    for rows in (2, 5, 9, 12, 14, *range(15, 50, 3), 60, 130):
        prefix = _fields(source.head(rows), build(*columns, **settings))
        assert_frame_equal(prefix.select(published), complete.head(rows).select(published), check_exact=True)


@pytest.mark.parametrize("whole", [False, True], ids=["float", "whole"])
def test_a_first_price_start_on_request_keeps_its_early_values(whole: bool) -> None:
    """Control: only the start with a mean waits for that mean."""
    source = pl.DataFrame({"close": [None, 8, 4, 6]}, schema={"close": pl.Int64 if whole else pl.Float64})
    waiting, immediate = (source.select(ti.ema("close", 5, talib=False, presma=start)) for start in (True, False))
    assert np.isnan(waiting.to_numpy()).all()
    np.testing.assert_allclose(immediate.to_series().to_numpy(), [np.nan, 8, 20 / 3, 58 / 9])


@pytest.mark.parametrize("scale", [1e-6, 1e-10])
def test_fisher_nondegenerate_scale_invariance(scale: float) -> None:
    source = frame()
    baseline = source.select(ti.fisher("high", "low")).to_numpy()
    actual = source.with_columns(pl.col("high", "low") * scale).select(ti.fisher("high", "low")).to_numpy()
    np.testing.assert_allclose(actual, baseline, atol=1e-10)


@pytest.mark.parametrize("scale", [1.0, 1e-7])
def test_msw_direct_dft_phase(scale: float) -> None:
    source = (10 + np.sin(np.arange(150.0) / 5) + np.cos(np.arange(150.0))) * scale
    period = 7
    expected = np.full((len(source), 2), np.nan)
    for index in range(period, len(source)):
        window = source[index - np.arange(period)]
        phase = np.angle(np.sum(window * np.exp(2j * np.pi * np.arange(period) / period))) + np.pi / 2
        expected[index] = np.sin(phase), np.sin(phase + np.pi / 4)
    actual = (
        pl.DataFrame({"close": source}).select(ti.msw("close", period=period)).to_series().struct.unnest().to_numpy()
    )
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_flat_ranges_keep_settled_zero_rules() -> None:
    source = pl.DataFrame({name: np.ones(100) for name in ["open", "high", "low", "close", "volume"]})
    np.testing.assert_array_equal(
        source.select(ti.bop("open", "high", "low", "close", talib=False)).to_numpy(), np.zeros((100, 1))
    )
    np.testing.assert_array_equal(source.select(ti.marketfi("high", "low", "volume")).to_numpy(), np.zeros((100, 1)))
    assert np.isnan(source.select(ti.massi("high", "low")).to_numpy()).all()


@pytest.mark.parametrize("length", [2, 10, 91, 1475, 1500])
@pytest.mark.parametrize("asc", [False, True])
def test_fwma_exact_integer_weights(length: int, asc: bool) -> None:
    previous, current = 0, 1
    sequence = []
    for _ in range(length):
        sequence.append(current)
        previous, current = current, previous + current
    total = sum(sequence)
    weights = np.array([entry / total for entry in sequence])
    if not asc:
        weights = weights[::-1]
    source = np.cos(np.arange(length + 5.0) / 10) + 3
    expected = np.r_[
        np.full(length - 1, np.nan),
        [np.dot(source[index - length + 1 : index + 1], weights) for index in range(length - 1, len(source))],
    ]
    actual = pl.DataFrame({"close": source}).select(ti.fwma("close", length=length, asc=asc)).to_numpy()[:, 0]
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("missing", [None, float("nan")])
@pytest.mark.parametrize("backend", [False, True])
def test_volume_prefix_uses_first_jointly_valid_bar(missing: float | None, backend: bool) -> None:
    source = frame().head(24)
    mixed = source.with_columns(
        pl.when(pl.int_range(pl.len()) < 3).then(pl.lit(missing)).otherwise(pl.col("volume")).alias("volume")
    )
    for expression in (
        ti.obv("close", "volume", talib=backend),
        ti.kvo("high", "low", "close", "volume", fast=2, slow=3, signal=2, talib=backend),
    ):
        actual = mixed.select(expression).slice(3).to_numpy()
        expected = source.slice(3).select(expression).to_numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_psl_interior_gap_retains_zero_contribution() -> None:
    source = pl.DataFrame({"close": [10.0, 11.0, 12.0, None, 14.0, 15.0, 16.0, 17.0]})
    assert source.select(ti.psl("close", length=2)).to_series().to_list() == [
        None,
        50.0,
        100.0,
        50.0,
        0.0,
        50.0,
        100.0,
        100.0,
    ]


@pytest.mark.parametrize("backend", [False, True])
def test_bop_flat_zero_needs_a_finite_body(backend: bool) -> None:
    source = pl.DataFrame(
        {
            "open": [2.0, 2.0, 2.0, 2.0, 2.0],
            "high": [2.0, 3.0, 3.0, 3.0, 2.0],
            "low": [2.0, 1.0, 1.0, 1.0, 2.0],
            "close": [2.0, 2.0, 2.5, 1.5, None],
        }
    )
    actual = source.select(ti.bop("open", "high", "low", "close", scalar=4, talib=backend)).to_numpy()[:, 0]
    np.testing.assert_allclose(actual, [0.0, 0.0, 1.0, -1.0, np.nan])


@pytest.mark.parametrize("offset", [-2, 0, 2])
def test_prefix_short_and_all_missing_structs_keep_shape(offset: int) -> None:
    source = frame().head(1)
    missing = source.select(pl.lit(None, dtype=pl.Float64).alias(name) for name in source.columns)
    padded = pl.concat([missing, missing, source])
    expressions = [
        ti.ha("open", "high", "low", "close", offset=offset),
        ti.psar("high", "low", "close", offset=offset),
        ti.supertrend("high", "low", "close", offset=offset),
    ]
    for data in (source.head(0), missing, padded):
        result = data.lazy().select(expressions).collect()
        assert result.height == data.height
        assert all(isinstance(dtype, pl.Struct) for dtype in result.dtypes)
    ha, psar, trend = padded.select(expressions).iter_columns()
    expected_ha = source.select(ti.ha("open", "high", "low", "close")).to_series().struct.unnest().row(0)
    expected = (
        pl.DataFrame([tuple([np.nan] * 4), tuple([np.nan] * 4), expected_ha], orient="row")
        .select(pl.all().shift(offset))
        .to_numpy()
    )
    np.testing.assert_allclose(ha.struct.unnest().to_numpy(), expected)
    expected_af = pl.Series([np.nan, np.nan, 0.02]).shift(offset).to_numpy()
    np.testing.assert_allclose(psar.struct.unnest().to_numpy()[:, 2], expected_af)
    assert np.isnan(trend.struct.unnest().to_numpy()).all()


def test_empty_hl2_never_calls_zero_lookback_c_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    talib = pytest.importorskip("talib")
    calls = []
    medprice = talib.MEDPRICE

    def safe_medprice(high: np.ndarray, low: np.ndarray) -> np.ndarray:
        assert len(high) == len(low) > 0
        calls.append(len(high))
        return medprice(high, low)

    monkeypatch.setattr(talib, "MEDPRICE", safe_medprice)
    source = pl.DataFrame({"high": [4.0], "low": [2.0]})
    expression = ti.hl2("high", "low", talib=True)
    assert source.head(0).lazy().select(expression).collect().schema == {"HL2": pl.Float64}
    assert source.select(expression).item() == 3.0
    assert calls == [1]
