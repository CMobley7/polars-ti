"""Public floating callbacks preserve nullable and empty 128-bit conversions."""

from importlib.util import find_spec
from typing import Literal

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti

_HAS_BINDING = find_spec("talib") is not None
_REQUIRES_BINDING = pytest.mark.skipif(not _HAS_BINDING, reason="requires the genuine TA-Lib callback")


def _public_cases() -> list[tuple[str, pl.Expr | list[pl.Expr], str, bool]]:
    cases = [
        ("ema-restart", ti.ema("close", talib=False, gap_policy="restart"), "close", False),
        ("ema-restart", ti.ema("close", talib=True, gap_policy="restart"), "close", True),
        (
            "ema-restart-first-price",
            ti.ema("close", talib=True, presma=False, gap_policy="restart"),
            "close",
            False,
        ),
        ("adx", ti.adx("high", "low", "close", talib=False), "high", False),
        ("cmo", ti.cmo("close", talib=False), "close", False),
        ("dema", ti.dema("close", talib=False), "close", False),
        ("ema", ti.ema("close", talib=False), "close", False),
        ("macd", ti.macd("close", talib=False), "close", False),
        ("sma", ti.sma("close", talib=False), "close", False),
        ("trima", ti.trima("close", talib=False), "close", False),
        ("wma", ti.wma("close", talib=False), "close", False),
    ]
    for name, expr in (
        ("adx", ti.adx("high", "low", "close", talib=True)),
        ("atr", ti.atr("high", "low", "close", talib=True)),
        ("cci", ti.cci("high", "low", "close", talib=True)),
        ("hlc3", ti.hlc3("high", "low", "close", talib=True)),
        ("uo", ti.uo("high", "low", "close", talib=True)),
        ("wcp", ti.wcp("high", "low", "close", talib=True)),
        ("willr", ti.willr("high", "low", "close", talib=True)),
    ):
        cases.extend((name, expr, operand, True) for operand in ("high", "low", "close"))
    for name, expr in (
        ("bbands", ti.bbands("close", talib=True)),
        ("cmo", ti.cmo("close", talib=True)),
        ("dema", ti.dema("close", talib=True)),
        ("ema", ti.ema("close", talib=True)),
        ("macd", ti.macd("close", talib=True)),
        ("midpoint", ti.midpoint("close", talib=True)),
        ("mom", ti.mom("close", talib=True)),
        ("roc", ti.roc("close", talib=True)),
        ("rocp", ti.rocp("close", talib=True)),
        ("rsi", ti.rsi("close", talib=True)),
        ("sma", ti.sma("close", talib=True)),
        ("trima", ti.trima("close", talib=True)),
        ("wma", ti.wma("close", talib=True)),
    ):
        cases.append((name, expr, "close", True))
    for name, expr in (
        ("hl2", ti.hl2("high", "low", talib=True)),
        ("medprice", ti.medprice("high", "low", talib=True)),
    ):
        cases.extend((name, expr, operand, True) for operand in ("high", "low"))
    for name, expr in (
        ("aobv", ti.aobv("close", "volume", talib=True)),
        ("obv", ti.obv("close", "volume", talib=True)),
    ):
        cases.extend((name, expr, operand, True) for operand in ("close", "volume"))
    cases.extend(
        ("ohlc4", ti.ohlc4("open", "high", "low", "close", talib=True), operand, True)
        for operand in ("open", "high", "low", "close")
    )
    cases.extend(
        ("cdl_z", ti.cdl_z("open", "high", "low", "close", full=True), operand, False)
        for operand in ("open", "high", "low", "close")
    )
    cases.extend(
        ("rvi-refined", ti.rvi("close", "high", "low", refined=True, talib=False), operand, False)
        for operand in ("high", "low", "close")
    )
    cases.extend(
        ("mavp", ti.mavp("close", "volume", talib=requested), operand, requested)
        for operand in ("close", "volume")
        for requested in (False, True)
    )
    for name, expr in (
        ("beta", ti.beta("close", "open", talib=True)),
        ("correl", ti.correl("close", "open", talib=True)),
    ):
        cases.extend((name, expr, operand, True) for operand in ("close", "open"))
    return cases


@pytest.mark.parametrize(
    "expr,operand",
    [
        pytest.param(
            expr,
            operand,
            id=f"{name}-{operand}-{'binding' if accelerated else 'native'}",
            marks=[_REQUIRES_BINDING] if accelerated else [],
        )
        for name, expr, operand, accelerated in _public_cases()
    ],
)
@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
@pytest.mark.parametrize("shape", ["gapped", "empty", "all-null", "extreme"])
def test_legacy_wide_callback(
    expr: pl.Expr | list[pl.Expr] | tuple[pl.Expr, ...], operand: str, dtype: pl.DataType, shape: str
) -> None:
    size = 0 if shape == "empty" else 208
    frame = pl.DataFrame(
        {
            name: [float(seed + i % 17 + i % 3) for i in range(size)]
            for name, seed in (("open", 90), ("high", 94), ("low", 87), ("close", 90), ("volume", 100))
        },
        schema={name: pl.Float64 for name in ("open", "high", "low", "close", "volume")},
    )
    values = [
        None if shape == "all-null" or i in (0, 79, 207) else int(value) for i, value in enumerate(frame[operand])
    ]
    if shape == "extreme":
        values[5:10] = [2**53 + 1, 2**53 + 3, 2**80 + 1, 2**127 - 1, -(2**127) if dtype == pl.Int128 else 2**128 - 1]
    wide = frame.with_columns(pl.Series(operand, values, dtype=dtype)).lazy().select(expr)
    converted = [None if value is None else float(value) for value in values]
    double = frame.with_columns(pl.Series(operand, converted, dtype=pl.Float64)).lazy().select(expr)
    assert list(wide.collect_schema().items()) == list(double.collect_schema().items())
    for engine in ("in-memory", "streaming", "auto"):
        assert_frame_equal(wide.collect(engine=engine), double.collect(engine=engine), check_exact=True)


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
@pytest.mark.parametrize("engine", ["in-memory", "streaming", "auto"])
def test_legacy_wide_callback_uses_materialized_group(
    dtype: pl.DataType, engine: Literal["auto", "in-memory", "streaming"]
) -> None:
    first = pl.DataFrame({"group": [0] * 6, "close": pl.Series([None, 1, 2, 3, None, 4], dtype=dtype)})
    second = pl.DataFrame({"group": [1] * 6, "close": pl.Series([2, None, 1, 4, 2, None], dtype=dtype)})
    chunked = pl.concat([first, second], rechunk=False)
    expr = ti.dema("close", length=2, talib=False).over("group")
    actual = chunked.lazy().select(expr).collect(engine=engine)
    expected = chunked.cast({"close": pl.Float64}).lazy().select(expr).collect(engine=engine)
    assert actual.height == 12
    assert_frame_equal(actual, expected, check_exact=True)


@_REQUIRES_BINDING
@pytest.mark.parametrize("engine", ["in-memory", "streaming", "auto"])
def test_legacy_wide_callback_keeps_observed_sibling_ineligible(
    engine: Literal["auto", "in-memory", "streaming"],
) -> None:
    frame = pl.DataFrame(
        {
            "high": pl.Series([None, 8, 8, 9], dtype=pl.Int128),
            "low": pl.Series([2, 4, 5, 6], dtype=pl.UInt128),
            "close": [4.0, 5.0, 6.0, 7.0],
        }
    )
    expr = ti.atr("high", "low", "close", length=2, talib=True)
    if pl.__version__.startswith("1."):
        failure = pytest.raises(pl.exceptions.PanicException, match="not implemented for dtype UInt128")
    else:
        failure = pytest.raises(pl.exceptions.InvalidOperationError, match="cannot convert u128 to NumPy")
    with failure:
        frame.lazy().select(expr).collect(engine=engine)
    assert_frame_equal(
        frame.cast({"low": pl.Float64}).lazy().select(expr).collect(engine=engine),
        frame.cast({"high": pl.Float64, "low": pl.Float64}).lazy().select(expr).collect(engine=engine),
        check_exact=True,
    )
