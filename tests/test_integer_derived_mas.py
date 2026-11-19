"""Exact QStick and ZLMA integer terms and local reduction contracts."""

import math
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.ma import _PL_MA_FUNCS, ma
from polars_ti.maps import Imports
from tests.test_indicator_price_consumers import PRICE_PATTERN, _frame

_A = 2**63
_MAX = 2**64 - 1
_NAN = math.nan
_EXACT = ("sma", "midpoint", "ema", "wma", "swma", "trima")
_C = pytest.mark.skipif(not Imports["talib"], reason="requires installed TA-Lib")


def _sources(opens: list[int | None], closes: list[int | None], dtype: pl.DataType) -> pl.DataFrame:
    return pl.DataFrame([pl.Series("open", opens, dtype=dtype), pl.Series("close", closes, dtype=dtype)])


def _independent_ma(terms: list[int | None], length: int, mode: str, c: bool = False) -> list[float | None]:
    if mode == "ema":
        first = next((index for index, value in enumerate(terms) if value is not None), len(terms))
        result = [_NAN] * len(terms)
        if first == len(terms) or c and len(terms) - first < length:
            return result
        seed_terms = terms[first : first + length]
        if len(seed_terms) == length and all(value is not None for value in seed_terms):
            start = first + length - 1
            state = Fraction(sum(value for value in seed_terms if value is not None), length)
        else:
            if c:
                return result
            search = first + length if len(seed_terms) == length else first
            start = next((index for index in range(search, len(terms)) if terms[index] is not None), len(terms))
            if start == len(terms):
                return result
            state = Fraction(terms[start])
        result[start] = float(state)
        for row in range(start + 1, len(terms)):
            value = terms[row]
            if value is not None:
                state += Fraction(2, length + 1) * (value - state)
            elif c:
                break
            result[row] = float(state)
        return result

    warm = None if not c and mode in ("sma", "swma", "midpoint") else _NAN
    output: list[float | None] = [warm] * len(terms)
    weights = (
        list(range(1, length + 1))
        if mode == "wma"
        else [min(position, length + 1 - position) for position in range(1, length + 1)]
        if mode in ("trima", "swma")
        else [1] * length
    )
    for end in range(length - 1, len(terms)):
        window = terms[end - length + 1 : end + 1]
        if any(value is None for value in window):
            continue
        numbers = [value for value in window if value is not None]
        numerator = (
            min(numbers) + max(numbers)
            if mode == "midpoint"
            else sum(value * weight for value, weight in zip(numbers, weights, strict=True))
        )
        output[end] = float(Fraction(numerator, 2 if mode == "midpoint" else sum(weights)))
    return output


def _assert_series(output: pl.Series, expected: list[float | None], *, exact: bool = True) -> None:
    assert output.is_null().to_list() == [value is None for value in expected]
    assert output.is_nan().fill_null(False).to_list() == [value is not None and math.isnan(value) for value in expected]
    if exact:
        assert [value.hex() if value is not None else None for value in output] == [
            value.hex() if value is not None else None for value in expected
        ]
    else:
        np.testing.assert_allclose(
            output.to_numpy(), [_NAN if value is None else value for value in expected], rtol=5e-15, atol=0.0
        )


def test_audit_qstick_and_zlma_reduce_the_original_narrow_terms() -> None:
    frame = _frame(list(PRICE_PATTERN * 2))
    result = frame.select(ti.qstick("open", "close", 2), ti.zlma("close", 3, "sma", False))
    assert result["QS_2"][1] == -82.5
    assert result["ZL_SMA_3"][3] == 142.0


@pytest.mark.parametrize(
    "dtype,prices,literal,mode,reverse,output_dtype,expected",
    [
        (pl.Float32, [1.0, 2.0], 1.0, "midpoint", False, pl.Float32, [None, 0.5]),
        (pl.Float32, [1.0, 2.0], 1.0, "midpoint", True, pl.Float32, [None, -0.5]),
        (pl.Float32, [1.0, 2.0], 1.000000001, "sma", False, pl.Float64, [None, 0.5]),
        (pl.Float32, [1.0, 2.0], 1.000000001, "ema", False, pl.Float64, [_NAN, 0.5]),
        (pl.UInt64, [0, 2], 1, "fwma", False, pl.Float64, [None, float(_A)]),
        (pl.UInt64, [0, 1, 2, 3], 1, "rma", False, pl.Float64, [2.0**64, 2.0**63, 2.0**62, 2.0**61]),
    ],
)
def test_qstick_resolves_weak_literals_in_the_original_fallback_body(
    dtype: pl.DataType,
    prices: list[int | float],
    literal: int | float,
    mode: str,
    reverse: bool,
    output_dtype: pl.DataType,
    expected: list[float | None],
) -> None:
    frame = pl.Series("close", prices, dtype=dtype).to_frame()
    column, constant = pl.col("close"), pl.lit(literal)
    opens, closes = (column, constant) if reverse else (constant, column)
    expr = ti.qstick(opens, closes, 2, mode)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"QS_2": output_dtype})
    original = frame.select(ma(mode, closes - opens, 2, talib=False).alias("QS_2"))
    for result in [frame.select(expr), query.collect()]:
        assert result.schema == pl.Schema({"QS_2": output_dtype})
        assert result.equals(original)
        _assert_series(result.to_series(), expected)


@pytest.mark.parametrize("dtype,literal,value", [(pl.UInt8, 65537, -65536.0), (pl.UInt64, 1, 0.0)])
def test_qstick_keeps_exact_integer_literal_bodies_on_corrected_routes(
    dtype: pl.DataType, literal: int, value: float
) -> None:
    frame = pl.Series("close", [0, 2], dtype=dtype).to_frame()
    expr = ti.qstick(pl.lit(literal), "close", 2, "sma")
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"QS_2": pl.Float64})
    for result in [frame.select(expr), query.collect()]:
        assert result.schema == pl.Schema({"QS_2": pl.Float64})
        _assert_series(result.to_series(), [None, value])


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "dtype,prices,expected",
    [
        (pl.Decimal(20, 2), ["2", "4", "6"], [None, 1.5, 2.5]),
        (pl.Decimal(38, 37), ["8.75", "7.25", None, "2", "4", "6"], [None, 4.0, None, None, 1.5, 2.5]),
    ],
)
def test_qstick_native_midpoint_keeps_compound_decimal_materialization(
    eager: bool, reverse: bool, dtype: pl.DataType, prices: list[str | None], expected: list[float | None]
) -> None:
    frame = pl.Series("close", [Decimal(value) if value is not None else None for value in prices], dtype=dtype)
    source = frame.to_frame()
    close = pl.col("close")
    opens, closes = (close, close / 2.0) if reverse else (close / 2.0, close)
    expr = ti.qstick(opens, closes, 2, "midpoint")
    legacy = ma("midpoint", closes - opens, 2, talib=False).alias("QS_2")
    query = source.lazy().select(expr)
    # A supported Decimal expression can plan as Decimal and collect as Float64.
    assert query.collect_schema() == source.lazy().select(legacy).collect_schema()
    result = source.select(expr) if eager else query.collect()
    assert result.schema == pl.Schema({"QS_2": pl.Float64})
    _assert_series(result.to_series(), [-value if reverse and value is not None else value for value in expected])


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("dtype", [pl.Decimal(38, 37), pl.Decimal(20, 2)])
def test_zlma_native_midpoint_keeps_compound_decimal_materialization(eager: bool, dtype: pl.DataType) -> None:
    source = pl.Series("close", [Decimal(value) for value in range(1, 6)], dtype=dtype).to_frame()
    price = pl.col("close") / 2.0
    expr = ti.zlma(price, 3, "midpoint", False)
    name = "ZL_MIDPOINT_3"
    legacy = ma("midpoint", 2 * price - price.shift(1), 3, talib=False).alias(name)
    reference = source.lazy().select(legacy)
    query = source.lazy().select(expr)
    assert query.collect_schema() == reference.collect_schema()
    if dtype == pl.Decimal(20, 2):
        try:
            reference.collect()
        except pl.exceptions.InvalidOperationError:
            with pytest.raises(pl.exceptions.InvalidOperationError, match="rolling_(min|max)"):
                if eager:
                    source.select(expr)
                else:
                    query.collect()
            return

    result = source.select(expr) if eager else query.collect()
    assert result.schema == pl.Schema({name: pl.Float64})
    _assert_series(result.to_series(), [None, None, None, 2.0, 2.5])


@pytest.mark.parametrize("mode", _EXACT)
def test_wide_qstick_modes_reduce_nonwrapped_bodies(mode: str) -> None:
    opens = [_MAX, 1, _MAX - 1, 2, _A, 7]
    closes = [0, _MAX - 1, _A, _MAX - 3, 0, _A + 1]
    frame = _sources(opens, closes, pl.UInt64)
    expr = ti.qstick("open", "close", 3, mode)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({"QS_3": pl.Float64})
    actual = query.collect().to_series()
    assert frame.select(expr).to_series().equals(actual)
    _assert_series(
        actual, _independent_ma([close - open_ for close, open_ in zip(closes, opens, strict=True)], 3, mode)
    )


@pytest.mark.parametrize("mode", _EXACT)
@pytest.mark.parametrize("requested", [False, True])
def test_wide_zlma_modes_reduce_nonwrapped_terms(mode: str, requested: bool) -> None:
    prices = [_MAX - 1, 2, _MAX, 5, _A + 23, 17, _MAX - 2]
    frame = pl.Series("close", prices, dtype=pl.UInt64).to_frame()
    expr = ti.zlma("close", 3, mode, requested)
    result = frame.lazy().select(expr)
    assert result.collect_schema() == pl.Schema({f"ZL_{mode.upper()}_3": pl.Float64})
    terms = [None] + [2 * close - previous for previous, close in zip(prices[:-1], prices[1:], strict=True)]
    _assert_series(
        result.collect().to_series(), _independent_ma(terms, 3, mode, requested and Imports["talib"] and mode != "swma")
    )


@pytest.mark.parametrize("mode", ("sma", "midpoint", "ema", "swma", "trima"))
def test_wide_qstick_pair_cancellation_keeps_half_unit(mode: str) -> None:
    frame = _sources([-_A, _A - 1], [_A - 1, -_A + 1], pl.Int64)
    assert frame.select(ti.qstick("open", "close", 2, mode)).item(-1, 0) == 0.5


def test_wide_qstick_wma_cancellation_uses_exact_integer_weights() -> None:
    frame = _sources([-_A, -_A, _A - 1], [_A - 1, _A - 1, -_A + 1], pl.Int64)
    assert frame.select(ti.qstick("open", "close", 3, "wma")).item(-1, 0) == 0.5


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(
    "mode,prices,answer",
    [
        ("ema", [0, _A - 1, -_A // 2, -_A // 4 + 1], 1 / 3),
        ("midpoint", [-_A, _A - 1, -_A + 2, _A - 1], 1.5),
    ],
)
def test_wide_zlma_preserves_seed_and_range_cancellation(
    mode: str, prices: list[int], answer: float, requested: bool
) -> None:
    frame = pl.Series("close", prices, dtype=pl.Int64).to_frame()
    expr = ti.zlma("close", 3, mode, requested)
    raw = frame.lazy().select(expr).collect().to_series()
    assert frame.select(expr).to_series().equals(raw)
    assert raw[-1].hex() == answer.hex()


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("requested", [False, True])
def test_moving_average_boundaries_keep_all_registered_modes(deferred: bool, requested: bool) -> None:
    dtype = pl.Int64 if deferred else pl.Int8
    high, low = (_A - 1, -_A) if deferred else (127, -128)
    opens = [high, low, low, high, low, high] * 3
    closes = [low, high, low + 1, low, high - 1, low + 1] * 3
    frame = _sources(opens, closes, dtype)
    modes = [mode for mode in _PL_MA_FUNCS if not deferred or mode not in _EXACT]
    for mode in modes:
        if deferred:
            qstick_source = pl.col("close") - pl.col("open")
            zlma_source = 2 * pl.col("close") - pl.col("close").shift(1)
            reference = frame
        else:
            terms = [close - open_ for close, open_ in zip(closes, opens, strict=True)]
            adjusted = [None, *[2 * current - lagged for lagged, current in zip(closes[:-1], closes[1:], strict=True)]]
            reference = frame.with_columns(
                pl.Series("body", terms, dtype=pl.Float64), pl.Series("adjusted", adjusted, dtype=pl.Float64)
            )
            qstick_source, zlma_source = pl.col("body"), pl.col("adjusted")
        for expr, baseline in (
            (ti.qstick("open", "close", 3, mode), ma(mode, qstick_source, 3, talib=False)),
            (ti.zlma("close", 3, mode, requested), ma(mode, zlma_source, 3, talib=requested)),
        ):
            actual = frame.select(expr).to_series()
            expected = reference.select(baseline).to_series()
            assert actual.equals(expected, check_names=False), (mode, deferred, requested, actual, expected)


@pytest.mark.parametrize("length", [2, 3, 4, 7])
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("mode", _EXACT)
def test_wide_movers_preserve_selected_small_input_missing_and_short_masks(
    length: int, requested: bool, mode: str
) -> None:
    prices = [None, 20, 21, None, 20, None, 21, 22, 25, 20, 22, 23, None, 20, 23, 20, 19, 18, 20]
    expr = ti.zlma("close", length, mode, requested)
    frame = pl.Series("close", prices, dtype=pl.Int64).to_frame()
    reference = frame.cast(pl.Float64)
    full = frame.select(expr).to_series()
    expected = reference.select(expr).to_series()
    _assert_series(full, expected.to_list(), exact=False)
    for count in (0, 1, 2, 4):
        actual_short = frame.head(count).select(expr).to_series()
        expected_short = reference.head(count).select(expr).to_series()
        _assert_series(actual_short, expected_short.to_list(), exact=False)


@pytest.mark.parametrize("immediate", [False, True])
def test_wide_qstick_ema_retains_recurrence_state_behind_published_prefix(immediate: bool) -> None:
    opens = [-_A, -_A, -_A, _A - 1] if immediate else [-_A, -_A, -_A, -_A, _A - 1]
    closes = [_A - 1, _A - 1, _A - 1, -_A + 2] if immediate else [_A - 1, _A - 1, _A - 1, _A - 3, -_A + 3]
    frame = _sources(opens, closes, pl.Int64)
    terms = [close - open_ for open_, close in zip(opens, closes, strict=True)]
    expr = ti.qstick("open", "close", 3, "ema")
    expected = _independent_ma(terms, 3, "ema")
    output = frame.select(expr).to_series()
    _assert_series(output, expected)
    _assert_series(frame.head(len(terms) - 1).select(expr).to_series(), expected[:-1])
    assert output[-1] == 1.0


@pytest.mark.parametrize("requested", [False, True])
def test_wide_zlma_ema_uses_exact_internal_state_for_true_zero_cancellation(requested: bool) -> None:
    frame = pl.Series("close", [_A - 15, _A - 7, _A - 3, _A - 1, -1], dtype=pl.Int64).to_frame()
    expr = ti.zlma("close", 3, talib=requested)
    expected = [_NAN, _NAN, _NAN, float(_A + 1), 0.0]
    actual = frame.select(expr).to_series()
    _assert_series(actual, expected)
    _assert_series(frame.head(4).select(expr).to_series(), expected[:-1])


@pytest.mark.parametrize("length", [2, 4, 7, 18])
def test_wide_ema_matches_fraction_recurrence_across_chunks_and_groups(length: int) -> None:
    opens = [None, -_A, _A - 1, -_A + 7, -_A, _A - 1] * 11
    closes = [_A - 1, _A - 1, -_A + 1, _A - 4, _A - 2, -_A + 2] * 11
    markets = ["A", "B"] * (len(opens) // 2)
    frame = _sources(opens, closes, pl.Int64).with_columns(pl.Series("market", markets))
    chunked = pl.concat([frame[:3], frame[3:36], frame[36:]], rechunk=False)
    assert chunked.n_chunks() == 3
    result = chunked.lazy().with_columns(ti.qstick("open", "close", length, "ema").over("market")).collect()
    for market in ("A", "B"):
        terms = [
            None if open_ is None else close - open_
            for stock, close, open_ in zip(markets, closes, opens, strict=True)
            if stock == market
        ]
        _assert_series(result.filter(pl.col("market") == market)[f"QS_{length}"], _independent_ma(terms, length, "ema"))


@pytest.mark.parametrize("sign", [-1, 1])
def test_wide_ema_preserves_signed_subnormals_and_underflow_through_flat_tail(sign: int) -> None:
    prices = [sign] * 3 + [0] * 1250
    frame = _sources([0] * len(prices), prices, pl.Int64)
    expected = [*_independent_ma(prices[:6], 3, "ema")[:2], *[float(Fraction(sign, 2**index)) for index in range(1251)]]
    _assert_series(frame.select(ti.qstick("open", "close", 3, "ema")).to_series(), expected)


@_C
def test_wide_c_ema_retains_live_unstable_period_and_hidden_updates() -> None:
    code = r"""
from decimal import Decimal
from fractions import Fraction
from math import isnan

import polars as pl
import polars_ti as ti
import talib

a = 2**63
prices = [a-15, a-7, a-3, a-1, -1, 1, 3, 9]
frame = pl.Series("close", prices, dtype=pl.Int64).to_frame()
terms = [2 * price - previous for previous, price in zip(prices[:-1], prices[1:], strict=True)]
state = Fraction(sum(terms[:3]), 3)
expected = [float(state)]
for term in terms[3:]:
    state = (state + term) / 2
    expected.append(float(state))

previous = talib.get_unstable_period("EMA")
expr = ti.zlma("close", 3)
try:
    for unstable in (0, 2):
        talib.set_unstable_period("EMA", unstable)
        result = frame.select(expr).to_series()
        assert all(isnan(value) for value in result[: 3 + unstable])
        assert [value.hex() for value in result[3 + unstable :]] == [value.hex() for value in expected[unstable:]]
finally:
    talib.set_unstable_period("EMA", previous)
"""
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("mode", _EXACT)
def test_wide_mixed_qstick_keeps_all_original_terms(mode: str) -> None:
    opens = [-_A, 1, _A - 1, -_A + 4, -5, 9]
    closes = [_MAX, 0, _A + 5, _MAX - 11, 0, 1]
    source = pl.DataFrame([pl.Series("open", opens, dtype=pl.Int64), pl.Series("close", closes, dtype=pl.UInt64)])
    result = source.select(ti.qstick("open", "close", 4, mode)).to_series()
    terms = [price - previous for previous, price in zip(opens, closes, strict=True)]
    _assert_series(result, _independent_ma(terms, 4, mode))


@_C
@pytest.mark.parametrize("mode", ["ema", "sma", "wma", "trima", "midpoint"])
@pytest.mark.parametrize("length", [100_001, 2**31])
def test_wide_accelerated_reductions_keep_selected_binding_period_errors(mode: str, length: int) -> None:
    import talib

    error_type = OverflowError if length == 2**31 else Exception
    marker = None if length == 2**31 else "TA_BAD_PARAM"
    with pytest.raises(error_type, match=marker) as direct:
        getattr(talib, mode.upper())(np.array([1.0, 2.0]), timeperiod=length)
    for prices in ([], [None, None], [0, _MAX]):
        frame = pl.Series("close", prices, dtype=pl.UInt64).to_frame()
        with pytest.raises(type(direct.value), match=marker):
            frame.select(ti.zlma("close", length, mode))


def test_derived_move_legacy_full_precision_decimal_body_and_untyped_null() -> None:
    dtype = pl.Decimal(38, 37)
    frame = pl.DataFrame(
        [
            pl.Series("open", [Decimal("1.5"), Decimal("1.25"), None], dtype=dtype),
            pl.Series("close", [Decimal("2.5"), Decimal("1.75"), Decimal("2")], dtype=dtype),
        ]
    )
    result = frame.lazy().select(ti.qstick("open", "close", 2)).collect()
    assert result.schema == pl.Schema({"QS_2": pl.Float64})
    _assert_series(result.to_series(), [None, 0.75, None])
    nulls = pl.DataFrame({"open": [None, None], "close": [None, None]})
    empty_returns = nulls.select(ti.qstick("open", "close", 2), ti.zlma("close", 3, talib=False))
    assert empty_returns.schema == pl.Schema({"QS_2": pl.Float64, "ZL_EMA_3": pl.Float64})
    _assert_series(empty_returns["QS_2"], [None, None])
    _assert_series(empty_returns["ZL_EMA_3"], [_NAN, _NAN])


def test_exact_derived_returns_keep_accessor_and_study_names() -> None:
    frame = _frame(list(PRICE_PATTERN * 2))
    appended = frame.ti.qstick(length=2, append=True).ti.zlma(length=3, mamode="sma", talib=False, append=True)
    study = ti.Study(
        name="derived modes", ti=[dict(kind="qstick", length=2), dict(kind="zlma", length=3, mamode="sma")]
    )
    studied = frame.ti.study(study, talib=False, errors="raise")
    fields = ["QS_2", "ZL_SMA_3"]
    assert appended.select(fields).equals(studied.select(fields))
    assert frame.ti.qstick(length=2, col_names=("exact_body",))["exact_body"][1] == -82.5
    assert studied["ZL_SMA_3"][3] == 142.0
