"""Public integer return arithmetic and its indicator consumers."""

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.maps import Imports

_NAN = math.nan
_C = pytest.mark.skipif(not Imports["talib"], reason="requires installed TA-Lib")
_KINDS = ("roc", "rocp")


def test_native_roc_uint8_decline_widens_before_subtraction() -> None:
    frame = pl.Series("close", [200, 100], dtype=pl.UInt8).to_frame()
    result = frame.select(ti.roc("close", length=1, talib=False)).to_series()
    assert result.name == "ROC_1"
    assert result.dtype == pl.Float64
    assert result.is_null().to_list() == [True, False]
    assert result.is_nan().fill_null(False).to_list() == [False, False]
    assert result.to_list() == [None, -50.0]


def _frame(values: list[int | float | None], dtype: pl.DataType) -> pl.DataFrame:
    return pl.Series("close", values, dtype=dtype).to_frame()


def _assert_returns(
    series: pl.Series, expected: list[float | None], *, dtype: pl.DataType = pl.Float64, rtol: float = 3e-15
) -> None:
    assert series.dtype == dtype
    assert series.is_null().to_list() == [value is None for value in expected]
    assert series.is_nan().fill_null(False).to_list() == [value is not None and math.isnan(value) for value in expected]
    np.testing.assert_allclose(
        series.to_numpy(), [math.nan if value is None else value for value in expected], rtol=rtol, atol=0
    )
    for actual, target in zip(series, expected, strict=True):
        if target is not None and target != 0 and not math.isnan(target):
            assert math.copysign(1.0, actual) == math.copysign(1.0, target)


def _expression(kind: str, length: int, requested: bool, offset: int = 0) -> pl.Expr:
    if kind == "roc":
        return ti.roc("close", length, talib=requested, offset=offset)
    return ti.rocp("close", length, talib=requested, offset=offset)


def _fractional_returns(prices: list[int | None], length: int, scale: int = 1) -> list[float | None]:
    out = []
    for index, current in enumerate(prices):
        previous = prices[index - length] if 0 <= index - length < len(prices) else None
        if current is None or previous is None:
            out.append(None)
        elif previous == 0:
            out.append(math.copysign(math.inf, current) if current else math.nan)
        else:
            out.append(float(Fraction(scale * (current - previous), previous)))
    return out


@pytest.mark.parametrize(
    "dtype,values",
    [
        (pl.Int8, [127, -128, 127, 1]),
        (pl.UInt8, [255, 1, 255, 0, 0]),
        (pl.Int16, [32767, -32768, 32767, 1]),
        (pl.UInt16, [65535, 1, 65535, 0, 0]),
        (pl.Int32, [2**31 - 1, -(2**31), 2**31 - 1, 1]),
        (pl.UInt32, [2**32 - 1, 1, 2**32 - 1, 0, 0]),
        (pl.Int64, [2**63 - 1, -(2**63), -(2**63) + 1, -(2**63), 2**63 - 1, 0]),
        (pl.UInt64, [2**63 + 1, 2**63, 2**63 + 1, 2**64 - 1, 0, 0, 2**64 - 1]),
    ],
)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("requested", [False, True])
def test_native_integer_lag_reversal_and_wide_unit_moves(
    dtype: pl.DataType, values: list[int], kind: str, requested: bool
) -> None:
    frame = _frame(values, dtype)
    expr = _expression(kind, 1, requested)
    query = frame.lazy().select(expr)
    assert query.collect_schema() == pl.Schema({f"{kind.upper()}_1": pl.Float64})
    result = query.collect().to_series()
    _assert_returns(result, _fractional_returns(values, 1, 100 if kind == "roc" else 1))
    assert frame.select(expr).to_series().equals(result)


@pytest.mark.parametrize("length", [0, -1, -2])
@pytest.mark.parametrize("kind", _KINDS)
def test_native_returns_preserve_zero_and_backward_periods(length: int, kind: str) -> None:
    values = [None, 200, 100, 150, 0, 3]
    frame = _frame(values, pl.UInt8)
    result = frame.select(_expression(kind, length, True)).to_series()
    assert result.name == f"{kind.upper()}_{length}"
    _assert_returns(result, _fractional_returns(values, length, 100 if kind == "roc" else 1))


@pytest.mark.parametrize("scalar,expected", [(9, -4.5), (100, -50.0), (-100, 50.0), (17.5, -8.75), (1e308, -5e307)])
def test_roc_scales_after_division_without_fixed_width_or_float_overflow(scalar: int | float, expected: float) -> None:
    result = _frame([200, 100], pl.UInt8).select(ti.roc("close", 1, scalar=scalar, talib=False)).to_series()
    _assert_returns(result, [None, expected])
    assert result.name == "ROC_1"


@pytest.mark.parametrize(
    "prices,scalar,sign",
    [
        ([-12, -12, -12], 100, -1.0),
        ([-12, -12, -12], -100, -1.0),
        ([-12, -12, -12], -100.0, 1.0),
        ([12, 3, 12], -100, 1.0),
        ([12, 3, 12], -100.0, -1.0),
        ([24, 3, 12], 0, 1.0),
        ([24, 3, 12], 0.0, -1.0),
        ([24, 3, 12], -0.0, 1.0),
        ([-24, 3, 12], 0, -1.0),
        ([-24, 3, 12], 0.0, -1.0),
        ([-24, 3, 12], -0.0, 1.0),
    ],
)
def test_native_roc_inherits_integer_and_floating_product_zero_signs(
    prices: list[int], scalar: int | float, sign: float
) -> None:
    frame = _frame(prices, pl.Int64)
    result = frame.select(ti.roc("close", 2, scalar=scalar, talib=False)).to_series()
    _assert_returns(result, [None, None, 0.0])
    assert math.copysign(1.0, result[-1]) == sign


def test_native_integer_scalar_zero_keeps_missing_and_zero_division_distinct() -> None:
    frame = _frame([5, None, 0, 9, 0, 0], pl.Int16)
    result = frame.select(ti.roc("close", 1, scalar=0, talib=False)).to_series()
    _assert_returns(result, [None, None, None, _NAN, 0.0, _NAN])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("offset", [-20, -1, 0, 1, 20])
@pytest.mark.parametrize("kind", _KINDS)
def test_wide_returns_retain_native_and_c_gap_masks(requested: bool, offset: int, kind: str) -> None:
    frame = _frame([None, None, 0, 2, None, 4, 0, 0, 3, 0, None, 5], pl.Int64)
    scale = 100.0 if kind == "roc" else 1.0
    if requested and Imports["talib"]:
        raw = [_NAN, _NAN, _NAN, _NAN, 0.0, scale, _NAN, -scale, 0.0, 0.0, _NAN, 0.0]
    else:
        raw = [None, None, None, None, None, scale, None, -scale, math.inf, _NAN, None, math.inf]
    selected = frame.lazy().select(_expression(kind, 2, requested, offset))
    assert selected.collect_schema() == pl.Schema({f"{kind.upper()}_2": pl.Float64})
    expected = [raw[index - offset] if 0 <= index - offset < len(raw) else None for index in range(len(raw))]
    _assert_returns(selected.collect().to_series(), expected)


@pytest.mark.parametrize("values", [[], [3], [None, None, None], [None, 3]])
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("kind", _KINDS)
def test_wide_empty_short_and_declared_missing_return_batches(
    values: list[int | None], requested: bool, kind: str
) -> None:
    frame = _frame(values, pl.UInt64)
    result = frame.select(_expression(kind, 2, requested)).to_series()
    _assert_returns(result, ([_NAN] if requested and Imports["talib"] else [None]) * len(values))


@pytest.mark.parametrize("dtype,anchor", [(pl.UInt64, 2**63), (pl.Int64, 2**62)])
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("requested", [False, True])
def test_wide_return_tracks_one_unit_under_both_backend_requests(
    dtype: pl.DataType, anchor: int, kind: str, requested: bool
) -> None:
    values = [anchor + 1, anchor + 5, anchor, anchor + 6, anchor + 1, anchor + 5]
    frame = _frame(values, dtype)
    result = frame.select(_expression(kind, 2, requested)).to_series()
    expected = _fractional_returns(values, 2, 100 if kind == "roc" else 1)
    if requested and Imports["talib"]:
        expected[:2] = [_NAN, _NAN]
    _assert_returns(result, expected)


@pytest.mark.parametrize("requested", [False, True])
def test_equal_negative_lag_signs_depend_on_selected_method_and_route(requested: bool) -> None:
    frame = _frame([-12, -12, -12], pl.Int64)
    result = frame.select(ti.roc("close", 2, talib=requested), ti.rocp("close", 2, talib=requested))
    assert math.copysign(1.0, result.to_series(0)[-1]) == (1.0 if requested and Imports["talib"] else -1.0)
    assert math.copysign(1.0, result.to_series(1)[-1]) == -1.0


@_C
@pytest.mark.parametrize("scalar", [-math.ulp(0.0), math.ulp(0.0), -100.0])
def test_wide_c_roc_rounds_scale_before_rescaling_corrected_percentage(scalar: float) -> None:
    values = [-12, -3, -12] if scalar == -100.0 else [12, 3, 24]
    result = _frame(values, pl.Int64).select(ti.roc("close", 2, scalar=scalar)).to_series()
    _assert_returns(result, [_NAN, _NAN, 0.0])
    assert result[-1].hex() == math.copysign(0.0, scalar).hex()


@_C
@pytest.mark.parametrize("scalar", [0, -0.0, -100.0, math.inf, -math.inf, _NAN])
@pytest.mark.filterwarnings("ignore:invalid value encountered in multiply:RuntimeWarning")
def test_wide_c_roc_rescales_zero_lag_even_if_current_value_is_null(scalar: float) -> None:
    frame = _frame([None, 0, 2, None, 4, 0], pl.Int64)
    result = frame.select(ti.roc("close", 2, scalar=scalar)).to_series()
    assert not result.null_count()
    assert result[:3].is_nan().all()
    assert result[5:].is_nan().all()
    if math.isfinite(scalar):
        assert result[3] == 0.0
        assert math.copysign(1.0, result[3]) == math.copysign(1.0, scalar)
        assert result[4] == scalar
    else:
        assert math.isnan(result[3])
        if math.isinf(scalar):
            assert result[4] == scalar
        else:
            assert math.isnan(result[4])


@_C
@pytest.mark.parametrize("kind", _KINDS)
def test_narrow_actual_c_retains_its_own_return_rounding(kind: str) -> None:
    import talib

    values = [2**32 - 1, 2**32 - 1, 2**32 - 2]
    expected = getattr(talib, kind.upper())(np.asarray(values, dtype=np.float64), timeperiod=2)
    result = _frame(values, pl.UInt32).select(_expression(kind, 2, True)).to_series()
    _assert_returns(result, expected.tolist(), rtol=0)
    assert result[-1].hex() == expected[-1].hex()


@_C
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("length", [100_001, 2**31])
@pytest.mark.parametrize("values", [[], [None, None], [1, 2]])
def test_wide_c_period_errors_precede_input_availability(kind: str, length: int, values: list[int | None]) -> None:
    import talib

    error_type = OverflowError if length == 2**31 else Exception
    marker = None if length == 2**31 else "TA_BAD_PARAM"
    with pytest.raises(error_type, match=marker) as direct:
        getattr(talib, kind.upper())(np.array([1.0, 2.0]), timeperiod=length)
    with pytest.raises(type(direct.value), match=marker):
        _frame(values, pl.UInt64).select(_expression(kind, length, True))


@_C
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
def test_excluded_integer_prices_keep_existing_c_conversion_error(kind: str, dtype: pl.DataType) -> None:
    frame = _frame([3, 5, 9], dtype)
    with pytest.raises((pl.exceptions.PanicException, pl.exceptions.InvalidOperationError)) as direct:
        frame["close"].to_numpy()
    with pytest.raises(type(direct.value)) as accelerated:
        frame.select(_expression(kind, 2, True))
    assert str(accelerated.value).splitlines()[0] == str(direct.value).splitlines()[0]


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("scalar", [100, 100.0, 1e25, -0.0])
def test_noninteger_prices_keep_float_schema_and_native_order(dtype: pl.DataType, scalar: int | float) -> None:
    frame = _frame([1e20, 2e20, None, 2.0, -0.0, 1.0, -math.inf, _NAN, 4.0], dtype)
    close = pl.col("close")
    lag = close.shift(1)
    expressions = [ti.roc(close, 1, scalar=scalar, talib=False), ti.rocp(close, 1, talib=False)]
    baseline = frame.select((scalar * (close - lag) / lag).alias("ROC_1"), ((close - lag) / lag).alias("ROCP_1"))
    actual = frame.lazy().select(expressions)
    assert actual.collect_schema() == baseline.schema == pl.Schema({"ROC_1": dtype, "ROCP_1": dtype})
    for result, expected in zip(actual.collect(), baseline, strict=True):
        _assert_returns(result, expected.to_list(), dtype=dtype, rtol=0)
        assert np.array_equal(
            np.signbit(result.to_numpy()[result.to_numpy() == 0]),
            np.signbit(expected.to_numpy()[expected.to_numpy() == 0]),
        )


@pytest.mark.parametrize("scalar", [100, 100.0])
def test_decimal_return_schema_matches_legacy_formula(scalar: int | float) -> None:
    frame = pl.Series("close", [Decimal("5.25"), Decimal("3.0"), Decimal("2.01")], dtype=pl.Decimal(20, 2)).to_frame()
    close = pl.col("close")
    lag = close.shift(1)
    expressions = [ti.roc(close, 1, scalar=scalar, talib=False), ti.rocp(close, 1, talib=False)]
    expected = frame.select((scalar * (close - lag) / lag).alias("ROC_1"), ((close - lag) / lag).alias("ROCP_1"))
    schema = pl.Schema(
        {"ROC_1": pl.Float64 if isinstance(scalar, float) else pl.Decimal(38, 2), "ROCP_1": pl.Decimal(38, 2)}
    )
    query = frame.lazy().select(expressions)
    assert query.collect_schema() == expected.schema == schema
    assert query.collect().equals(expected)


@pytest.mark.parametrize("execution", ["eager", "lazy"])
@pytest.mark.parametrize(
    "kind,scale,prices,scalar,expected",
    [
        ("ROC", 37, ["2", "1"], 100, None),
        ("ROC", 37, ["0.4", "0.6"], 5, Decimal("2.5")),
        ("ROCP", 37, ["9.9", "0"], 1, Decimal("-1")),
        ("ROCP", 2, ["9" * 36 + ".99", "0"], 1, Decimal("-1.00")),
    ],
    ids=["roc-null-product", "roc-representable-result", "rocp-scale-37", "rocp-large-scale-2"],
)
def test_full_precision_decimal_retains_historical_native_returns(
    execution: str, kind: str, scale: int, prices: list[str], scalar: int, expected: Decimal | None
) -> None:
    dtype = pl.Decimal(38, scale)
    frame = pl.Series("close", [Decimal(price) for price in prices], dtype=dtype).to_frame()
    if kind == "ROC":
        expr = ti.roc("close", 1, scalar=scalar, talib=False)
    else:
        expr = ti.rocp("close", 1, talib=False)

    name = f"{kind}_1"
    schema = pl.Schema({name: dtype})
    lazy = frame.lazy().select(expr)
    assert lazy.collect_schema() == schema
    result = frame.select(expr) if execution == "eager" else lazy.collect()
    assert result.schema == schema
    values = result[name]
    assert values.is_null().to_list() == [True, expected is None]
    assert values.to_list() == [None, expected]


@pytest.mark.parametrize("dtype,prices", [(pl.Int128, [2**126, 2**126 + 1]), (pl.UInt128, [2**126, 2**126 - 1])])
def test_excluded_native_integer_prices_keep_legacy_operation(dtype: pl.DataType, prices: list[int]) -> None:
    frame = _frame(prices, dtype)
    close = pl.col("close")
    lag = close.shift(1)
    result = frame.select(ti.roc(close, 1, talib=False), ti.rocp(close, 1, talib=False))
    expected = frame.select((100.0 * (close - lag) / lag).alias("ROC_1"), ((close - lag) / lag).alias("ROCP_1"))
    assert result.equals(expected)


def test_untyped_native_null_rocp_preserves_planned_and_materialized_dtype() -> None:
    frame = _frame([None, None], pl.Null)
    query = frame.lazy().select(ti.rocp("close", 1, talib=False))
    price = pl.col("close")
    previous = price.shift(1)
    reference = frame.lazy().select(((price - previous) / previous).alias("ROCP_1"))
    assert query.collect_schema() == reference.collect_schema()
    _assert_returns(query.collect().to_series(), [None, None], dtype=reference.collect().to_series().dtype)


@pytest.mark.parametrize("requested", [False, True])
def test_return_chunks_and_interleaved_groups_keep_separate_lags(requested: bool) -> None:
    anchor = 2**63
    first = [None, anchor + 1, anchor + 5, anchor, anchor + 7, None, anchor + 2]
    second = [anchor + 3, anchor + 1, anchor + 4, None, anchor + 2, anchor + 1, anchor]
    values = [price for pair in zip(first, second, strict=True) for price in pair]
    source = _frame(values, pl.UInt64).with_columns(pl.Series("stock", ["A", "B"] * len(first)))
    frame = pl.concat([source[:5], source[5:9], source[9:]], rechunk=False)
    assert frame.n_chunks() == 3
    expr = [_expression(kind, 2, requested).over("stock") for kind in _KINDS]
    query = frame.lazy().with_columns(expr)
    assert query.collect_schema() == pl.Schema(
        {"close": pl.UInt64, "stock": pl.String, "ROC_2": pl.Float64, "ROCP_2": pl.Float64}
    )
    result = query.collect()
    assert result.equals(source.with_columns(expr))
    for stock, group in [("A", first), ("B", second)]:
        group_result = result.filter(pl.col("stock") == stock)
        for kind, scale in (("ROC", 100), ("ROCP", 1)):
            expected = _fractional_returns(group, 2, scale)
            if requested and Imports["talib"]:
                expected = [_NAN if value is None else value for value in expected]
            _assert_returns(group_result[f"{kind}_2"], expected)


def _market_frame(
    prices: list[int | None], volumes: list[int | None], pdtype: pl.DataType, vdtype: pl.DataType
) -> pl.DataFrame:
    return _frame(prices, pdtype).with_columns(pl.Series("volume", volumes, dtype=vdtype))


def _compound_references(
    prices: list[int | None], volumes: list[int | None], length: int
) -> tuple[list[float | None], list[float | None]]:
    pvt_values: list[float | None] = []
    nvi_values: list[float | None] = []
    accumulated = Fraction(0)
    index = Fraction(1000)
    for row, (current, volume) in enumerate(zip(prices, volumes, strict=True)):
        lag_price = prices[row - length] if row >= length else None
        lag_volume = volumes[row - 1] if row else None
        if current is not None and lag_price is not None and volume is not None:
            accumulated += Fraction(current - lag_price, lag_price) * volume
            pvt_values.append(float(accumulated))
        else:
            pvt_values.append(None)
        if (
            current is not None
            and lag_price is not None
            and volume is not None
            and lag_volume is not None
            and volume < lag_volume
        ):
            index *= Fraction(current, lag_price)
        nvi_values.append(float(index))
    return pvt_values, nvi_values


def test_pvt_and_nvi_compound_independent_integer_returns() -> None:
    prices = [200, 100, 150, 50, 100, 40]
    volumes = [6, 5, 4, 3, 2, 1]
    frame = _market_frame(prices, volumes, pl.UInt8, pl.Int16)
    expected = _compound_references(prices, volumes, 1)
    assert expected == ([None, -2.5, -0.5, -2.5, -0.5, -1.1], [1000.0, 500.0, 750.0, 250.0, 500.0, 200.0])
    expressions = [ti.pvt("close", "volume"), ti.nvi("close", "volume")]
    actual = frame.lazy().select(expressions)
    assert actual.collect_schema() == pl.Schema({"PVT": pl.Float64, "NVI_1": pl.Float64})
    for column, series in zip(actual.collect(), expected, strict=True):
        _assert_returns(column, series)


@pytest.mark.parametrize("offset", [-20, -1, 0, 2, 20])
def test_mixed_integer_prices_and_nullable_volume_keep_compound_alignment(offset: int) -> None:
    prices = [200, 100, 300, 150, None, 200, 100, 150, 50, 100]
    volumes = [2**64 - 1, 0, 4, 4, 2, None, 1, 0, 5, 3]
    frame = _market_frame(prices, volumes, pl.Int16, pl.UInt64)
    expressions = [
        ti.pvt("close", "volume", drift=2, offset=offset),
        ti.nvi("close", "volume", length=2, offset=offset),
    ]
    outputs = frame.lazy().select(expressions).collect()
    for column, raw in zip(outputs, _compound_references(prices, volumes, 2), strict=True):
        expected = [raw[row - offset] if 0 <= row - offset < len(raw) else None for row in range(len(raw))]
        _assert_returns(column, expected)


@pytest.mark.parametrize("dtype,anchor", [(pl.Int64, 2**62), (pl.UInt64, 2**63)])
def test_nvi_deep_integer_decline_keeps_representable_selected_factor(dtype: pl.DataType, anchor: int) -> None:
    frame = _market_frame([anchor, 1], [2, 1], dtype, pl.Int8)
    actual = frame.select(ti.nvi("close", "volume")).to_series()
    _assert_returns(actual, [1000.0, float(Fraction(1000, anchor))])


@pytest.mark.parametrize(
    "dtype,volumes",
    [(pl.Int8, [127, -128, 127]), (pl.UInt64, [2**64 - 1, 0, 1]), (pl.Int64, [2**63 - 1, -(2**63), 2**63 - 1])],
)
def test_nvi_orders_original_integer_volume_even_on_floating_prices(dtype: pl.DataType, volumes: list[int]) -> None:
    frame = _frame([100.0, 50.0, 150.0], pl.Float64).with_columns(pl.Series("volume", volumes, dtype=dtype))
    _assert_returns(frame.select(ti.nvi("close", "volume")).to_series(), [1000.0, 500.0, 500.0])


def test_nvi_special_factors_distinguish_zero_division_and_missing_prices() -> None:
    frame = _market_frame([-10, 0, 0, None], [5, 4, 3, 2], pl.Int8, pl.UInt16)
    result = frame.select(ti.nvi("close", "volume")).to_series()
    _assert_returns(result, [1000.0, 0.0, _NAN, _NAN])
    assert result[1].hex() == (0.0).hex()

    positive_after_zero = _market_frame([None, 0, 4], [3, 2, 1], pl.Int8, pl.UInt16)
    _assert_returns(positive_after_zero.select(ti.nvi("close", "volume")).to_series(), [1000.0, 1000.0, math.inf])

    negative_after_zero = _market_frame([None, 0, -4], [3, 2, 1], pl.Int8, pl.UInt16)
    _assert_returns(negative_after_zero.select(ti.nvi("close", "volume")).to_series(), [1000.0, 1000.0, -math.inf])


def test_nvi_float32_retains_subtraction_factor_and_dtype() -> None:
    frame = _frame([4.0, 2.0, _NAN, 0.0, -3.0], pl.Float32).with_columns(
        pl.Series("volume", [10.0, 11.0, 10.0, math.inf, -math.inf], dtype=pl.Float32)
    )
    close, volume = pl.col("close"), pl.col("volume")
    lag = close.shift()
    factor = pl.when(volume.diff() < 0).then(1.0 + ((close - lag) * 1.0 / lag)).otherwise(1.0).fill_null(1.0)
    expected = frame.select((1000.0 * factor.cum_prod()).alias("NVI_1"))
    query = frame.lazy().select(ti.nvi("close", "volume"))
    assert query.collect_schema() == expected.schema == pl.Schema({"NVI_1": pl.Float32})
    assert query.collect().equals(expected)


def _kst_expected(
    prices: list[int], periods: tuple[int, int, int, int], warm: float | None
) -> tuple[list[float | None], list[float | None]]:
    first = max(periods)
    line = [
        sum(
            weight * Fraction(100 * (prices[row] - prices[row - period]), prices[row - period])
            for weight, period in enumerate(periods, start=1)
        )
        for row in range(first, len(prices))
    ]
    return (
        [warm] * first + [float(value) for value in line],
        [None] + [warm] * first + [float((left + right) / 2) for left, right in zip(line[:-1], line[1:], strict=True)],
    )


def _assert_kst(frame: pl.DataFrame, prices: list[int], periods: tuple[int, int, int, int], warm: float | None) -> None:
    expr = ti.kst(
        "close",
        signal=2,
        roc1=periods[0],
        roc2=periods[1],
        roc3=periods[2],
        roc4=periods[3],
        sma1=1,
        sma2=1,
        sma3=1,
        sma4=1,
    )
    line_name = "KST_" + "_".join(map(str, periods)) + "_1_1_1_1"
    name = f"{line_name}_2"
    query = frame.lazy().select(expr)
    schema = pl.Schema({name: pl.Struct({line_name: pl.Float64, "KSTs_2": pl.Float64})})
    assert query.collect_schema() == schema
    result = query.collect()
    assert result.schema == schema
    assert result[name].null_count() == 0
    for column, expected in zip(result.unnest(name), _kst_expected(prices, periods, warm), strict=True):
        _assert_returns(column, expected)


def test_kst_native_length_one_returns_feed_both_ordered_fields() -> None:
    prices = [200, 100, 150, 50, 100, 40]
    _assert_kst(_frame(prices, pl.UInt8), prices, (1, 1, 1, 1), None)


@_C
def test_kst_eligible_c_components_preserve_wide_integer_unit_moves() -> None:
    anchor = 2**63
    prices = [anchor + price for price in [1, 5, 0, 6, 2, 9, 4, 8, 7, 3]]
    _assert_kst(_frame(prices, pl.UInt64), prices, (2, 3, 4, 5), _NAN)


def test_coppock_applies_existing_weighted_mean_to_two_corrected_rates() -> None:
    prices = [200, 100, 150, 50, 100, 40]
    total = [
        sum(Fraction(100 * (prices[row] - prices[row - lag]), prices[row - lag]) for lag in (1, 2))
        for row in range(2, len(prices))
    ]
    expected = [_NAN] * 3 + [float((left + 2 * right) / 3) for left, right in zip(total[:-1], total[1:], strict=True)]
    frame = _frame(prices, pl.UInt8)
    query = frame.lazy().select(ti.coppock("close", length=2, fast=1, slow=2))
    assert query.collect_schema() == pl.Schema({"COPC_1_2_2": pl.Float64})
    _assert_returns(query.collect().to_series(), expected, rtol=5e-15)


def test_return_and_volume_consumers_accessors_and_study_keep_existing_names() -> None:
    frame = _market_frame([200, 100, 150], [5, 4, 3], pl.UInt8, pl.UInt16)
    direct = frame.select(ti.roc("close", 1), ti.rocp("close", 1), ti.pvt("close", "volume"), ti.nvi("close", "volume"))
    names = ["ROC_1", "ROCP_1", "PVT", "NVI_1"]
    assert direct.columns == names
    assert frame.ti.roc(length=1, col_names=("ret",))["ret"].equals(direct["ROC_1"], check_names=False)
    for kind in ("roc", "rocp"):
        frame = getattr(frame.ti, kind)(length=1, append=True)
    frame = frame.ti.pvt(append=True).ti.nvi(append=True)
    assert frame.select(names).equals(direct)
    study = ti.Study(
        name="integer returns",
        ti=[dict(kind="roc", length=1), dict(kind="rocp", length=1), dict(kind="pvt"), dict(kind="nvi")],
    )
    collected = frame.select("close", "volume").ti.study(study, errors="raise")
    assert collected.select(names).equals(direct)
    _assert_returns(collected["NVI_1"], [1000.0, 500.0, 750.0])


def test_crsi_resolves_the_signed_integer_audit_residual() -> None:
    frame = _frame([127, 126, 125, 127, -128, 126, 125, 124], pl.Int8)
    expr = ti.crsi("close", length_rsi=2, length_streak=2, length_rank=2, talib=False)
    actual = frame.select(expr).to_series()
    promoted = frame.cast(pl.Float64).select(expr).to_series()
    # Close and streak scores are 800/2051 and 40 for the streaks
    # -1, -2, 1, -1. No historical return in the window is below the
    # current -255/127 return.
    expected = float((Fraction(800, 2051) + 40) / 3)
    assert actual[4] == pytest.approx(expected, rel=3e-15)
    assert promoted[4] == pytest.approx(expected, rel=3e-15)


def test_native_roc_negative_integral_scalar_on_uint128() -> None:
    frame = _frame([1, 2, 3, 4], pl.UInt128)
    query = frame.lazy().select(ti.roc("close", 1, scalar=-1, talib=False))
    assert query.collect_schema() == {"ROC_1": pl.Float64}
    expected = [None, -1.0, -0.5, -1.0 / 3.0]
    for engine in ("in-memory", "auto", "streaming"):
        _assert_returns(query.collect(engine=engine)["ROC_1"], expected, dtype=pl.Float64, rtol=0)
