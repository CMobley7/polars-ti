"""Exact supported integer products, volume states, and their public consumers."""

from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from math import isnan, nan
from typing import Literal

import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

import polars_ti as ti
from polars_ti.ma import _PL_MA_FUNCS
from polars_ti.maps import Imports

MODES = ("sma", "midpoint", "wma", "trima", "swma", "ema")


def _source(
    close: list[int | float | None],
    volume: list[int | float | None],
    close_dtype: pl.DataType = pl.Int64,
    volume_dtype: pl.DataType = pl.Int64,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "close": pl.Series(close, dtype=close_dtype),
            "volume": pl.Series(volume, dtype=volume_dtype),
        }
    )


def _collect(
    source: pl.DataFrame, expression: pl.Expr | list[pl.Expr], names: list[str], dtypes: list[pl.DataType]
) -> pl.DataFrame:
    query = source.lazy().select(expression)
    assert list(query.collect_schema().items()) == list(zip(names, dtypes, strict=True))
    result = source.select(expression)
    assert result.dtypes == dtypes
    for engine in ("auto", "streaming"):
        lazy = query.collect(engine=engine)
        assert lazy.dtypes == dtypes
        assert result.equals(lazy)
    return result


def _values(series: pl.Series, expected: list[int | float | None]) -> None:
    assert series.is_null().to_list() == [value is None for value in expected]
    for actual, value in zip(series.to_list(), expected, strict=True):
        if isinstance(value, float) and isnan(value):
            assert isnan(actual)
        else:
            assert actual == value


def _accelerated(requested: bool) -> bool:
    if requested and not Imports["talib"]:
        pytest.skip("TA-Lib is required for the actual C route")
    return requested


@pytest.mark.parametrize("requested", [False, True])
def test_obv_order_and_accumulation(requested: bool) -> None:
    accelerated = _accelerated(requested)
    maximum = 2**63 - 1
    vectors = [
        (_source([127, -128, 127, 126], [10, 8, 9, 7], pl.Int8, pl.Int8), [0, -8, 1, -6], 10, pl.Int64),
        (
            _source([0, 1, 2, 1, 0], [1, maximum, maximum, maximum, maximum]),
            [0, maximum, 2 * maximum, maximum, 0],
            1,
            pl.Int128,
        ),
        (_source([2**63, 2**63 + 1, 2**63], [2, 3, 5], pl.UInt64, pl.Float32), [0, 3, -2], 2, pl.Float32),
    ]
    for source, levels, first, native_dtype in vectors:
        result = _collect(
            source, ti.obv("close", "volume", talib=requested), ["OBV"], [pl.Float64 if accelerated else native_dtype]
        )
        _values(result["OBV"], [float(value + first) for value in levels] if accelerated else levels)


@pytest.mark.parametrize(("requested", "mode"), [(requested, mode) for requested in (False, True) for mode in MODES])
@pytest.mark.parametrize("first_volume", [0, 1])
def test_aobv_exact_private_levels(requested: bool, mode: str, first_volume: int) -> None:
    accelerated = _accelerated(requested)
    amount = 2**62
    source = _source([0, 1, 0], [first_volume, amount, 2 * amount - 1])
    first = first_volume if accelerated else 0
    levels = [first, first + amount, first + 1 - amount]
    dtype = pl.Float64 if accelerated else pl.Int128
    names = ["OBV", "OBV_min_2", "OBV_max_2", f"OBV{mode[0]}_2", f"OBV{mode[0]}_3", "AOBV_LR_2", "AOBV_SR_2"]
    result = _collect(
        source,
        ti.aobv("close", "volume", fast=2, slow=3, mamode=mode, talib=requested),
        names,
        [dtype] * 3 + [pl.Float64] * 2 + [pl.Int64] * 2,
    )
    publish = float if accelerated else int
    _values(result["OBV"], [publish(value) for value in levels])
    _values(result["OBV_min_2"], [None, publish(levels[0]), publish(levels[2])])
    _values(result["OBV_max_2"], [None, publish(levels[1]), publish(levels[1])])
    fast = Fraction(1, 2)
    slow = Fraction(1, 3)
    if mode == "midpoint":
        slow = fast
    elif mode in {"trima", "swma"}:
        slow = Fraction(amount + 1, 4)
    elif mode == "wma":
        fast, slow = Fraction(2 - amount, 3), Fraction(3 - amount, 6)
    elif mode == "ema":
        fast = Fraction(2 - amount, 3) + Fraction(amount, 6) - Fraction(amount, 3)
    missing = None if mode == "swma" or not accelerated and mode in {"sma", "midpoint"} else nan
    middle = Fraction(2 * amount, 3) if mode == "wma" else Fraction(amount, 2)
    _values(result[names[3]], [missing, float(middle + first), float(fast + first)])
    _values(result[names[4]], [missing, missing, float(slow + first)])
    _values(result[names[5]], [0, 0, 0])
    _values(result[names[6]], [0, 0, 0])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("narrow", [False, True])
def test_efi_exact_seed_and_recursive_cancellation(requested: bool, narrow: bool) -> None:
    _accelerated(requested)
    if narrow:
        amount = 2**30
        source = _source(
            [-amount, 0, amount, 0, amount - 1], [0, amount, amount, -amount, -amount - 1], pl.Int32, pl.Int32
        )
        observations = [amount**2] * 3 + [1 - amount**2]
    else:
        amount = 2**62
        source = _source([0, 1, 2, 3, 2], [0, amount + 1, amount + 1, amount + 1, amount - 1], pl.Int8)
        observations = [amount + 1] * 3 + [1 - amount]
    seed = Fraction(sum(observations[:3]), 3)
    next_value = (seed + observations[-1]) / 2
    result = _collect(source, ti.efi("close", "volume", length=3, talib=requested), ["EFI_3"], [pl.Float64])
    _values(result["EFI_3"], [nan, nan, nan, float(seed), float(next_value)])


@pytest.mark.parametrize("signed", [False, True])
def test_pvol_static_product_and_direction(signed: bool) -> None:
    maximum = 2**64 - 1
    vectors = [
        (_source([100, 110], [100, 100], pl.Int8, pl.Int8), [10000, 11000], [0, 11000], pl.Int16, pl.Int32),
        (_source([127, -128], [8, 8], pl.Int8, pl.Int8), [1016, -1024], [0, 1024], pl.Int16, pl.Int32),
        (
            _source([maximum, maximum - 1], [maximum, maximum], pl.UInt64, pl.UInt64),
            [maximum**2, (maximum - 1) * maximum],
            [0, -float((maximum - 1) * maximum)],
            pl.UInt128,
            pl.Float64,
        ),
    ]
    for source, raw, with_sign, raw_dtype, signed_dtype in vectors:
        result = _collect(
            source, ti.pvol("close", "volume", signed=signed), ["PVOL"], [signed_dtype if signed else raw_dtype]
        )
        _values(result["PVOL"], with_sign if signed else raw)


@pytest.mark.parametrize("requested", [False, True])
def test_obv_keeps_backend_nonfinite_and_gap_rules(requested: bool) -> None:
    accelerated = _accelerated(requested)
    nonfinite = _source([3, nan, 1, float("inf"), float("inf"), 1], [1, 2, 3, 4, 5, 6], pl.Float32)
    missing = _source([3, 1, 2, 3, None, 2, 3], [None, 7, 8, None, 10, 11, 12])
    expression = ti.obv("close", "volume", talib=requested)
    output_type = pl.Float64 if accelerated else pl.Int128
    result = _collect(nonfinite, expression, ["OBV"], [output_type])
    _values(result["OBV"], [1.0, 1.0, 1.0, 5.0, 5.0, -1.0] if accelerated else [0, 2, 5, 9, 14, 8])
    result = _collect(missing, expression, ["OBV"], [output_type])
    _values(result["OBV"], [nan, 7.0, 15.0, nan, nan, nan, nan] if accelerated else [None, 0, 8, None, 8, 8, 20])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_aobv_exact_grouped_chunked_levels(requested: bool, offset: int) -> None:
    accelerated = _accelerated(requested)
    amount = 2**62
    left = _source([0, 1, 0], [0, amount, 2 * amount - 1]).with_columns(pl.lit("left").alias("group"))
    right = _source([0, 1, 0], [1, amount, 2 * amount - 1]).with_columns(pl.lit("right").alias("group"))
    source = pl.concat([left, right], rechunk=False)
    assert source["close"].n_chunks() == 2
    formulas = ti.aobv("close", "volume", fast=2, slow=3, mamode="sma", talib=requested, offset=offset)
    output = source.lazy().select([expr.over("group") for expr in formulas]).collect()
    missing = nan if accelerated else None
    expected = pl.Series([missing, missing, 1 / 3], dtype=pl.Float64).shift(offset).to_list()
    expected.extend(pl.Series([missing, missing, 4 / 3 if accelerated else 1 / 3], dtype=pl.Float64).shift(offset))
    _values(output["OBVs_3"], expected)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("mode", MODES + ("unrecognized",))
def test_efi_preserves_each_reduction_boundary(requested: bool, mode: str) -> None:
    accelerated = _accelerated(requested)
    source = _source([0, 2**63 - 1, 1], [1, 1, 1])
    result = _collect(
        source, ti.efi("close", "volume", length=2, mamode=mode, talib=requested), ["EFI_2"], [pl.Float64]
    )
    final = float(Fraction(3 - 2**63, 3)) if mode == "wma" else 0.5
    unavailable = None if mode == "swma" or not accelerated and mode in ("sma", "midpoint") else nan
    _values(result["EFI_2"], [unavailable, unavailable, final])


@pytest.mark.parametrize("requested", [False, True])
def test_efi_gap_and_unstable_seed(requested: bool) -> None:
    accelerated = _accelerated(requested)
    source = _source([0, 1, 2, 3, 4, 5, 6], [0, 4, 8, None, 2, 9, 10])
    expression = ti.efi("close", "volume", length=2, talib=requested)
    result = source.select(expression)
    if not accelerated:
        _values(
            result["EFI_2"],
            [nan, nan, 6.0, 6.0, float(Fraction(10, 3)), float(Fraction(64, 9)), float(Fraction(244, 27))],
        )
        return

    import talib

    _values(result["EFI_2"], [nan, nan, 6.0, nan, nan, nan, nan])
    previous = talib.get_unstable_period("EMA")
    complete = _source([0, 1, 2, 3, 4, 5, 6], [0, 3, 3, 3, 1, -2, 4])
    try:
        talib.set_unstable_period("EMA", 2)
        result = complete.select(ti.efi("close", "volume", length=3, talib=True))
        _values(result["EFI_3"], [nan, nan, nan, nan, nan, 0.0, 2.0])
    finally:
        talib.set_unstable_period("EMA", previous)


OPTIONAL_MODES = ("dema", "fwma", "hma", "linreg", "pwma", "rma", "sinwma", "ssf", "t3", "tema", "vidya")


@pytest.mark.parametrize("mode", OPTIONAL_MODES)
def test_optional_wide_volume_smoothers_keep_legacy_input(mode: str) -> None:
    # The product wraps under the old Int32 arithmetic even when the original
    # sources are both 32-bit. The optional signal retains that old input.
    scale = 2**30
    source = _source([0, scale, 0, -scale, 0] * 8, [scale] * 40, pl.Int32, pl.Int32)
    old_product = pl.col("close").diff() * pl.col("volume")
    expr = ti.efi("close", "volume", length=3, mamode=mode, talib=False)
    assert (
        source.select(expr)
        .to_series()
        .equals(source.select(ti.ma(mode, old_product, 3, talib=False)).to_series(), check_names=False)
    )


@pytest.mark.parametrize("mode", OPTIONAL_MODES)
def test_optional_narrow_volume_smoothers_receive_exact_terms(mode: str) -> None:
    source = _source([100, 110, -128, 127, -100, -97, 90, 80, 110, 30, 31, -2] * 4, [100] * 48, pl.Int8, pl.Int8)
    exact = pl.col("close").cast(pl.Float64).diff() * pl.col("volume").cast(pl.Float64)
    expr = ti.efi("close", "volume", length=3, mamode=mode, talib=False)
    assert (
        source.select(expr)
        .to_series()
        .equals(source.select(ti.ma(mode, exact, 3, talib=False)).to_series(), check_names=False)
    )


def test_pvol_mixed_integer_rails_null_and_gap_direction() -> None:
    max_uint = 2**64 - 1
    max_int = 2**63 - 1
    min_int = -(2**63)
    source = _source(
        [min_int, max_int, None, min_int, min_int], [max_uint, max_uint, max_uint, None, max_uint], pl.Int64, pl.UInt64
    )
    result = _collect(source, ti.pvol("close", "volume"), ["PVOL"], [pl.Int128])
    _values(result["PVOL"], [min_int * max_uint, max_int * max_uint, None, None, min_int * max_uint])
    result = _collect(source, ti.pvol("close", "volume", signed=True), ["PVOL"], [pl.Int128])
    _values(result["PVOL"], [0, max_int * max_uint, None, None, 0])
    mixed = _source([2**63, 2**63 + 1, 2**63], [0.0, 3.0, 5.0], pl.UInt64, pl.Float32)
    result = mixed.select(ti.pvol("close", "volume", signed=True))
    _values(result["PVOL"], [0.0, float((2**63 + 1) * 3), -float(2**63 * 5)])


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("mode", OPTIONAL_MODES)
def test_aobv_optional_wide_levels_and_active_flags(requested: bool, mode: str) -> None:
    accelerated = _accelerated(requested)
    from polars_ti.trend.long_run import long_run
    from polars_ti.trend.short_run import short_run

    maximum = 2**63 - 1
    close = [0, 1, 2, 1, 0] * 12
    volumes = [1] + [maximum] * (len(close) - 1)
    source = _source(close, volumes)
    levels = [1 if accelerated else 0]
    for price, prior, amount in zip(close[1:], close[:-1], volumes[1:], strict=True):
        direction = (price > prior) - (price < prior)
        levels.append(levels[-1] + direction * amount)
    if accelerated:
        import talib

        historical = talib.OBV(
            source["close"].cast(pl.Float64).to_numpy(), source["volume"].cast(pl.Float64).to_numpy()
        )
    else:
        historical = [(value + 2**63) % 2**64 - 2**63 for value in levels]
    history = pl.DataFrame({"level": historical})
    fast = ti.ma(mode, "level", 2, talib=requested)
    slow = ti.ma(mode, "level", 3, talib=requested)
    expected = history.select(fast.alias("fast"), slow.alias("slow"), long_run(fast, slow), short_run(fast, slow))
    result = source.select(ti.aobv("close", "volume", 2, 3, mamode=mode, talib=requested))
    _values(result["OBV"], [float(level) for level in levels] if accelerated else levels)
    for actual, control in zip(list(result)[3:], expected, strict=True):
        assert actual.equals(control, check_names=False)


@pytest.mark.parametrize("dtype", [pl.UInt128, pl.Null])
def test_obv_excluded_original_price_preserves_native_route(dtype: pl.DataType) -> None:
    values = [3, 1, 2] if dtype == pl.UInt128 else [None, None, None]
    source = _source(values, [1, 2, 3], dtype)
    native = _collect(source, ti.obv("close", "volume", talib=False), ["OBV"], [pl.Int64])
    _values(native["OBV"], [0, 2, 5] if dtype == pl.UInt128 else [None] * 3)
    if Imports["talib"] and dtype == pl.Null:
        actual_c = _collect(source, ti.obv("close", "volume", talib=True), ["OBV"], [pl.Float64])
        _values(actual_c["OBV"], [nan] * 3)


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Decimal(20, 2), pl.Null])
def test_pvol_preserves_legacy_float_weak_literal_and_compound_expressions(signed: bool, dtype: pl.DataType) -> None:
    close, amount = pl.col("close"), pl.col("volume")
    source = _source([None] * 4 if dtype == pl.Null else [0, 1, 2, 3], [1, 2, 3, 4], dtype, pl.Float32)
    price = close / 2.0
    for left, right in ((price, amount), (amount * 1.001, price), (pl.lit(2), price)):
        # Preserve weak literal coercion and the floor's planned vs collected dtype.
        legacy = left * right
        if signed:
            difference = left.diff()
            sign = pl.when(difference > 0).then(1).when(difference < 0).then(-1).otherwise(0).fill_null(1)
            legacy *= sign
        expected = source.lazy().select(legacy.alias("PVOL"))
        actual = source.lazy().select(ti.pvol(left, right, signed=signed))
        assert actual.collect_schema() == expected.collect_schema()
        for engine in ("auto", "streaming"):
            assert actual.collect(engine=engine).equals(expected.collect(engine=engine))
        group = source.with_columns(pl.Series("group", [1, 1, 2, 2]))
        assert group.select(ti.pvol(left, right, signed=signed).over("group")).equals(
            group.select(legacy.alias("PVOL").over("group"))
        )


@pytest.mark.parametrize("mode", MODES)
def test_efi_empty_with_declared_integer_schema(mode: str) -> None:
    source = _source([], [], pl.Int8, pl.UInt64)
    result = _collect(source, ti.efi("close", "volume", length=2, mamode=mode, talib=False), ["EFI_2"], [pl.Float64])
    assert result.height == 0


@pytest.mark.skipif(not Imports["talib"], reason="actual C OBV seeds and NaN levels")
@pytest.mark.parametrize(("mode", "fast"), [("swma", 2), ("fwma", 2), ("sma", 1), ("midpoint", 1)])
def test_aobv_c_levels_keep_nan_for_native_signal_reducers(mode: str, fast: int) -> None:
    source = _source([3, 1, 2, 3, None, 2, 3], [None, 7, 8, None, 10, 11, 12], pl.Int8, pl.Int8)
    expected = pl.DataFrame({"level": [nan, 7.0, 15.0, nan, nan, nan, nan]})
    reference = expected.select(ti.ma(mode, "level", fast), ti.ma(mode, "level", 3))
    actual = source.select(ti.aobv("close", "volume", fast=fast, slow=3, mamode=mode, talib=True))
    for candidate, control in zip(list(actual)[3:5], reference, strict=True):
        assert candidate.equals(control, check_names=False)


@pytest.mark.parametrize("dtype", [pl.Boolean, pl.Null])
def test_efi_keeps_excluded_volume_product_lanes(dtype: pl.DataType) -> None:
    price, amount = pl.col("close"), pl.col("volume")
    if dtype == pl.Boolean:
        volumes = [True, False, True, True, None]
        source = _source([0, 2, 1, 3, None], volumes, pl.Int64, dtype)
    else:
        source = _source([None] * 5, [3, 2, 1, 2, 5], dtype, pl.Int64)
        price = price / 2.0
    change = price.diff()
    efi_expected = source.lazy().select(ti.ma("ema", change * amount, length=2, talib=False).alias("EFI_2"))
    efi_actual = source.lazy().select(ti.efi(price, amount, length=2, talib=False))
    assert efi_actual.collect_schema() == efi_expected.collect_schema()
    for engine in ("auto", "streaming"):
        assert efi_actual.collect(engine=engine).equals(efi_expected.collect(engine=engine))


def test_aobv_uses_archived_native_128bit_volume_formula() -> None:
    source = _source([0, 2, 1, 3, None], [3, 2, 1, 2, 5], pl.Int64, pl.UInt128)
    price, amount = pl.col("close"), pl.col("volume")
    started = (price.is_finite() & amount.is_finite()).fill_null(False).cum_max()
    change = price.diff()
    sign = (
        pl.when(~started.shift().fill_null(False))
        .then(0)
        .when(change > 0)
        .then(1)
        .when(change < 0)
        .then(-1)
        .otherwise(0)
    )
    original = pl.when(started).then(sign.cast(pl.UInt128, strict=False) * amount).cum_sum().alias("OBV")
    raw = source.lazy().select(original)
    actual = source.lazy().select(ti.aobv("close", "volume", talib=False, fast=2, slow=3))
    for engine in ("in-memory", "streaming"):
        expected = raw.collect(engine=engine)["OBV"]
        outputs = actual.collect(engine=engine)
        assert outputs["OBV"].dtype == expected.dtype == pl.UInt128
        _values(outputs["OBV"], expected.to_list())
        _values(outputs["OBV_min_2"], [None, 0, None, None, 4])
        _values(outputs["OBV_max_2"], [None, 2, None, None, 4])


@pytest.mark.parametrize("signed", [False, True])
def test_pvol_scalar_aggregate_preserves_parent_row_count(signed: bool) -> None:
    source = _source([1.0, 2.0, 4.0], [4, 5, 6], pl.Float64)
    combinations = (
        (pl.lit(0.1), pl.col("close").sum(), pl.Float64, 0.0 if signed else 0.1 * 7.0),
        (pl.col("close").min(), pl.col("close").sum(), pl.Float64, 0.0 if signed else 7.0),
        (pl.lit(3), pl.col("volume").sum(), pl.Int128, 0 if signed else 45),
        (pl.col("close").sum(), pl.lit(3), pl.Float64, 0.0 if signed else 21.0),
    )
    for price, amount, dtype, expected in combinations:
        baseline = price * amount
        if signed:
            change = price.diff()
            baseline *= pl.when(change > 0).then(1).when(change < 0).then(-1).otherwise(0).fill_null(1)
        old = source.lazy().select(baseline.alias("PVOL"))
        candidate = source.lazy().select(ti.pvol(price, amount, signed=signed))
        assert candidate.collect_schema()["PVOL"] == dtype
        for engine in ("auto", "streaming"):
            prior = old.collect(engine=engine)
            computed = candidate.collect(engine=engine)
            assert computed.dtypes == [dtype]
            # The floor's streaming optimizer can broadcast the original
            # signed real literal over the frame. Preserve its actual shape.
            _values(computed["PVOL"], [expected] * prior.height)


def test_obv_compound_null_volume_retains_original_engine_dtype() -> None:
    source = _source([1, 2, 3], [None] * 3, pl.Int64, pl.Null)
    price, amount = pl.col("close"), pl.col("volume") / 2.0
    start = (price.is_finite() & amount.is_finite()).fill_null(False).cum_max()
    change = price.diff()
    sign = (
        pl.when(~start.shift().fill_null(False)).then(0).when(change > 0).then(1).when(change < 0).then(-1).otherwise(0)
    )
    original = pl.when(start).then(sign * amount).cum_sum().alias("OBV")
    archived = source.lazy().select(original)
    actual = source.lazy().select(ti.obv(price, amount, talib=False))
    assert actual.collect_schema() == archived.collect_schema()
    for engine in ("auto", "streaming"):
        expected = archived.collect(engine=engine)
        computed = actual.collect(engine=engine)
        assert computed.dtypes == expected.dtypes
        assert computed.equals(expected)


def _legacy_obv(price: pl.Expr, volume: pl.Expr) -> pl.Expr:
    started = (price.is_finite() & volume.is_finite()).fill_null(False).cum_max()
    change = price.diff()
    side = (
        pl.when(~started.shift(1).fill_null(False))
        .then(0)
        .when(change > 0)
        .then(1)
        .when(change < 0)
        .then(-1)
        .otherwise(0)
    )
    return pl.when(started).then(side * volume).cum_sum()


def _legacy_aobv(price: pl.Expr, volume: pl.Expr, mode: str) -> list[pl.Expr]:
    from polars_ti.trend.long_run import long_run
    from polars_ti.trend.short_run import short_run

    raw = _legacy_obv(price, volume)
    fast = ti.ma(mode, raw, 2, talib=False)
    slow = ti.ma(mode, raw, 3, talib=False)
    return [
        raw.alias("OBV"),
        raw.rolling_min(2, min_samples=2).alias("OBV_min_2"),
        raw.rolling_max(2, min_samples=2).alias("OBV_max_2"),
        fast.alias(f"OBV{mode[0]}_2"),
        slow.alias(f"OBV{mode[0]}_3"),
        long_run(fast, slow, 2).alias("AOBV_LR_2"),
        short_run(fast, slow, 2).alias("AOBV_SR_2"),
    ]


def _assert_legacy_projection(
    source: pl.DataFrame,
    candidate: list[pl.Expr],
    baseline: list[pl.Expr],
    *,
    cold_streaming: bool = False,
) -> None:
    actual, original = source.lazy().select(candidate), source.lazy().select(baseline)
    schema = original.collect_schema()
    assert actual.collect_schema() == schema

    def compare_frames(checked: pl.DataFrame, expected: pl.DataFrame) -> None:
        assert checked.columns == expected.columns
        assert checked.height == expected.height
        assert checked.dtypes == expected.dtypes
        assert checked.equals(expected)

    def compare(
        checked_query: pl.LazyFrame, original_query: pl.LazyFrame, engine: Literal["auto", "streaming"]
    ) -> None:
        try:
            expected = original_query.collect(engine=engine)
        except (
            pl.exceptions.ShapeError,
            pl.exceptions.InvalidOperationError,
            pl.exceptions.PanicException,
            TypeError,
        ) as exc:
            with pytest.raises(type(exc)):
                checked_query.collect(engine=engine)
        else:
            compare_frames(checked_query.collect(engine=engine), expected)

    for engine in ("auto", "streaming"):
        compare(actual, original, engine)
    if cold_streaming:
        compare(source.lazy().select(candidate), source.lazy().select(baseline), "streaming")

    try:
        expected = source.select(baseline)
    except (
        pl.exceptions.ShapeError,
        pl.exceptions.InvalidOperationError,
        pl.exceptions.PanicException,
        TypeError,
    ) as exc:
        with pytest.raises(type(exc)):
            source.select(candidate)
    else:
        compare_frames(source.select(candidate), expected)


@pytest.mark.parametrize("indicator", ["efi", "aobv"])
def test_grouped_real_midpoint_preserves_scalar_projection(indicator: str) -> None:
    frame = _source([1, 2, 3, 4], [3, 4, 5, 6], pl.Float32, pl.Float64).with_columns(
        pl.Series("group", ["a", "a", "b", "b"])
    )
    price, amount = pl.col("close").mean(), pl.col("volume").max()
    if indicator == "efi":
        outputs = [ti.efi(price, amount, length=2, mamode="midpoint", talib=False)]
        historical = [ti.ma("midpoint", price.diff() * amount, length=2, talib=False).alias("EFI_2")]
    else:
        outputs = ti.aobv(price, amount, fast=2, slow=3, mamode="midpoint", talib=False)
        historical = _legacy_aobv(price, amount, "midpoint")
    for output, prior in zip(outputs, historical, strict=True):
        _assert_legacy_projection(frame, [output.over("group")], [prior.over("group")])
    _assert_legacy_projection(
        frame, [output.over("group") for output in outputs], [prior.over("group") for prior in historical]
    )


@pytest.mark.parametrize("indicator", ["efi", "aobv", "pvol"])
def test_lazy_aggregate_volume_outputs_keep_archived_shape(indicator: str) -> None:
    dtype = pl.Int64 if indicator == "pvol" else pl.Float32
    frame = _source([2, 6, 1, 8, 5], [3, 1, 4, 7, 2], dtype, dtype)
    price, amount = pl.col("close").sum(), pl.col("volume").max()
    if indicator == "pvol":
        for price, amount in ((price, amount), (pl.col("close").max(), pl.lit(3))):
            query = frame.lazy().select(ti.pvol(price, amount, signed=True))
            assert query.collect_schema().dtypes() == [pl.Int128]
            for engine in ("auto", "streaming"):
                _values(query.collect(engine=engine)["PVOL"], [0])
        return
    if indicator == "efi":
        outputs = [ti.efi(price, amount, length=2, talib=False)]
        historical = [ti.ma("ema", price.diff() * amount, length=2, talib=False).alias("EFI_2")]
    else:
        outputs = ti.aobv(price, amount, fast=2, slow=3, talib=False)
        historical = _legacy_aobv(price, amount, "ema")
    _assert_legacy_projection(frame, outputs, historical)


@pytest.mark.parametrize(
    ("price_dtype", "volume_dtype"), [(pl.Float32, pl.Float32), (pl.Decimal(20, 2), pl.Int64), (pl.UInt128, pl.Int64)]
)
def test_signed_pvol_filtered_excluded_paths_preserve_engine_errors(
    price_dtype: pl.DataType, volume_dtype: pl.DataType
) -> None:
    frame = _source([2, 6, 1, 8, 5], [3, 1, 4, 7, 2], price_dtype, volume_dtype).with_columns(
        pl.Series("selected", [True, False, True, True, False])
    )
    price, amount = pl.col("close").filter("selected"), pl.col("volume").filter("selected")
    change = price.diff()
    sign = pl.when(change > 0).then(1).when(change < 0).then(-1).otherwise(0).fill_null(1)
    _assert_legacy_projection(frame, [ti.pvol(price, amount, signed=True)], [(price * amount * sign).alias("PVOL")])


def test_scalar_integral_efi_does_not_invent_observations() -> None:
    frame = _source([2, 6, 1, 8, 5], [3, 1, 4, 7, 2])
    price, amount = pl.col("close").sum(), pl.col("volume").max()
    result = _collect(frame, ti.efi(price, amount, length=2, talib=False), ["EFI_2"], [pl.Float64])
    _values(result["EFI_2"], [nan])


def test_scalar_aggregate_with_literal_series_keeps_series_length() -> None:
    frame = _source([1, 4, 3, 6, 2, 8], [3, 4, 5, 6, 7, 8], pl.Float32, pl.Float32)
    price, amount = pl.lit(pl.Series([1.0, 2.0], dtype=pl.Float32)), pl.col("volume").sum()
    outputs, historical = ti.aobv(price, amount, fast=2, slow=3, talib=False), _legacy_aobv(price, amount, "ema")
    _assert_legacy_projection(frame, outputs, historical)


@pytest.mark.parametrize("mode", ["ema", "midpoint"])
def test_grouped_aobv_excluded_compound_volume_keeps_engine_schema(mode: str) -> None:
    frame = _source([0, 2, 1, 3, None], [None] * 5, pl.Int64, pl.Null).with_columns(pl.Series("group", ["all"] * 5))
    price, amount = pl.col("close"), pl.col("volume") / 2.0
    outputs = ti.aobv(price, amount, fast=2, slow=3, mamode=mode, talib=False)
    historical = _legacy_aobv(price, amount, mode)
    _assert_legacy_projection(
        frame, [output.over("group") for output in outputs], [prior.over("group") for prior in historical]
    )


def test_signed_pvol_filtered_uint64_use_exact_directions_on_all_engines() -> None:
    maximum = 2**64 - 1
    frame = _source([maximum - 1, 0, maximum, 1, 3], [maximum, 3, 3, 5, 10], pl.UInt64, pl.UInt64)
    frame = frame.with_columns(pl.Series("selected", [True, False, True, True, False]))
    price, amount = pl.col("close").filter("selected"), pl.col("volume").filter("selected")
    result = _collect(frame, ti.pvol(price, amount, signed=True), ["PVOL"], [pl.Float64])
    _values(result["PVOL"], [0.0, float(3 * maximum), -5.0])


@pytest.mark.parametrize("filter_first", [False, True])
def test_signed_pvol_filtered_fractional_decimal_keeps_original_direction(filter_first: bool) -> None:
    frame = pl.DataFrame(
        {
            "close": pl.Series(
                [Decimal(".01"), Decimal(".02"), Decimal(".03"), Decimal(".02"), Decimal(".01")],
                dtype=pl.Decimal(20, 2),
            ),
            "volume": [3, 1, 4, 7, 2],
            "selected": [True, False, True, True, False],
        }
    )
    raw, amount = pl.col("close"), pl.col("volume").filter("selected")
    price = raw.filter("selected") / 3.0 if filter_first else (raw / 3.0).filter("selected")
    change = price.diff()
    direction = pl.when(change > 0).then(1).when(change < 0).then(-1).otherwise(0).fill_null(1)
    _assert_legacy_projection(
        frame, [ti.pvol(price, amount, signed=True)], [(price * amount * direction).alias("PVOL")]
    )


@pytest.mark.parametrize("layout", ["aggregates", "filtered", "series"])
def test_real_midpoint_preserves_shortened_projection_in_all_engines(layout: str) -> None:
    frame = _source([2, 3, 4, 5, 6], [6, 5, 4, 3, 2], pl.Float32, pl.Float64)
    price, amount = pl.col("close"), pl.col("volume")
    if layout == "aggregates":
        price, amount = price.sum(), amount.max()
    elif layout == "filtered":
        above = price > 3
        price, amount = price.filter(above), amount.filter(above)
    else:
        price, amount = pl.lit(pl.Series([2.0, 3.0], dtype=pl.Float32)), amount.max()
    actual = ti.aobv(price, amount, fast=2, slow=3, mamode="midpoint", talib=False)
    expected = _legacy_aobv(price, amount, "midpoint")
    for computed, original in zip(actual, expected, strict=True):
        _assert_legacy_projection(frame, [computed], [original], cold_streaming=True)
    _assert_legacy_projection(frame, actual, expected, cold_streaming=True)


@pytest.mark.parametrize("price_dtype", [pl.Float32, pl.Decimal(20, 2), pl.UInt128])
@pytest.mark.parametrize("layout", ["gather", "drop_nulls", "unique", "gather_every", "sorted_head"])
def test_signed_pvol_original_shortened_paths_preserve_engine_errors(price_dtype: pl.DataType, layout: str) -> None:
    volume_dtype = pl.Float64 if price_dtype == pl.Float32 else pl.Int64
    frame = _source([2, None, 3, 4, None, 6, 1], [5, None, 8, 7, None, 2, 11], price_dtype, volume_dtype)

    def shorten(expr: pl.Expr) -> pl.Expr:
        if layout == "gather":
            return expr.gather([0, 2, 3])
        if layout == "drop_nulls":
            return expr.drop_nulls()
        if layout == "unique":
            return expr.unique(maintain_order=True)
        if layout == "gather_every":
            return expr.gather_every(2)
        return expr.sort().head(4)

    source = pl.col("close")
    if price_dtype == pl.Decimal(20, 2):
        source = source / 2.0
    price, amount = shorten(source), shorten(pl.col("volume"))
    change = price.diff()
    direction = pl.when(change > 0).then(1).when(change < 0).then(-1).otherwise(0).fill_null(1)
    _assert_legacy_projection(
        frame, [ti.pvol(price, amount, signed=True)], [(price * amount * direction).alias("PVOL")], cold_streaming=True
    )


@pytest.mark.parametrize(("dtype", "expected"), [(pl.Int8, pl.Int64), (pl.UInt64, pl.Float64)])
def test_signed_pvol_supported_scalar_aggregates_preserve_one_row(dtype: pl.DataType, expected: pl.DataType) -> None:
    if dtype == pl.Int8:
        frame = _source([2, 6, 1, 8, 5], [5, 8, 7, 2, 11], dtype, dtype)
        price, amount = pl.col("close").max(), pl.lit(3)
    else:
        frame = _source([2, None, 3, 4, None, 6, 1], [5, None, 8, 7, None, 2, 11], dtype, dtype)
        price, amount = pl.col("close").first(), pl.col("volume").sum()
    _values(_collect(frame, ti.pvol(price, amount, signed=True), ["PVOL"], [expected])["PVOL"], [0])


@pytest.mark.parametrize(
    ("indicator", "price_dtype", "volume_dtype"),
    [
        ("efi", pl.Int16, pl.Int16),
        ("efi", pl.Int8, pl.Float32),
        ("aobv", pl.Int16, pl.Int16),
        ("aobv", pl.Int8, pl.Float32),
        ("aobv", pl.Float32, pl.Int16),
    ],
)
def test_grouped_eligible_midpoint_keeps_scalar_availability(
    indicator: str, price_dtype: pl.DataType, volume_dtype: pl.DataType
) -> None:
    frame = _source([1, 2, 3, 4], [3, 4, 5, 6], price_dtype, volume_dtype).with_columns(
        pl.Series("group", ["a", "a", "b", "b"])
    )
    price, amount = pl.col("close").sum(), pl.col("volume").max()
    if indicator == "efi":
        expressions = [ti.efi(price, amount, 2, mamode="midpoint", talib=False)]
        fields = {"EFI_2": [None] * 4}
        dtypes = [pl.Float64]
    else:
        expressions = ti.aobv(price, amount, fast=2, slow=3, mamode="midpoint", talib=False)
        fields = {
            "OBV": [0] * 4,
            "OBV_min_2": [None] * 4,
            "OBV_max_2": [None] * 4,
            "OBVm_2": [None] * 4,
            "OBVm_3": [None] * 4,
            "AOBV_LR_2": [0] * 4,
            "AOBV_SR_2": [0] * 4,
        }
        raw_type = pl.Float32 if volume_dtype == pl.Float32 else pl.Int64
        average_type = pl.Float32 if volume_dtype == pl.Float32 else pl.Float64
        dtypes = [raw_type] * 3 + [average_type] * 2 + [pl.Int64] * 2
    outputs = [expr.over("group") for expr in expressions]
    expected_schema = pl.Schema(dict(zip(fields, dtypes, strict=True)))
    assert frame.lazy().select(outputs).collect_schema() == expected_schema
    for group in [outputs, *([expr] for expr in outputs)]:
        query = frame.lazy().select(group)
        schema = query.collect_schema()
        for result in (frame.select(group), query.collect(), query.collect(engine="streaming")):
            assert result.columns == schema.names()
            assert result.dtypes == schema.dtypes()
            for name in result.columns:
                _values(result[name], fields[name])


def _container_frame(price_type: pl.DataType = pl.Float32, volume_type: pl.DataType = pl.Float64) -> pl.DataFrame:
    return _source(
        [None] * 6 if price_type == pl.Null else [1, 4, 5, 2, 1, 3],
        [None] * 6 if volume_type == pl.Null else [2, 3, 4, 2, 7, 3],
        price_type,
        volume_type,
    ).with_columns(pl.Series("group", [0, 1] * 3))


@pytest.mark.parametrize("scale", [2, 6])
def test_native_obv_and_aobv_preserve_decimal_subscale_direction(scale: int) -> None:
    prices = (
        ["1.02", "1.03", "1.04", "1.03", "1.02", "1.03", "0.01", "0.03"]
        if scale == 2
        else ["1.000002", "1.000003", "1.000004", "1.000003", "1.000002", "1.000003", "0.000001", "0.000003"]
    )
    frame = pl.DataFrame(
        {
            "group": [0] * 4 + [1] * 4,
            "close": pl.Series(list(map(Decimal, prices)), dtype=pl.Decimal(20, scale)),
            "volume": pl.Series([3, 4, 5, 6, 7, 8, 9, 10], dtype=pl.Float32),
        }
    )
    close, volume = pl.col("close") / 2.0, pl.col("volume")
    raw = ti.obv(close, volume, talib=False)
    aobv = ti.aobv(close, volume, fast=2, slow=3, mamode="midpoint", talib=False)
    historical = _legacy_aobv(close, volume, "midpoint")
    for grouped in (False, True):
        for fields, expected in (([raw], historical[:1]), (aobv, historical)):
            actual = [field.over("group") for field in fields] if grouped else fields
            original = [field.over("group") for field in expected] if grouped else expected
            _assert_legacy_projection(frame, actual, original, cold_streaming=True)
    _values(frame.select(raw.over("group"))["OBV"], [0, 4, 9, 3, 0, 8, -1, 9])
    _assert_legacy_projection(
        frame, ti.aobv(close, volume, fast=2, slow=3, mamode="sma", talib=False), _legacy_aobv(close, volume, "sma")
    )


@pytest.mark.parametrize("divide_price", [False, True])
def test_native_midpoint_efi_retains_grouped_physical_null_dtype(divide_price: bool) -> None:
    frame = _container_frame(pl.Null, pl.Null)
    price, volume = pl.col("close"), pl.col("volume") / 2.0
    if divide_price:
        price = price / 2.0
    actual = ti.efi(price, volume, 2, mamode="midpoint", talib=False)
    expected = ti.ma("midpoint", price.diff() * volume, 2, talib=False).alias("EFI_2")
    for build in (
        lambda source, value: source.select(value),
        lambda source, value: source.select(value.over("group")),
        lambda source, value: source.group_by("group", maintain_order=True).agg(value),
    ):
        assert_frame_equal(build(frame, actual), build(frame, expected), check_exact=True)
        for engine in ("auto", "streaming"):
            for primed in (False, True):
                left, right = build(frame.lazy(), actual), build(frame.lazy(), expected)
                if primed:
                    assert left.collect_schema() == right.collect_schema()
                try:
                    control = right.collect(engine=engine)
                except pl.exceptions.SchemaError as error:
                    # The original streaming rolling node rejects its all-null
                    # input's materialized type. The fallback keeps the raw
                    # product's shape and missing mask on that engine.
                    assert "type Float64 is incompatible with expected type Null" in str(error)
                    control = build(frame.lazy(), (price.diff() * volume).alias("EFI_2")).collect(engine=engine)
                    assert control["EFI_2"].dtype == pl.Float64
                    assert control["EFI_2"].null_count() == frame.height
                assert_frame_equal(left.collect(engine=engine), control, check_exact=True)


@pytest.mark.parametrize(("scale", "divisor"), [(2, 2.0), (5, 3.0), (9, 2.0)])
def test_grouped_sma_aobv_on_decimal_expression_preserves_full_projection(scale: int, divisor: float) -> None:
    divisor_of_inputs = Decimal(10) ** scale
    prices = [Decimal(10**scale + cents) / divisor_of_inputs for cents in (2, 3, 4, 3, 2, 5)]
    frame = pl.DataFrame(
        {
            "group": [0, 1, 0, 1, 0, 1],
            "price": pl.Series(prices, dtype=pl.Decimal(20, scale)),
            "volume": pl.Series([3, 4, 5, 6, 7, 8], dtype=pl.Float32),
        }
    )
    outputs = ti.aobv(pl.col("price") / divisor, "volume", fast=2, slow=3, mamode="sma", talib=False)
    expected = pl.DataFrame(
        {
            "group": [0, 1],
            "OBV": pl.Series([[0.0, 5.0, -2.0], [0.0, 0.0, 8.0]], dtype=pl.List(pl.Float32)),
            "OBV_min_2": pl.Series([[None, 0.0, -2.0], [None, 0.0, 0.0]], dtype=pl.List(pl.Float32)),
            "OBV_max_2": pl.Series([[None, 5.0, 5.0], [None, 0.0, 8.0]], dtype=pl.List(pl.Float32)),
            "OBVs_2": [[None, 2.5, 1.5], [None, 0.0, 4.0]],
            "OBVs_3": [[None, None, 1.0], [None, None, 8 / 3]],
            "AOBV_LR_2": [[0, 0, 0], [0, 0, 0]],
            "AOBV_SR_2": [[0, 0, 0], [0, 0, 0]],
        }
    )
    for indices in ((0,), (3,), (0, 3), tuple(range(7))):
        fields = [outputs[index] for index in indices]
        baseline = expected.select("group", *(expected.columns[index + 1] for index in indices))
        assert_frame_equal(frame.group_by("group", maintain_order=True).agg(fields), baseline, check_exact=True)
        for engine in ("auto", "streaming"):
            for primed in (False, True):
                query = frame.lazy().group_by("group", maintain_order=True).agg(fields)
                if primed:
                    assert query.collect_schema() == baseline.schema
                assert_frame_equal(query.collect(engine=engine), baseline, check_exact=True)


@pytest.mark.skipif(not Imports["talib"], reason="requires the actual TA-Lib binding")
@pytest.mark.parametrize(
    ("period", "error", "message"),
    [(100_001, Exception, "TA_BAD_PARAM"), (2**31, OverflowError, "too large")],
)
@pytest.mark.parametrize("indicator", ["efi", "aobv"])
def test_c_volume_signal_preserves_large_period_binding_errors(
    period: int, error: type[Exception], message: str, indicator: str
) -> None:
    import numpy as np
    import talib

    with pytest.raises(error, match=message) as binding:
        talib.EMA(np.zeros(1, dtype=np.float64), timeperiod=period)

    source = _source([0, 2, 1, 3], [1, 2, 3, 4])
    if indicator == "aobv":
        fields = ti.aobv("close", "volume", fast=period, slow=period, mamode="ema", talib=True)
        _values(source.select(fields[0])["OBV"], [1.0, 3.0, 0.0, 4.0])
        expression = fields[3]
    else:
        expression = ti.efi("close", "volume", length=period, mamode="ema", talib=True)
    with pytest.raises(type(binding.value), match=message):
        source.select(expression)


@pytest.mark.parametrize("mode", sorted(_PL_MA_FUNCS))
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("close_dtype", [pl.UInt64, pl.Int64])
@pytest.mark.parametrize("size", [0, 6, 32])
def test_efi_uint64_volume_preserves_selected_smoother(
    mode: str, requested: bool, close_dtype: pl.DataType, size: int
) -> None:
    if size == 6:
        prices, volumes = [10, 12, 11, 15, 14, 18], [100, 120, 110, 150, 140, 180]
    else:
        prices = [2**53 + level for level in ([0, 1, 4, 3] * 8)[:size]]
        volumes = ([4, 8, 12, 16] * 8)[:size]
    source = _source(prices, volumes, close_dtype, pl.UInt64)
    # Form signed changes before the historical real MA input conversion.
    # The first value is unobserved even on a fully populated source.
    terms = pl.Series(
        "force",
        [
            None,
            *(
                (current - prior) * amount
                for prior, current, amount in zip(prices[:-1], prices[1:], volumes[1:], strict=True)
            ),
        ]
        if size
        else [],
        dtype=pl.Float64,
    )
    expected = terms.to_frame().select(ti.ma(mode, "force", 3, talib=requested)).to_series().alias("EFI_3")
    query = source.lazy().select(ti.efi("close", "volume", 3, mamode=mode, talib=requested))
    assert query.collect_schema() == {"EFI_3": expected.dtype}
    for engine in ("in-memory", "auto", "streaming"):
        actual = query.collect(engine=engine)["EFI_3"]
        assert_series_equal(actual, expected, rel_tol=2e-13, abs_tol=1e-13)


def test_efi_null_midpoint_preserves_one_scalar_per_group() -> None:
    source = pl.DataFrame({"group": [0, 0, 1, 1, 1, 2], "volume": [None] * 6}).lazy()
    close, volume = pl.lit(None), pl.col("volume").first() / 2.0
    public = ti.efi(close, volume, 2, mamode="midpoint", talib=False)
    reference = ti.ma("midpoint", close.diff() * volume, 2, talib=False).alias("EFI_2")
    actual = source.group_by("group", maintain_order=True).agg(public)
    expected = source.group_by("group", maintain_order=True).agg(reference)
    for engine in ("in-memory", "auto", "streaming"):
        control = expected.collect(engine=engine)
        assert control["EFI_2"].to_list() == [None] * 3
        assert_frame_equal(actual.collect(engine=engine), control, check_exact=True)


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("named", [False, True])
def test_efi_null_midpoint_preserves_compound_projection_and_offsets(offset: int, named: bool) -> None:
    frame = _container_frame(pl.Null, pl.Null).lazy()
    price, volume = pl.col("close"), pl.col("volume") / 2.0
    if named:
        frame = frame.with_columns(adjusted=volume)
        volume = pl.col("adjusted")
    product = price.diff() * volume
    control = ti.ma("midpoint", product, 2, talib=False).shift(offset).alias("EFI_2")
    candidate = frame.select(ti.efi(price, volume, 2, mamode="midpoint", talib=False, offset=offset))
    assert candidate.collect_schema() == frame.select(control).collect_schema()
    for engine in ("in-memory", "auto", "streaming"):
        if named and pl.__version__ == "1.44.2" and engine != "streaming":
            # The historical named projection rejects the in-memory rolling
            # Null input. The streaming engine implements that projection.
            with pytest.raises(pl.exceptions.InvalidOperationError, match="rolling_min.*dtype.*null"):
                candidate.collect(engine=engine)
            continue
        actual = candidate.collect(engine=engine)
        assert actual.height == 6
        assert actual["EFI_2"].null_count() == 6
        # Flat streaming in 2.x lowers the declared Null product to Float64.
        expected = product.alias("EFI_2") if pl.__version__.startswith("2.") and engine != "in-memory" else control
        if named and pl.__version__ == "1.44.2":
            _values(actual["EFI_2"], [None] * 6)
            assert actual["EFI_2"].dtype == pl.Null
        else:
            assert_frame_equal(actual, frame.select(expected).collect(engine=engine), check_exact=True)


@pytest.mark.parametrize("engine", ["auto", "in-memory", "streaming"])
@pytest.mark.parametrize("typed", [False, True], ids=["null", "typed"])
@pytest.mark.parametrize("projection", ["raw", "min", "max", "full"])
def test_aobv_literal_close_reduced_null_volume(
    engine: Literal["auto", "in-memory", "streaming"], typed: bool, projection: str
) -> None:
    frame = pl.Series("volume", [None] * 6, dtype=pl.Null).to_frame().lazy()
    close = pl.lit(1)
    volume = pl.col("volume")
    if typed:
        volume = volume.cast(pl.Float64)
    amount = volume.first() / 2.0
    fields = ti.aobv(close, amount, fast=2, slow=3, mamode="ema", talib=False)
    controls = _legacy_aobv(close, amount, "ema")
    indices = {"raw": 0, "min": 1, "max": 2}
    actual = frame.select(fields if projection == "full" else fields[indices[projection]])
    control = frame.select(controls if projection == "full" else controls[indices[projection]])
    assert actual.collect_schema() == control.collect_schema()

    try:
        expected = control.collect(engine=engine)
    except pl.exceptions.SchemaError as error:
        assert not typed and engine in ("auto", "streaming") and projection in ("min", "max", "full")
        assert str(error).splitlines()[0] == "type Float64 is incompatible with expected type Int32"
        expected = control.collect(engine="in-memory")
    observed = actual.collect(engine=engine)
    assert observed.schema == expected.schema
    assert observed.height == 1
    assert observed.equals(expected)
    physical = pl.Int32 if pl.__version__ == "1.41.1" and not typed else pl.Float64
    if projection == "full":
        assert observed.dtypes == [physical] * 3 + [pl.Float64] * 2 + [pl.Int64] * 2
        for column, values in zip(observed, [[None]] * 3 + [[nan]] * 2 + [[0]] * 2, strict=True):
            _values(column, values)
    else:
        assert observed.dtypes == [physical]
        _values(observed.to_series(), [None])


@pytest.mark.parametrize("engine", ["eager", "auto", "in-memory", "streaming"])
@pytest.mark.parametrize("magnitude", [2**80, 2**80 + 1])
def test_aobv_uint128_aggregate_observed_carrier(
    engine: Literal["eager", "auto", "in-memory", "streaming"], magnitude: int
) -> None:
    source = _source([1, 2, 1, 3, None, 2], [magnitude, 2, 3, 4, 5, 6], pl.Int8, pl.UInt128)
    close, amount = pl.col("close"), pl.col("volume").first()
    fields = ti.aobv(close, amount, fast=2, slow=3, mamode="ema", talib=False)
    control = _legacy_aobv(close, amount, "ema")[0]
    raw = ti.obv(close, amount, talib=False)

    def collect(expressions: pl.Expr | list[pl.Expr]) -> pl.DataFrame:
        if engine == "eager":
            return source.select(expressions)
        return source.lazy().select(expressions).collect(engine=engine)

    levels = [0, magnitude, None, 2 * magnitude, 2 * magnitude, 2 * magnitude]
    minima = [None, 0, None, None, 2 * magnitude, 2 * magnitude]
    maxima = [None, magnitude, None, None, 2 * magnitude, 2 * magnitude]
    if pl.__version__ == "1.44.2":
        if engine == "streaming":
            with pytest.raises(
                pl.exceptions.PanicException, match="type Int64 is incompatible with expected type Int128"
            ):
                collect(fields[0])
            full = collect(fields)
            assert full.dtypes[:3] == [pl.Int128] * 3
            for column, expected in zip(list(full)[:3], [levels, minima, maxima], strict=True):
                _values(column, expected)
        else:
            projected = collect(fields[0]).to_series()
            assert projected.dtype == pl.Int64
            _values(projected, [0, None, None, None, None, None])
        return
    if pl.__version__ == "1.41.1":
        for expression in (fields[0], control, raw):
            _values(collect(expression).to_series(), levels)
        assert source.lazy().select(fields[0]).collect_schema() == {"OBV": pl.Int64}
        assert collect(fields[0]).to_series().dtype == pl.Int128
        full = collect(fields)
        assert full.dtypes[:3] == [pl.Int128] * 3
        for column, expected in zip(list(full)[:3], [levels, minima, maxima], strict=True):
            _values(column, expected)
        return

    for expression in (fields[0], raw):
        _values(collect(expression).to_series(), levels)
    dtype_map = {
        "OBV": pl.UInt128,
        "OBV_min_2": pl.UInt128,
        "OBV_max_2": pl.UInt128,
        "OBVe_2": pl.Float64,
        "OBVe_3": pl.Float64,
        "AOBV_LR_2": pl.Int64,
        "AOBV_SR_2": pl.Int64,
    }
    assert list(source.lazy().select(fields).collect_schema().items()) == list(dtype_map.items())
    result = collect(fields)
    assert list(result.schema.items()) == list(dtype_map.items())
    for name, values in zip(tuple(dtype_map)[:3], [levels, minima, maxima], strict=True):
        _values(result[name], values)
    float_levels = pl.Series("levels", [None if level is None else float(level) for level in levels])
    averages = float_levels.to_frame().select(ti.ema("levels", 2, talib=False), ti.ema("levels", 3, talib=False))
    for name, expected in zip(("OBVe_2", "OBVe_3"), averages, strict=True):
        _values(result[name], expected.to_list())
    _values(result["AOBV_LR_2"], [0] * 6)
    _values(result["AOBV_SR_2"], [0] * 6)


@pytest.mark.parametrize("close_dtype", [pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32])
@pytest.mark.parametrize(
    "mode", ["dema", "fwma", "hma", "linreg", "pwma", "rma", "sinwma", "ssf", "t3", "tema", "vidya"]
)
@pytest.mark.parametrize("requested", [False, True])
def test_efi_uint64_zero_drift_preserves_narrow_close_smoother(
    close_dtype: pl.DataType, mode: str, requested: bool
) -> None:
    frame = _source([10, 13, 14, 14, 14, 14, 14], [100, 120, 110, 150, 140, 180, 90], close_dtype, pl.UInt64)
    expected = frame.with_columns(pl.lit(0.0).alias("force")).select(
        ti.ma(mode, "force", 2, talib=requested).alias("EFI_2")
    )
    query = frame.lazy().select(ti.efi("close", "volume", 2, mamode=mode, drift=0, talib=requested))
    for engine in ("in-memory", "auto", "streaming"):
        assert_frame_equal(query.collect(engine=engine), expected, check_exact=True)


@pytest.mark.parametrize("close_dtype", [pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32])
@pytest.mark.parametrize("drift", [-1, 1, 2])
def test_efi_uint64_legacy_product_rounds_before_narrow_close_multiplication(
    close_dtype: pl.DataType, drift: int
) -> None:
    prices = [10, 13, 14, 14, 14, 14, 14]
    volumes = [2122113841918720441] * 2 + [1591585381439040512, 1, 1, 1, 1]
    source = _source(prices, volumes, close_dtype, pl.UInt64)
    forces = [
        float(price - prices[index - drift]) * float(amount) if 0 <= index - drift < len(prices) else None
        for index, (price, amount) in enumerate(zip(prices, volumes, strict=True))
    ]
    expected = (
        pl.Series("force", forces, dtype=pl.Float64)
        .to_frame()
        .select(ti.ma("hma", "force", 2, talib=False).alias("EFI_2"))
    )
    query = source.lazy().select(ti.efi("close", "volume", 2, mamode="hma", drift=drift, talib=False))
    for engine in ("in-memory", "auto", "streaming"):
        assert_frame_equal(query.collect(engine=engine), expected, check_exact=True)


@pytest.mark.parametrize("context", ["flat", "window", "group"])
def test_efi_bare_null_midpoint_preserves_rolling_validation(context: str) -> None:
    frame = pl.DataFrame({"group": [0, 0, 1, 1, 1, 2], "close": [None] * 6, "volume": [None] * 6}).lazy()
    expr = ti.efi("close", "volume", 2, mamode="midpoint", talib=False)
    if context == "group":
        query = frame.group_by("group", maintain_order=True).agg(expr)
    else:
        query = frame.select(expr.over("group") if context == "window" else expr)
    for engine in ("in-memory", "auto", "streaming"):
        with pytest.raises(pl.exceptions.InvalidOperationError, match="rolling_(min|max).*dtype.*null"):
            query.collect(engine=engine)


@pytest.mark.parametrize("layout", ["vector", "literal", "computed-scalar", "computed-aggregate"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_efi_null_midpoint_grouped_matches_shifted_historical_shape(layout: str, offset: int) -> None:
    frame = pl.DataFrame({"group": [0, 0, 1, 1, 1, 2], "close": [None] * 6, "volume": [None] * 6}).lazy()
    close, volume = (
        (pl.col("close") / 2.0, pl.col("volume") / 2.0)
        if layout == "vector"
        else (pl.lit(None), pl.col("volume").first() / 2.0)
    )
    if layout == "computed-scalar":
        close = close / 2.0
    elif layout == "computed-aggregate":
        close = pl.col("close").first() / 2.0
    public = ti.efi(close, volume, 2, mamode="midpoint", talib=False, offset=offset)
    reference = ti.ma("midpoint", close.diff() * volume, 2, talib=False)
    if offset:
        reference = reference.shift(offset)
    reference = reference.alias("EFI_2")
    for actual, expected in (
        (
            frame.group_by("group", maintain_order=True).agg(public),
            frame.group_by("group", maintain_order=True).agg(reference),
        ),
        (frame.select(public.over("group")), frame.select(reference.over("group"))),
    ):
        for engine in ("in-memory", "auto", "streaming"):
            control = expected.collect(engine=engine)
            assert_frame_equal(actual.collect(engine=engine), control, check_exact=True)


@pytest.mark.parametrize("layout", ["direct", "aggregate", "opaque", "cast-callback"])
@pytest.mark.parametrize("amount", [2**80 + 1, 2**125 + 1, 2**126 + 1])
def test_aobv_uint128_midpoint_restores_historical_signed_boundary(layout: str, amount: int) -> None:
    from polars_ti.utils._polars import POLARS_21

    frame = _source([1, 2, 1, 3, None, 2], [amount] * 6, pl.Int8, pl.UInt128).lazy()
    volume = pl.col("volume")
    if layout == "opaque":
        volume = volume.map_batches(lambda batch: batch, return_dtype=pl.UInt128, is_elementwise=True)
    if layout == "cast-callback":
        if not POLARS_21:
            pytest.skip("Polars 2.1 dtype callback API")
        volume = volume.pipe_with_dtype(lambda expression, _: expression).cast(pl.UInt128)
    if layout != "direct":
        volume = volume.first()
    fields = ti.aobv("close", volume, fast=2, slow=3, mamode="midpoint", talib=False)
    levels = [0, amount, None, 2 * amount, 2 * amount, 2 * amount]
    signed = [level if level is not None and level < 2**127 else None for level in levels]
    expected = []
    for length in (2, 3):
        averages: list[float | None] = []
        for index in range(len(signed)):
            window = signed[max(0, index + 1 - length) : index + 1]
            known = [value for value in window if value is not None]
            if len(known) < length:
                averages.append(None)
            else:
                total = min(known) + max(known)
                averages.append(float((total + 2**127) % 2**128 - 2**127) / 2.0)
        expected.append(averages)
    query = frame.select(fields)
    if pl.__version__.startswith("2."):
        assert query.collect_schema().dtypes()[:3] == [pl.UInt128] * 3
        engines = ("in-memory",) if layout in ("opaque", "cast-callback") else ("in-memory", "auto", "streaming")
    else:
        engines = ("in-memory",)
    for engine in engines:
        out = query.collect(engine=engine)
        if pl.__version__.startswith("2."):
            assert out.dtypes[:3] == [pl.UInt128] * 3
            assert out["OBV"].to_list() == levels
            assert out["OBV_min_2"].to_list() == [None, 0, None, None, 2 * amount, 2 * amount]
            assert out["OBV_max_2"].to_list() == [None, amount, None, None, 2 * amount, 2 * amount]
        for length, values in zip((2, 3), expected, strict=True):
            assert out[f"OBVm_{length}"].to_list() == values
        assert out["AOBV_LR_2"].to_list() == out["AOBV_SR_2"].to_list() == [0] * 6


@pytest.mark.parametrize("price_state", ["dormant", "selected", "typed"])
@pytest.mark.parametrize("layout", ["bare", "alias-price", "alias-volume"])
@pytest.mark.parametrize("projection", ["raw", "full"])
@pytest.mark.parametrize("terminal", ["schema", "in-memory", "streaming"])
def test_uint128_midpoint_preserves_price_validation(
    price_state: str, layout: str, projection: str, terminal: Literal["schema", "in-memory", "streaming"]
) -> None:
    """Retain the planning diagnostic and the unsigned falling-bar gaps."""
    frame = _source([5, 4, 6, 2, 7, 8, 9, 10, 11], [9, 0, 7, 2, 10, 11, 13, 17, 19], pl.Int16, pl.UInt128).lazy()
    if price_state != "typed":
        frame = frame.with_columns(pl.Series("bad", [b"x"] * 9))
        frame = frame.with_columns(
            pl.when(pl.lit(price_state == "selected")).then(pl.col("bad") * 1).otherwise(pl.col("close")).alias("close")
        )
    assert frame.collect_schema()["close"] == (pl.Int16 if price_state == "typed" else pl.Unknown)

    close, volume = pl.col("close"), pl.col("volume")
    if layout == "alias-price":
        close = close.alias("close")
    if layout == "alias-volume":
        volume = volume.alias("volume")
    fields = ti.aobv(close, volume, fast=2, slow=3, mamode="midpoint", talib=False)
    query = frame.select(fields[:1] if projection == "raw" else fields)
    if price_state != "typed":
        with pytest.raises(
            pl.exceptions.InvalidOperationError,
            match=r"^DataType expression is not allowed to instantiate to `unknown`",
        ):
            if terminal == "schema":
                query.collect_schema()
            else:
                query.collect(engine=terminal)
        return

    expected = pl.DataFrame(
        {
            "OBV": [0, None, 7, None, 17, 28, 41, 58, 77],
            "OBV_min_2": [None, None, None, None, None, 17, 28, 41, 58],
            "OBV_max_2": [None, None, None, None, None, 28, 41, 58, 77],
            "OBVm_2": [None, None, None, None, None, 22.5, 34.5, 49.5, 67.5],
            "OBVm_3": [None, None, None, None, None, None, 29.0, 43.0, 59.0],
            "AOBV_LR_2": [0] * 8 + [1],
            "AOBV_SR_2": [0] * 9,
        },
        schema_overrides={"OBV": pl.UInt128, "OBV_min_2": pl.UInt128, "OBV_max_2": pl.UInt128},
    )
    if projection == "raw":
        expected = expected.select("OBV")
    if terminal == "schema":
        assert query.collect_schema() == expected.schema
    else:
        assert_frame_equal(query.collect(engine=terminal), expected, check_exact=True)


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
def test_efi_spill_workaround_keeps_fully_observed_excluded_input(dtype: pl.DataType) -> None:
    frame = _source([10, 11, 12, 13], [100, 110, 120, 130], dtype, pl.UInt64).lazy()
    query = frame.select(ti.efi("close", "volume", 2, mamode="dema", drift=0, talib=False))
    for engine in ("in-memory", "auto", "streaming"):
        if pl.__version__.startswith("2."):
            with pytest.raises(pl.exceptions.InvalidOperationError, match="cannot convert .*128 to NumPy"):
                query.collect(engine=engine)
        else:
            reference = ti.ma("dema", pl.col("close").diff(0) * pl.col("volume"), 2, talib=False)
            control = frame.select(reference)
            try:
                expected = control.collect(engine=engine).to_series()
            except pl.exceptions.PanicException as error:
                with pytest.raises(pl.exceptions.PanicException, match="not implemented for dtype .*128"):
                    query.collect(engine=engine)
                assert "not implemented" in str(error)
            else:
                assert_series_equal(query.collect(engine=engine).to_series(), expected.alias("EFI_2"))


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_uint128_public_obv_negative_and_zero_falls(engine: str) -> None:
    from polars_ti.volume.obv import _native_obv

    amount = 2**125
    frame = _source([1, 3, 2, 1, 4, 1], [1, amount, 3 * amount, 0, 2, 7], pl.Int8, pl.UInt128).lazy()
    fields = ti.aobv("close", "volume", fast=2, slow=3, mamode="midpoint", talib=False)
    expected = pl.Series("OBV", [0, amount, None, None, amount + 2, None], dtype=pl.UInt128)
    steps = _native_obv(pl.col("close"), pl.col("volume"), exact_volume=False, widen_direction=True, steps_only=True)
    expected_steps = pl.Series("step", [0, amount, None, None, 2, None], dtype=pl.UInt128)
    assert_series_equal(frame.select(steps.alias("step")).collect(engine=engine).to_series(), expected_steps)
    for expression in (ti.obv("close", "volume", talib=False), fields[0]):
        assert_series_equal(frame.select(expression).collect(engine=engine).to_series(), expected, check_exact=True)
    actual = frame.select(fields).collect(engine=engine)
    assert_series_equal(actual["OBV"], expected, check_exact=True)
    for name, control in (("OBV_min_2", expected.rolling_min(2)), ("OBV_max_2", expected.rolling_max(2))):
        assert_series_equal(actual[name], control.alias(name), check_exact=True)


@pytest.mark.parametrize("volume_type", [pl.UInt128, pl.Int64])
def test_compound_obv_preserves_dtype_callback_order(volume_type: pl.DataType) -> None:
    """Preserve caller evaluation and the first failure location in the native product."""
    events: list[str] = []

    def price(expr: pl.Expr, _dtype: pl.DataType) -> pl.Expr:
        events.append("P")
        return expr

    def amount(expr: pl.Expr, _dtype: pl.DataType) -> pl.Expr:
        events.append("V")
        return expr

    frame = _source([1, 3, 2, 4, 4, 2, 3], [3, 2, 0, 5, 7, 2, 8], volume_dtype=volume_type)
    expr = ti.obv(pl.col("close").pipe_with_dtype(price), pl.col("volume").pipe_with_dtype(amount), talib=False)
    query = frame.lazy().select(expr)
    query.collect_schema()
    # Both endpoint parents traverse this exact order, including all 44 invocations.
    assert "".join(events) == "PVPVPPPPVVPPVPPPVPPVVPVVPVVPPVPPPVPPVVPVVPVV"
    if volume_type == pl.UInt128:
        reference = pl.Series("OBV", [0, 2, None, 7, 7, None, 15], dtype=pl.UInt128)
    else:
        reference = pl.Series("OBV", [0, 2, 2, 7, 7, 5, 13], dtype=pl.Int128)
    for engine in ("in-memory", "streaming"):
        assert_series_equal(query.collect(engine=engine).to_series(), reference)


@pytest.mark.parametrize(
    "mode,volume_type,expected_count,digest",
    [
        ("ema", pl.UInt128, 5220, "b46d5d4b25e07c85018b1004ea8c3594154cbef57e3ea3fda5a0fa68b58d42ab"),
        ("ema", pl.Int64, 6864, "ae7a877974f6120e7264b06e4041f4fbb61ca000f2e336dcabf95c2890532aa4"),
        ("midpoint", pl.UInt128, 9006, "69c80b922de9cebce2c71bceca5b468cdeb2d483a2bd980a7d802ec3d702f9bf"),
        ("rma", pl.UInt128, 3924, "8b52faa9bea481f6d2f9beb18b15e432e85ae1c1e16c6b3649c7399de4d95c60"),
        ("rma", pl.UInt64, 2976, "51b2cb24b564fa5345b5574e68a4f7ba39c79da130de2a1771e6dda3a571bfaa"),
        ("rma", pl.Int64, 2976, "51b2cb24b564fa5345b5574e68a4f7ba39c79da130de2a1771e6dda3a571bfaa"),
    ],
)
def test_compound_aobv_resolves_each_input_in_parent_order(
    mode: str, volume_type: pl.DataType, expected_count: int, digest: str
) -> None:
    """Native mode and dtype selection preserve the complete parent resolver traversal."""

    events: list[str] = []

    def tagged(name: str) -> pl.Expr:
        def observe(expr: pl.Expr, _dtype: pl.DataType) -> pl.Expr:
            events.append(name)
            return expr

        return pl.col(name).pipe_with_dtype(observe)

    frame = pl.LazyFrame({"p": [1, 3, 2, 4, 4, 2, 3], "v": pl.Series([3, 2, 0, 5, 7, 2, 8], dtype=volume_type)})
    query = frame.select(ti.aobv(tagged("p"), tagged("v"), fast=2, slow=3, min_lookback=1, mamode=mode, talib=False))
    query.collect_schema()
    assert len(events) == expected_count
    assert sha256("".join(events).encode()).hexdigest() == digest


@pytest.mark.parametrize("volume_type", [pl.Int64, pl.UInt32, pl.UInt64])
@pytest.mark.parametrize("mode", ["obv", "ema", "rma"])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_grouped_constant_obv_keeps_scalar_extent(volume_type: pl.DataType, mode: str, engine: str) -> None:
    """Each literal pair seeds once per group, independent of the size of the group."""
    frame = pl.LazyFrame({"g": [4, 1, 4, 3, 1, 1]})
    price = pl.lit(11, dtype=pl.Int64)
    amount = pl.lit(7, dtype=volume_type)
    if mode == "obv":
        actual = frame.group_by("g", maintain_order=True).agg(ti.obv(price, amount, talib=False)).collect(engine=engine)
        assert actual.schema == {"g": pl.Int64, "OBV": pl.Int128}
        assert actual.rows() == [(4, 0), (1, 0), (3, 0)]
        return
    fields = ti.aobv(price, amount, fast=2, slow=3, mamode=mode, talib=False)
    actual = frame.group_by("g", maintain_order=True).agg(fields).collect(engine=engine)
    assert actual.schema == {
        "g": pl.Int64,
        "OBV": pl.Int128,
        "OBV_min_2": pl.Int128,
        "OBV_max_2": pl.Int128,
        f"OBV{mode[0]}_2": pl.List(pl.Float64),
        f"OBV{mode[0]}_3": pl.List(pl.Float64),
        "AOBV_LR_2": pl.List(pl.Int64),
        "AOBV_SR_2": pl.List(pl.Int64),
    }
    # One row is too short for the mean that starts an EMA. RMA starts from it.
    average = [nan if mode == "ema" else 0.0]
    rows = [(group, 0, None, None, average, average, [0], [0]) for group in (4, 1, 3)]
    assert_frame_equal(actual, pl.DataFrame(rows, schema=actual.schema, orient="row"), check_exact=True)


@pytest.mark.parametrize("mode", ["obv", "ema", "rma"])
@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_empty_grouped_volume_scalars_keep_schema(mode: str, reduced: bool, engine: str) -> None:
    """An empty group collection keeps its declared scalar and list fields."""
    frame = pl.LazyFrame(schema={"g": pl.Int64, "close": pl.Int64, "volume": pl.UInt64})
    price = pl.col("close").first() if reduced else pl.lit(11, dtype=pl.Int64)
    amount = pl.col("volume").first() if reduced else pl.lit(7, dtype=pl.UInt64)
    schema = pl.Schema({"g": pl.Int64, "OBV": pl.Int128})
    if mode == "obv":
        fields = [ti.obv(price, amount, talib=False)]
    else:
        fields = ti.aobv(price, amount, fast=2, slow=3, mamode=mode, talib=False)
        schema.update(
            {
                "OBV_min_2": pl.Int128,
                "OBV_max_2": pl.Int128,
                f"OBV{mode[0]}_2": pl.List(pl.Float64),
                f"OBV{mode[0]}_3": pl.List(pl.Float64),
                "AOBV_LR_2": pl.List(pl.Int64),
                "AOBV_SR_2": pl.List(pl.Int64),
            }
        )
    query = frame.group_by("g", maintain_order=True).agg(fields)
    assert query.collect_schema() == schema
    assert_frame_equal(query.collect(engine=engine), pl.DataFrame(schema=schema))


@pytest.mark.parametrize("mode", ["obv", "rma"])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_obv_window_preserves_series_and_scalar_extent(mode: str, engine: str) -> None:
    """A one-row slice keeps its series extent while a reduction broadcasts per group."""
    frame = pl.LazyFrame(
        {"g": [2, 1, 2, 3, 1, 2, 2], "price": [11, 6, 15, 11, 3, 10, 13], "amount": [7, 2, 0, 4, 7, 1, 5]}
    )

    def window(price: pl.Expr) -> pl.LazyFrame:
        fields = (
            [ti.obv(price, "amount", talib=False)]
            if mode == "obv"
            else ti.aobv(price, "amount", fast=2, slow=3, mamode=mode, talib=False)
        )
        return frame.select(field.over("g") for field in fields)

    actual = window(pl.col("price").first()).collect(engine=engine)
    assert actual["OBV"].to_list() == [0] * 7
    assert actual["OBV"].dtype == pl.Int128
    if mode == "rma":
        for name in ("OBV_min_2", "OBV_max_2"):
            assert actual[name].to_list() == [None, None, 0, None, 0, 0, 0]
        for name in ("OBVr_2", "OBVr_3", "AOBV_LR_2", "AOBV_SR_2"):
            assert actual[name].to_list() == [0] * 7
    with pytest.raises(pl.exceptions.ShapeError, match="shapes of .* are not suitable for .*zip_with.* operation"):
        window(pl.col("price").head(1)).collect(engine=engine)
