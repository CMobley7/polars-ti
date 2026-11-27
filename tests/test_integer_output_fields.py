"""Exact signed movement and unsigned magnitude fields at public entry points."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import copysign, inf, isnan, nan
from sys import float_info

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

import polars_ti as ti
from polars_ti.maps import Imports


def _fields(source: pl.DataFrame, indicator: pl.Expr) -> pl.DataFrame:
    name = indicator.meta.output_name()
    query = source.lazy().select(indicator).unnest(name)
    result = query.collect()
    assert query.collect_schema() == result.schema
    return result


def test_drawdown_signed_price_uses_the_full_unsigned_decline() -> None:
    source = pl.DataFrame({"close": pl.Series([127, -128, None, 126], dtype=pl.Int8)})
    fields = _fields(source, ti.drawdown("close"))
    assert_series_equal(fields["DD"], pl.Series("DD", [0, 255, None, 1], dtype=pl.UInt8), check_exact=True)


def test_drawdown_real_fields_preserve_a_unit_above_binary64_precision() -> None:
    limit = 2**63
    source = pl.DataFrame({"close": pl.Series([limit + 1, limit, None, limit + 2], dtype=pl.UInt64)})
    fields = _fields(source, ti.drawdown("close"))
    with localcontext() as context:
        context.prec = 100
        pct = float(Decimal(1) / Decimal(limit + 1))
        log_loss = float((Decimal(limit + 1) / Decimal(limit)).ln())
    assert fields["DD"][1] == 1
    assert fields["DD_PCT"][1] == pytest.approx(pct, abs=0, rel=2e-15)
    assert fields["DD_LOG"][1] == pytest.approx(log_loss, abs=0, rel=2e-15)


@pytest.mark.parametrize(
    ("source_type", "output_type", "bits", "signed"),
    [
        (pl.Int8, pl.UInt8, 8, True),
        (pl.Int16, pl.UInt16, 16, True),
        (pl.Int32, pl.UInt32, 32, True),
        (pl.Int64, pl.UInt64, 64, True),
        (pl.UInt8, pl.UInt8, 8, False),
        (pl.UInt16, pl.UInt16, 16, False),
        (pl.UInt32, pl.UInt32, 32, False),
        (pl.UInt64, pl.UInt64, 64, False),
    ],
)
def test_drawdown_uses_declared_unsigned_width(
    source_type: pl.DataType, output_type: pl.DataType, bits: int, signed: bool
) -> None:
    minimum = -(2 ** (bits - 1)) if signed else 0
    maximum = 2 ** (bits - int(signed)) - 1
    source = pl.DataFrame({"close": pl.Series([maximum, minimum, None, maximum], dtype=source_type)})
    expression = ti.drawdown(pl.col("close").shift(0))
    expected = pl.Series("DD", [0, maximum - minimum, None, 0], dtype=output_type)
    assert_series_equal(_fields(source, expression)["DD"], expected)
    assert_series_equal(source.select(expression).unnest("DRAWDOWN")["DD"], expected)
    assert _fields(source.head(0), expression).schema == {"DD": output_type, "DD_PCT": pl.Float64, "DD_LOG": pl.Float64}
    nulls = pl.DataFrame({"close": pl.Series([None, None], dtype=source_type)})
    assert_series_equal(_fields(nulls, expression)["DD"], pl.Series("DD", [None, None], dtype=output_type))


def test_drawdown_retains_the_nonpositive_domains_and_signed_zero() -> None:
    source = pl.DataFrame({"close": [-8, -16, 0, -1, 0, 1, 0, None, 1]})
    result = _fields(source, ti.drawdown("close"))
    assert result["DD"].to_list() == [0, 8, 0, 1, 0, 0, 1, None, 0]
    ratios = result["DD_PCT"].to_list()
    assert [ratios[row] for row in (0, 1, 3, 5, 6, 7, 8)] == [0, -1, inf, 0, 1, None, 0]
    assert all(isnan(ratios[row]) for row in (2, 4))
    assert all(copysign(1, ratios[row]) == 1 for row in (0, 5, 8))
    logs = result["DD_LOG"].to_list()
    assert all(isnan(logs[row]) for row in (0, 1, 2, 3, 4))
    assert logs[5:] == [0, inf, None, 0]


@pytest.mark.parametrize("offset", [-1, 1])
def test_drawdown_offset_remains_inside_each_group(offset: int) -> None:
    data = pl.DataFrame({"close": pl.Series([127, -128, 3, 1, None, 2], dtype=pl.Int8), "group": [0, 0, 1, 1, 0, 1]})
    parts = pl.concat([data.head(2), data.slice(2)], rechunk=False)
    expression = ti.drawdown("close", offset=offset).over("group")
    expected = [255, None, 2, 1, None, None] if offset == -1 else [None, 0, None, 0, 255, 2]
    assert_series_equal(_fields(parts, expression)["DD"], pl.Series("DD", expected, dtype=pl.UInt8))


@pytest.mark.parametrize(
    ("close", "computed"),
    [
        (pl.Series([2.0, 1.0, None, 0.0, -1.0], dtype=pl.Float32), False),
        (pl.Series([0.0, -1.0, None, inf, float("nan")], dtype=pl.Float64), False),
        (pl.Series([Decimal("0.02"), Decimal("0.01"), None, Decimal("0.03")], dtype=pl.Decimal(20, 2)), True),
        (pl.Series([2**127 - 1, -(2**127), None, 123], dtype=pl.Int128), False),
        (pl.Series([2**128 - 1, 1, None, 123], dtype=pl.UInt128), False),
    ],
)
def test_drawdown_preserves_original_excluded_source_operations(close: pl.Series, computed: bool) -> None:
    source = close.to_frame("close").lazy()
    price = pl.col("close") / 2.0 if computed else pl.col("close")
    peak = price.cum_max()
    historical = pl.struct(
        (peak - price).alias("DD"), (1 - price / peak).alias("DD_PCT"), (peak.log() - price.log()).alias("DD_LOG")
    ).alias("DRAWDOWN")
    original = source.select(historical)
    candidate = source.select(ti.drawdown(price))
    assert candidate.collect_schema() == original.collect_schema()
    for engine in ("auto", "streaming"):
        assert_frame_equal(candidate.collect(engine=engine), original.collect(engine=engine), check_exact=True)


@pytest.mark.parametrize("layout", ["inline", "named", "list", "struct"])
@pytest.mark.parametrize("indicator", ["drawdown", "thermo", "smc"])
def test_price_fields_keep_finite_materialization_of_declared_unknown_sources(layout: str, indicator: str) -> None:
    source = pl.DataFrame(
        {
            "price": pl.Series([10, 8, 9], dtype=pl.Int16),
            "low": pl.Series([1, 2, 1], dtype=pl.Int16),
            "excluded": [b"a"] * 3,
        }
    ).lazy()
    adjusted = pl.when(pl.lit(False)).then(pl.col("excluded") * 1).otherwise(pl.col("price"))
    if layout == "named":
        source = source.with_columns(adjusted.alias("adjusted"))
        adjusted = pl.col("adjusted")
    elif layout == "list":
        source = source.with_columns(pl.concat_list(adjusted).alias("adjusted"))
        adjusted = pl.col("adjusted").list.first()
    elif layout == "struct":
        source = source.with_columns(pl.struct(unresolved=adjusted, known=pl.col("price")).alias("nested"))
        adjusted = pl.col("nested").struct.field("unresolved")
    assert source.select(adjusted).collect_schema().dtypes() == [pl.Unknown]
    if indicator == "drawdown":
        expression, field, values = ti.drawdown(adjusted), "DD", [0, 2, 1]
    elif indicator == "thermo":
        expression = ti.thermo(adjusted, "low", length=2, talib=False)
        field, values = "thermo", [None, 2, 1]
    else:
        expression = ti.smc(adjusted, adjusted, "low", "low", abr_length=1, vol_length=2, talib=False)
        field, values = "SMCbi_1_50_2_5", [-9, -9, -9]
    query = source.select(expression.struct.field(field))
    assert query.collect_schema() == {field: pl.Unknown}
    assert_series_equal(query.collect().get_column(field), pl.Series(field, values, dtype=pl.Int16))
    assert source.with_columns(expression).select("price").collect()["price"].to_list() == [10, 8, 9]


def test_unknown_drawdown_log_keeps_materialized_float32_arithmetic() -> None:
    frame = pl.DataFrame({"price": pl.Series([1.0, 0.8, None, 0.9], dtype=pl.Float32), "excluded": [b"x"] * 4})
    adjusted = pl.when(pl.lit(False)).then(pl.col("excluded") * 1).otherwise(pl.col("price"))
    source = frame.lazy().with_columns(adjusted=adjusted)
    assert source.collect_schema()["adjusted"] == pl.Unknown

    close = pl.col("price")
    expected = frame.select((close.cum_max().log() - close.log()).alias("DD_LOG")).to_series()
    logarithm = source.select(ti.drawdown("adjusted").struct.field("DD_LOG"))
    assert logarithm.collect_schema() == {"DD_LOG": pl.Float64}
    if pl.__version__.startswith("2."):
        # Newer Polars requires a concrete return type at the unresolved
        # logarithm boundary. Widen only after computing on the actual Series.
        expected = expected.cast(pl.Float64)
    for engine in ("in-memory", "streaming"):
        assert_series_equal(logarithm.collect(engine=engine)["DD_LOG"], expected, check_exact=True)


def test_price_fields_widen_a_known_nested_price_even_with_an_unresolved_sibling() -> None:
    frame = pl.DataFrame(
        {
            "price": pl.Series([32767, -32768, 32767], dtype=pl.Int16),
            "low": pl.Series([-32768] * 3, dtype=pl.Int16),
            "binary": [b"x"] * 3,
        }
    ).lazy()
    unknown = pl.when(pl.lit(False)).then(pl.col("binary") * 1).otherwise(pl.col("price"))
    source = frame.with_columns(pl.struct(unknown.alias("unknown"), pl.col("price").alias("known")).alias("nested"))
    price = pl.col("nested").struct.field("known")
    assert source.select(price).collect_schema() == {"known": pl.Int16}
    expectations = (
        (ti.drawdown(price).struct.field("DD"), [0, 65535, 0], pl.UInt16),
        (ti.thermo(price, "low", length=1).struct.field("thermo"), [None, 65535, 65535], pl.UInt16),
        (
            ti.smc(price, price, "low", "low", abr_length=1, vol_length=1).struct.field("SMCbi_1_50_1_5"),
            [-65535] * 3,
            pl.Int32,
        ),
    )
    for expression, values, dtype in expectations:
        query = source.select(expression)
        name = query.collect_schema().names()[0]
        assert query.collect_schema().dtypes() == [dtype]
        assert_series_equal(query.collect().to_series(), pl.Series(name, values, dtype=dtype), check_exact=True)


def test_thermo_uses_exact_same_column_magnitudes_before_absolute_value() -> None:
    source = pl.DataFrame(
        {
            "high": pl.Series([127, -128, 127], dtype=pl.Int8),
            "low": pl.Series([127, -128, 127], dtype=pl.Int8),
        }
    )
    fields = _fields(source, ti.thermo("high", "low", length=1))
    assert_series_equal(fields["thermo"], pl.Series("thermo", [None, 255, 255], dtype=pl.UInt8), check_exact=True)
    assert isnan(fields["thermo_ma"][0])
    assert fields["thermo_ma"].tail(2).to_list() == [255, 255]
    assert fields.select("thermo_long", "thermo_short").rows() == [(0, 0), (1, 1), (1, 1)]


@pytest.mark.parametrize(
    ("high_type", "low_type", "raw_type", "low_values", "expected"),
    [
        (pl.Int8, pl.UInt16, pl.UInt16, [0, 65_535, 65_530, 0, 1], [None, 65_535, 5, None, None]),
        (pl.Int8, pl.Float32, pl.Float32, [0, 300, 300, 0, 1], [None, 300.0, 1.0, None, None]),
        (pl.Int8, pl.Float64, pl.Float64, [0, 2, 2, 0, 1], [None, 255.0, 1.0, None, None]),
    ],
)
def test_thermo_raw_magnitudes_are_wide_and_ordered_before_selection(
    high_type: pl.DataType,
    low_type: pl.DataType,
    raw_type: pl.DataType,
    low_values: list[int],
    expected: list[int | float | None],
) -> None:
    source = pl.DataFrame(
        {"high": pl.Series([127, -128, -127, None, 126], dtype=high_type), "low": pl.Series(low_values, dtype=low_type)}
    )
    expression = ti.thermo("high", pl.col("low").alias("alternate"), length=1, asint=False)
    values = _fields(source, expression)
    assert_series_equal(values["thermo"], pl.Series("thermo", expected, dtype=raw_type))
    assert values.schema == {
        "thermo": raw_type,
        "thermo_ma": pl.Float64,
        "thermo_long": pl.Boolean,
        "thermo_short": pl.Boolean,
    }
    assert _fields(source.head(0), expression).schema == values.schema


def test_thermo_asymmetric_missing_legs_and_carried_ma() -> None:
    source = pl.DataFrame(
        {"high": pl.Series([1, 4, 5, None, 4, 10, 11], dtype=pl.Int8), "low": pl.Series([None] * 7, dtype=pl.Int8)}
    )
    values = _fields(source, ti.thermo("high", "low", length=1, asint=False))
    assert values["thermo"].to_list() == [None, 3, 1, None, None, 6, 1]
    assert values["thermo_ma"].tail(6).to_list() == [3, 1, 1, 1, 6, 1]
    assert values.select("thermo_long", "thermo_short").rows() == [
        (False, False),
        (True, True),
        (True, True),
        (None, None),
        (None, None),
        (True, True),
        (True, True),
    ]


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("mode", ["ema", "unknown-mode", "sma", "midpoint", "wma", "swma", "trima", "linreg"])
def test_thermo_strict_flags_use_the_resolved_ma_precision(requested: bool, mode: str) -> None:
    level = 2**62 + 1
    source = pl.DataFrame(
        {
            "high": pl.Series([0, level, 0, level + 1, 0, level], dtype=pl.Int64),
            "low": pl.Series([0] * 6, dtype=pl.Int64),
        }
    )
    expression = ti.thermo("high", "low", length=2, long=1.0, short=1.0, talib=requested, mamode=mode)
    assert expression.meta.output_name() == "THERMO_2_1_1.0"
    fields = _fields(source, expression)
    expected = [(0, 0), (0, 1), (0, 0), (1, 0)]
    if mode in ("ema", "unknown-mode"):
        expected[2] = (0, 1)
    if mode == "linreg":
        expected = [(0, 0)] * 4
    assert fields["thermo"].dtype == pl.UInt64
    assert fields["thermo_ma"].tail(4).to_list() == [float(level)] * 4
    assert fields.select("thermo_long", "thermo_short").tail(4).rows() == expected


@pytest.mark.parametrize("requested", [False, True])
def test_thermo_sma_reduces_the_complete_unsigned_window_before_publication(requested: bool) -> None:
    wide = 2**62 + 1
    source = pl.DataFrame(
        {"high": pl.Series([0, wide, wide + 1, wide + 2, wide + 3, wide + 4], dtype=pl.UInt64), "low": [0] * 6}
    )
    fields = _fields(source, ti.thermo("high", "low", length=2, long=1.0, short=1.0, talib=requested, mamode="sma"))
    expected = [float((wide + 1) / 2), 1, 1, 1]
    assert fields["thermo_ma"].tail(4).to_list() == expected
    if requested and Imports["talib"]:
        assert all(isnan(value) for value in fields["thermo_ma"].head(2))
    else:
        assert fields["thermo_ma"].head(2).to_list() == [None, None]
    assert fields.select("thermo_long", "thermo_short").tail(4).rows() == [(1, 0), (0, 0), (0, 0), (0, 0)]


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("side", [-1, 1])
def test_thermo_strict_ema_sign_outlasts_publication_and_register_rounding(requested: bool, side: int) -> None:
    level = 2**62 + 1
    highs = [0, level + side, 0, level + side]
    for index in range(1250):
        highs.append(highs[-1] + (-level if index % 2 == 0 else level))
    frame = pl.DataFrame({"high": highs, "low": [0] * len(highs)})
    query = ti.thermo("high", "low", length=3, long=1.0, short=1.0, talib=requested, asint=False)
    fields = _fields(frame, query)
    assert fields["thermo_ma"][-1] == float(level)
    assert fields.select("thermo_long", "thermo_short").tail(1250).rows() == [(side > 0, side < 0)] * 1250


@pytest.mark.parametrize("requested", [False, True])
def test_thermo_can_certify_a_changed_threshold_after_a_long_plateau(requested: bool) -> None:
    level = 2**62 + 1
    highs = [0, level, 0, level, *([level] * 1320), level + 1]
    frame = pl.DataFrame({"high": highs, "low": [0] * len(highs)})
    fields = _fields(frame, ti.thermo("high", "low", length=3, long=2.0, short=2.0, talib=requested))
    assert fields.row(-1) == (1, 0.5, 1, 0)


def test_thermo_tracks_actual_c_ema_unstable_and_compatibility_settings() -> None:
    if not Imports["talib"]:
        pytest.skip("requires the actual C EMA")
    import talib

    values = [2**62 + 1, 2**62 + 1, 2**62 + 2, 2**62 + 2, 2**62 + 1]
    source = _hl([0, values[0], 0, values[2], 0, values[4]], [0] * 6, pl.Int64)
    old_compatibility = talib.get_compatibility()
    old_unstable = talib.get_unstable_period("EMA")
    try:
        talib.set_compatibility(1)
        talib.set_unstable_period("EMA", 2)
        control = talib.EMA(pl.Series([float("nan"), *map(float, values)]).to_numpy(), timeperiod=2)
        fields = _fields(source, ti.thermo("high", "low", length=2, long=1.0, short=1.0, talib=True))
    finally:
        talib.set_unstable_period("EMA", old_unstable)
        talib.set_compatibility(old_compatibility)
    assert [isnan(value) for value in fields["thermo_ma"]] == [isnan(value) for value in control]
    assert fields.select("thermo_long", "thermo_short").rows() == [(0, 0)] * 4 + [(0, 1), (1, 0)]


@pytest.mark.parametrize("offset", [-1, 1])
def test_thermo_and_smc_keep_chunk_and_group_order_at_an_offset(offset: int) -> None:
    wide = 2**62 + 1
    frame = _hl([0, 1, wide, 5, 0, 9, wide + 1, 4, 0, 12, wide, 6], [0] * 12, pl.Int64).with_columns(
        group=pl.Series([0, 1] * 6)
    )
    chunks = pl.concat([frame.head(5), frame.slice(5)], rechunk=False)
    assert chunks["high"].n_chunks() == 2
    expressions = (
        ti.thermo("high", "low", length=2, long=1.0, short=1.0, offset=offset, talib=False),
        ti.smc("high", "high", "low", "low", abr_length=2, vol_length=2, offset=offset, talib=False),
    )
    query = chunks.lazy().select("group", *(expr.over("group") for expr in expressions))
    for engine in ("auto", "streaming"):
        actual = query.collect(engine=engine)
        assert query.collect_schema() == actual.schema
        for group in (0, 1):
            selected = pl.col("group") == group
            assert_frame_equal(
                actual.filter(selected).drop("group"), frame.filter(selected).select(expressions), check_exact=True
            )


@pytest.mark.parametrize("indicator", ["thermo", "smc"])
@pytest.mark.parametrize("engine", ["auto", "streaming"])
def test_public_retained_flags_apply_one_private_ema_per_aligned_result(
    monkeypatch: pytest.MonkeyPatch, indicator: str, engine: str
) -> None:
    from polars_ti.utils import _threshold_ma

    reducer = _threshold_ma._ema_thresholds
    input_sizes: list[int] = []

    def track(
        values: _threshold_ma.Terms,
        length: int,
        accelerated: bool,
        scale: int,
        factors: tuple[_threshold_ma.Factor | None, ...],
    ) -> tuple[list[float | None], list[_threshold_ma.Flags]]:
        input_sizes.append(len(values))
        return reducer(values, length, accelerated, scale, factors)

    monkeypatch.setattr(_threshold_ma, "_ema_thresholds", track)
    level = 2**62 + 1
    source = _hl([0, level, 0, level + 1, 0, level] * 5, [0] * 30, pl.Int64)
    expression = (
        ti.thermo("high", "low", length=3, talib=False)
        if indicator == "thermo"
        else ti.smc("high", "high", "low", "low", vol_length=3, mamode="ema", talib=False)
    )
    assert source.lazy().select(expression).collect(engine=engine).height == 30
    assert input_sizes == [30]


@pytest.mark.parametrize("adjustment", [-1, 0, 1])
@pytest.mark.parametrize("side", ["b", "t"])
def test_smc_true_threshold_survives_a_published_rounded_one(adjustment: int, side: str) -> None:
    decline = 2**60 // 100 + 1
    width = 100 * decline + adjustment
    highs, lows = ([0, width, decline], [0, 0, decline]) if side == "b" else ([decline, width, 0], [decline, 0, 0])
    source = pl.DataFrame(
        {
            "open": [0, 0, 0],
            "close": [0, 0, 0],
            "high": pl.Series(highs, dtype=pl.UInt64),
            "low": pl.Series(lows, dtype=pl.Int64),
        }
    )
    fields = _fields(source, ti.smc(abr_length=2, vol_length=2, talib=False))
    assert fields[f"SMC{side}p_2_50_2_5"][-1] == 1.0
    assert fields[f"SMC{side}f_2_50_2_5"][-1] == int(Fraction(100 * decline, width) > 1)
    assert fields[f"SMC{side}i_2_50_2_5"][-1] == decline
    assert fields[f"SMC{side}i_2_50_2_5"].dtype == pl.Int128


def _hl(highs: list[int], lows: list[int], dtype: pl.DataType) -> pl.DataFrame:
    return pl.DataFrame({"high": pl.Series(highs, dtype=dtype), "low": pl.Series(lows, dtype=dtype)})


@pytest.mark.parametrize("asint", [False, True])
def test_smc_narrow_imbalance_retains_its_sign_before_percent_and_flags(asint: bool) -> None:
    source = _hl([107, 68, 100, 110], [-106, 33, 35, 60], pl.Int8)
    expression = ti.smc("high", "high", "low", "low", abr_length=2, vol_length=1, talib=False, asint=asint)
    result = _fields(source, expression)
    values = result.select("SMCbi_2_50_1_5", "SMCti_2_50_1_5")
    assert values.schema == {"SMCbi_2_50_1_5": pl.Int16, "SMCti_2_50_1_5": pl.Int16}
    assert values.rows() == [(-72, -206)] * 3 + [(-8, -77)]
    assert result["SMCtp_2_50_1_5"][2] == pytest.approx(-20600 / 67)
    assert result["SMCbp_2_50_1_5"][2] == pytest.approx(-7200 / 67)
    flags = result.select("SMCbf_2_50_1_5", "SMCtf_2_50_1_5")
    flag_type = pl.Int64 if asint else pl.Boolean
    assert flags.schema == {"SMCbf_2_50_1_5": flag_type, "SMCtf_2_50_1_5": flag_type}
    assert flags.rows() == [(0, 0)] * 4


def test_smc_int64_uint64_opposite_rails_never_cross_real_boundary_for_raw_fields() -> None:
    minimum, maximum = -(2**63), 2**64 - 1
    source = pl.DataFrame(
        {
            "high": pl.Series([maximum, 0, maximum], dtype=pl.UInt64),
            "low": pl.Series([minimum, 0, minimum], dtype=pl.Int64),
        }
    )
    result = _fields(source, ti.smc("high", "high", "low", "low", abr_length=2, vol_length=1))
    for side in ("b", "t"):
        assert_series_equal(
            result[f"SMC{side}i_2_50_1_5"], pl.Series(f"SMC{side}i_2_50_1_5", [minimum - maximum] * 3, dtype=pl.Int128)
        )
        assert result[f"SMC{side}p_2_50_1_5"].to_list() == [-100.0] * 3
        assert result[f"SMC{side}f_2_50_1_5"].to_list() == [0] * 3


@pytest.mark.parametrize("bottom", [-1, 0, 1])
def test_smc_zero_range_keeps_the_signed_infinities_and_zero_nan(bottom: int) -> None:
    source = _hl([0, 0, bottom], [0, 0, bottom], pl.Int8)
    result = _fields(source, ti.smc("high", "high", "low", "low", abr_length=1, vol_length=1, talib=False))
    for side, sign in (("b", bottom), ("t", -bottom)):
        percent = result[f"SMC{side}p_1_50_1_5"].to_list()
        assert result[f"SMC{side}f_1_50_1_5"].to_list() == [int(sign > 0)] * 3
        if sign == 0:
            assert all(isnan(value) for value in percent)
        else:
            assert percent == [copysign(inf, sign)] * 3


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("mode", ["ema", "unknown-mode", "sma", "midpoint", "wma", "trima", "swma", "linreg"])
def test_smc_wide_threshold_uses_selected_state_and_maintains_optional_real_ties(requested: bool, mode: str) -> None:
    level = 2**62 + 1
    source = _hl([level, level, level + 1, level + 1, level], [0] * 5, pl.Int64)
    indicator = ti.smc(
        "high", "high", "low", "low", abr_length=1, vol_length=2, vol_ratio=1.0, mamode=mode, talib=requested
    )
    expected = [0, 0, 1, 1, 0] if mode in ("ema", "unknown-mode") else [0, 0, 1, 0, 0]
    if mode == "linreg":
        expected = [0] * 5
    assert _fields(source, indicator)["SMChv_1_50_2_5"].to_list() == expected


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("period", [np.int64(2), np.uint64(2), np.timedelta64(2, "ns")])
def test_smc_ema_uses_the_selected_smoothers_normalized_period(requested: bool, period: int) -> None:
    level = 2**62 + 1
    source = _hl([level, level, level + 1, level + 1, level], [0] * 5, pl.Int64)
    indicator = ti.smc(
        "high", "high", "low", "low", abr_length=1, vol_length=period, vol_ratio=1.0, mamode="ema", talib=requested
    )
    result = _fields(source, indicator)
    assert result[f"SMChv_1_50_{period}_5"].to_list() == [0, 0, 1, 1, 0]


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("factor", [Decimal("1"), Decimal("0.99999999999999999999"), Decimal("1.25")])
def test_retained_ema_compares_the_exact_historically_admitted_decimal_multiplier(
    requested: bool, factor: Decimal
) -> None:
    level = 2**62 + 1
    values = [level, level, level + 1, level + 1, level]
    mean = Fraction(sum(values[:2]), 2)
    margins = [values[1] - mean * Fraction(factor)]
    for value in values[2:]:
        mean = (mean + 2 * value) / 3
        margins.append(value - mean * Fraction(factor))

    thermo = _hl([0, level, 0, level + 1, 0, level], [0] * 6, pl.Int64)
    expression = ti.thermo("high", "low", length=2, long=factor, short=factor, talib=requested)
    assert expression.meta.output_name() == f"THERMO_2_{int(factor)}_{factor}"
    signals = _fields(thermo, expression).select("thermo_long", "thermo_short").tail(4)
    assert signals.rows() == [(int(margin < 0), int(margin > 0)) for margin in margins]

    smc = _hl(values, [0] * 5, pl.Int64)
    expression = ti.smc(
        "high", "high", "low", "low", abr_length=1, vol_length=2, vol_ratio=factor, mamode="ema", talib=requested
    )
    assert _fields(smc, expression)["SMChv_1_50_2_5"].tail(4).to_list() == [int(margin > 0) for margin in margins]


@pytest.mark.parametrize("requested", [False, True])
def test_thermo_retains_accepted_numpy_bool_factor_as_a_unit_threshold(requested: bool) -> None:
    level = 2**62 + 1
    source = _hl([0, level, 0, level + 1, 0, level], [0] * 6, pl.Int64)
    expression = ti.thermo("high", "low", length=2, long=np.bool_(True), short=np.bool_(True), talib=requested)
    assert expression.meta.output_name() == "THERMO_2_1_True"
    assert _fields(source, expression).select("thermo_long", "thermo_short").tail(4).rows() == [
        (0, 0),
        (0, 1),
        (0, 1),
        (1, 0),
    ]


def test_smc_preserves_the_original_numpy_boolean_multiplier_rejection() -> None:
    source = _hl([1, 2, 1], [0] * 3, pl.Int64)
    expression = ti.smc(
        "high", "high", "low", "low", abr_length=1, vol_length=2, vol_ratio=np.bool_(True), mamode="ema"
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match="infer the output type"):
        source.lazy().select(expression).collect_schema()


def test_smc_preserves_unsupported_private_modes_option_timing() -> None:
    source = _hl([1, 2, 1], [0] * 3, pl.Int64).lazy()
    expression = ti.smc("high", "high", "low", "low", abr_length=1, vol_length=None, mamode="ssf")
    assert expression.meta.output_name() == "SMC_1_50_None_5"
    assert source.with_columns(expression).select("high").collect()["high"].to_list() == [1, 2, 1]
    assert source.select(expression).collect_schema().dtypes()[0].fields[0].dtype == pl.Int64


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.Int64, pl.Float64])
def test_smc_wide_and_ordinary_paths_keep_the_historically_effective_epsilon(
    requested: bool, dtype: pl.DataType
) -> None:
    source = _hl([6, 2, 2], [0, 0, 0], dtype)
    indicator = ti.smc("high", "high", "low", "low", abr_length=1, vol_length=2, vol_ratio=0.5, talib=requested)
    assert _fields(source, indicator)["SMChv_1_50_2_5"].to_list() == [0, 0, 1]


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("value", [-3, -2, -1, 0, 1, 2])
def test_smc_keeps_only_the_effectively_representable_epsilon_increments(requested: bool, value: int) -> None:
    source = _hl([3 * value, value], [0, 0], pl.Int64)
    indicator = ti.smc("high", "high", "low", "low", abr_length=1, vol_length=2, vol_ratio=0.5, talib=requested)
    prior, current = (Fraction.from_float(float(price) + float_info.epsilon) for price in (3 * value, value))
    expected = int(current > (prior + current) / 4)
    assert _fields(source, indicator)["SMChv_1_50_2_5"][-1] == expected


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("ratio", [1.0, 1.25])
def test_smc_ema_retains_effective_range_epsilon_through_wide_cancellation(requested: bool, ratio: float) -> None:
    scale = 2**62
    source = _hl([scale + 1, 0, 1], [0, scale, 0], pl.Int64)
    indicator = ti.smc(
        "high",
        "high",
        "low",
        "low",
        abr_length=1,
        vol_length=2,
        vol_ratio=ratio,
        talib=requested,
        mamode="ema",
        asint=False,
    )
    observation = 1 + Fraction.from_float(float_info.epsilon)
    mean = (Fraction(1, 2) + 2 * observation) / 3
    flags = _fields(source, indicator)["SMChv_1_50_2_5"]
    assert flags.dtype == pl.Boolean
    assert flags[-1] == (observation > Fraction.from_float(ratio) * mean)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("side", [-1, 1])
def test_smc_ema_strict_run_stays_on_the_correct_side_of_a_rounded_tie(requested: bool, side: int) -> None:
    level = 2**62 + 1
    highs = [level + side] * 3 + [level] * 1250
    source = _hl(highs, [0] * len(highs), pl.Int64)
    indicator = ti.smc(
        "high", "high", "low", "low", abr_length=1, vol_length=3, mamode="ema", vol_ratio=1.0, talib=requested
    )
    assert _fields(source, indicator)["SMChv_1_50_3_5"].tail(1250).to_list() == [int(side < 0)] * 1250


def _factor_fixture() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "high": [3, 5, 3, 5, 4, 8, 4, 8, 3, 5],
            "low": [0] * 10,
            "factor": [1.0, 0.5, None, 1.0, 1.0, nan, 1.25, -0.0, 1.0, 1.0],
            "observation": [1.0] * 10,
            "state": [1.0] * 10,
            "sector": [0, 1] * 5,
        }
    )


def _volatility_reference(source: pl.DataFrame, factor: pl.Expr, offset: int, asint: bool) -> pl.Series:
    highs: list[int] = source["high"].to_list()
    mean = Fraction(highs[0] + highs[1], 2)
    prices = [nan, float(mean)]
    for value in highs[2:]:
        mean = (mean + 2 * value) / 3
        prices.append(float(mean))
    # Use the corrected published mean with the caller's actual real Polars
    # comparator. The row/group semantics and NaN ordering are independently
    # visible before SMC's established forward/backward fill.
    reference = source.with_columns(
        pl.Series("reference_mean", prices, dtype=pl.Float64),
        pl.col("high").cast(pl.Float64).alias("reference_range"),
    )
    flag = pl.col("reference_range") > factor * pl.col("reference_mean")
    if asint:
        flag = flag.cast(pl.Int64)
    return reference.select(flag.shift(offset).forward_fill().backward_fill().alias("SMChv_1_50_2_5")).to_series()


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("layout", ["first", "rows", "shift", "observation", "state"])
@pytest.mark.parametrize(("grouped", "offset", "asint"), [(False, 0, True), (True, -1, False), (True, 1, True)])
def test_smc_expression_multiplier_keeps_caller_context(
    requested: bool, layout: str, grouped: bool, offset: int, asint: bool
) -> None:
    source = _factor_fixture()
    ratio = {
        "first": pl.col("factor").first(),
        "rows": pl.col("factor"),
        "shift": pl.col("factor").shift(),
        "observation": pl.col("observation"),
        "state": pl.col("state").first(),
    }[layout]
    expression = ti.smc(
        "high",
        "high",
        "low",
        "low",
        abr_length=1,
        vol_length=2,
        vol_ratio=ratio,
        asint=asint,
        mamode="ema",
        talib=requested,
        offset=offset,
    )
    label = "SMC_1_50_2_5"
    assert expression.meta.output_name() == label
    raw_field = expression.struct.field("SMCbi_1_50_2_5").alias("raw")
    if grouped:
        expression, raw_field = expression.over("sector"), raw_field.over("sector")
    selector = [expression, raw_field]
    standalone_query = source.lazy().select(raw_field)
    for engine in ("auto", "streaming"):
        assert standalone_query.collect(engine=engine).to_series().dtype == pl.Int128
    assert_series_equal(source.lazy().with_columns(expression).select("high").collect().to_series(), source["high"])
    for mode in ("eager", "cold", "primed", "streaming"):
        if mode == "eager":
            result = source.select("sector", *selector)
        else:
            query = source.lazy().select("sector", *selector)
            if mode == "primed":
                assert query.collect_schema()["raw"] == pl.Int128
            result = query.collect(engine="streaming" if mode == "streaming" else "auto")
        assert result.height == source.height
        assert result.schema["raw"] == pl.Int128
        for part in (0, 1) if grouped else (None,):
            lane = source if part is None else source.filter(pl.col("sector") == part)
            observed = result if part is None else result.filter(pl.col("sector") == part)
            fields = observed[label].struct.unnest()
            assert_series_equal(
                fields["SMChv_1_50_2_5"], _volatility_reference(lane, ratio, offset, asint), check_exact=True
            )
            highs: list[int] = lane["high"].to_list()
            raw = (
                pl.Series("raw", [None, None, *(-value for value in highs[:-2])], dtype=pl.Int128)
                .shift(offset)
                .forward_fill()
                .backward_fill()
            )
            assert_series_equal(observed["raw"], raw, check_exact=True)
            assert_series_equal(fields["SMCbi_1_50_2_5"].rename("raw"), raw, check_exact=True)


@pytest.mark.parametrize("requested", [False, True])
def test_smc_literal_expression_keeps_real_threshold_with_corrected_mean(requested: bool) -> None:
    large = 2**62 + 1
    source = pl.DataFrame({"high": [large, large, large + 1, large + 1, large], "low": [0] * 5})
    for ratio, expected in ((pl.lit(1.0), [0] * 5), (1.0, [0, 0, 1, 1, 0])):
        expression = ti.smc(
            "high",
            "high",
            "low",
            "low",
            abr_length=1,
            vol_length=2,
            vol_ratio=ratio,
            mamode="ema",
            talib=requested,
        ).struct.field("SMChv_1_50_2_5")
        assert source.select(expression).to_series().to_list() == expected


@pytest.mark.parametrize("parameter", ["long", "short"])
def test_thermo_preserves_expression_factor_rejection(parameter: str) -> None:
    with pytest.raises(TypeError, match="expression literal for value of type Expr"):
        ti.thermo("high", "low", length=2, **{parameter: pl.lit(1.0)})


@pytest.mark.parametrize("indicator", ["thermo", "smc"])
def test_invalid_c_ema_period_remains_authoritative_for_raw_fields(indicator: str) -> None:
    if not Imports["talib"]:
        pytest.skip("requires the actual C EMA")
    source = _factor_fixture().lazy()
    if indicator == "thermo":
        expression = ti.thermo("high", "low", length=100001, talib=True)
        field = "thermo"
    else:
        expression = ti.smc("high", "high", "low", "low", abr_length=1, vol_length=100001, mamode="ema", talib=True)
        field = "SMCbi_1_50_100001_5"
    for prime in (False, True):
        query = source.select(expression.struct.field(field))
        if prime:
            assert query.collect_schema().names() == [field]
        with pytest.raises(Exception, match="TA_BAD_PARAM"):
            query.collect()


def test_drawdown_empty_declared_unknown_keeps_projection_schema() -> None:
    frame = pl.DataFrame(schema={"price": pl.Int16, "excluded": pl.Binary}).lazy()
    adjusted = pl.when(pl.lit(False)).then(pl.col("excluded") * 1).otherwise(pl.col("price"))
    frame = frame.with_columns(adjusted=adjusted)
    assert frame.collect_schema()["adjusted"] == pl.Unknown

    expression = ti.drawdown("adjusted")
    for query in (frame.select(expression), frame.select(expression.struct.field("DD"))):
        planned = query.collect_schema()
        for engine in ("in-memory", "auto", "streaming"):
            actual = query.collect(engine=engine)
            assert actual.height == 0
            assert actual.columns == planned.names()
            if "DRAWDOWN" in actual:
                assert actual["DRAWDOWN"].struct.field("DD_LOG").dtype == pl.Float64


@pytest.mark.parametrize("offset, expected", [(1, [None, None, 2, 1, 10]), (-1, [2, 1, 10, 3, None])])
def test_thermo_offsets_on_declared_unknown_prices(offset: int, expected: list[int | None]) -> None:
    frame = pl.DataFrame(
        {
            "price": pl.Series([10, 8, 9, 15, 12], dtype=pl.Int16),
            "low": pl.Series([1, 2, 1, 11, 10], dtype=pl.Int16),
            "excluded": [b"a"] * 5,
        }
    ).lazy()
    adjusted = pl.when(pl.lit(False)).then(pl.col("excluded") * 1).otherwise(pl.col("price"))
    frame = frame.with_columns(adjusted=adjusted)
    expression = ti.thermo("adjusted", "low", length=2, talib=False, offset=offset)
    query = frame.select(expression.struct.field("thermo"))
    assert query.collect_schema() == {"thermo": pl.Unknown}
    engines = ("in-memory", "auto", "streaming") if pl.__version__.startswith("2.") else ("in-memory", "auto")
    for engine in engines:
        assert_series_equal(query.collect(engine=engine)["thermo"], pl.Series("thermo", expected, dtype=pl.Int16))


@pytest.mark.parametrize("length", [1, 2, 3])
def test_thermo_computed_null_prices_on_three_rows(length: int) -> None:
    frame = pl.DataFrame({"close": [None] * 3, "low": [None] * 3}).lazy()
    high, low = pl.col("close") / 2.0, pl.col("low") / 2.0
    query = frame.select(ti.thermo(high, low, length=length, talib=False).struct.unnest())
    expected = query.collect(engine="in-memory")
    assert expected["thermo"].to_list() == [None] * 3
    for engine in ("auto", "streaming"):
        actual = query.collect(engine=engine)
        assert actual.height == 3
        assert actual["thermo"].to_list() == [None] * 3
        assert actual.select("thermo_ma", "thermo_long", "thermo_short").equals(
            expected.select("thermo_ma", "thermo_long", "thermo_short")
        )


@pytest.mark.parametrize("indicator", ["drawdown", "thermo", "smc"])
def test_public_windows_over_unknown_int16_keep_group_edges(indicator: str) -> None:
    frame = pl.DataFrame(
        {
            "group": [0, 0, 1, 1],
            "price": pl.Series([10, 8, 9, 7], dtype=pl.Int16),
            "low": pl.Series([1, 2, 1, 2], dtype=pl.Int16),
            "excluded": [b"x"] * 4,
        }
    )
    adjusted = pl.when(pl.lit(False)).then(pl.col("excluded") * 1).otherwise(pl.col("price"))
    source = frame.lazy().with_columns(adjusted=adjusted)
    assert source.collect_schema()["adjusted"] == pl.Unknown

    def leaf(column: str) -> pl.Expr:
        if indicator == "drawdown":
            return ti.drawdown(column).struct.field("DD")
        if indicator == "thermo":
            return ti.thermo(column, "low", length=2, talib=False).struct.field("thermo")
        return ti.smc(column, column, "low", "low", abr_length=1, vol_length=2, talib=False).struct.field(
            "SMCbi_1_50_2_5"
        )

    unknown = source.select(leaf("adjusted").over("group"))
    known = source.select(leaf("price").over("group"))
    assert unknown.collect_schema().dtypes() == [pl.Unknown]
    known_dtype = pl.Int32 if indicator == "smc" else pl.UInt16
    assert known.collect_schema().dtypes() == [known_dtype]
    for engine in ("auto", "in-memory"):
        result = unknown.collect(engine=engine)
        reference = known.collect(engine=engine)
        assert result.dtypes == [pl.Int16]
        assert reference.dtypes == [known_dtype]
        assert_frame_equal(result, reference.cast(pl.Int16), check_exact=True)
        if indicator == "drawdown":
            assert result["DD"].to_list() == [0, 2, 0, 2]


@pytest.mark.parametrize("size", range(1, 7))
@pytest.mark.parametrize("offset", [-1, 1])
def test_thermo_offsets_on_flat_computed_null_prices(size: int, offset: int) -> None:
    frame = pl.DataFrame({"high": [None] * size, "low": [None] * size}).lazy()
    high, low = pl.col("high") / 2.0, pl.col("low") / 2.0
    expr = ti.thermo(high, low, length=2, talib=False, offset=offset)
    query = frame.select(expr)
    expected = query.collect(engine="in-memory").to_series().struct.unnest()
    engines = ("auto",) if pl.__version__ == "1.44.2" else ("auto", "streaming")
    for engine in engines:
        result = query.collect(engine=engine).to_series().struct.unnest()
        assert result.height == size
        assert result["thermo"].to_list() == [None] * size
        assert result.drop("thermo").equals(expected.drop("thermo"))
        assert frame.select(expr.struct.field("thermo")).collect(engine=engine).to_series().to_list() == [None] * size


@pytest.mark.parametrize("indicator", ["smc", "thermo"])
@pytest.mark.parametrize("offset", [-1, 1])
def test_grouped_fields_preserve_computed_null_offsets(indicator: str, offset: int) -> None:
    frame = pl.DataFrame({"group": [0, 0, 1, 1, 1, 2], "high": [None] * 6, "low": [None] * 6}).lazy()
    high, low = pl.col("high") / 2.0, pl.col("low") / 2.0
    if indicator == "smc":
        expr = ti.smc(high, high, low, low, abr_length=2, vol_length=2, talib=False, offset=offset)
        fields = ("SMCbi_2_50_2_5", "SMCti_2_50_2_5")
    else:
        expr = ti.thermo(high, low, length=2, talib=False, offset=offset)
        fields = ("thermo",)
    aggregate = frame.group_by("group", maintain_order=True).agg(expr)
    window = frame.select(expr.over("group"))
    reference = frame.select(high.shift(offset).over("group").alias("expected"))
    for engine in ("in-memory", "auto", "streaming"):
        grouped = aggregate.collect(engine=engine)
        result = window.collect(engine=engine)
        assert grouped.to_series(1).list.len().to_list() == [2, 3, 1]
        grouped_fields = grouped.to_series(1).explode().struct.unnest()
        window_fields = result.to_series().struct.unnest()
        assert_frame_equal(grouped_fields, window_fields, check_exact=True)
        for field in fields:
            expected = reference.collect(engine=engine).to_series()
            assert expected.to_list() == [None] * 6
            assert_series_equal(window_fields[field], expected.alias(field))
