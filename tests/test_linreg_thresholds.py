"""Public LINREG threshold and validation regressions."""

from decimal import Decimal
from fractions import Fraction
from itertools import accumulate
from math import isfinite, nextafter

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_series_equal

from polars_ti import ma, smc, thermo
from polars_ti.maps import Imports


WIDE = 2**62
SMC_SUFFIX = "_1_50_3_5"


class _FloatCompanion(float):
    def as_integer_ratio(self) -> tuple[int, int]:
        raise AssertionError("caller code must not qualify an ordinary factor")


def _endpoint(values: list[int | Fraction]) -> Fraction:
    center = Fraction(len(values) - 1, 2)
    coordinates = [index - center for index in range(len(values))]
    slope = sum(x * y for x, y in zip(coordinates, values, strict=True)) / sum(x * x for x in coordinates)
    return Fraction(sum(values), len(values)) + center * slope


def _thermo_prices(moves: list[int | None]) -> pl.DataFrame:
    high = list(
        accumulate((0, *((-1) ** index * (WIDE if value is None else value) for index, value in enumerate(moves))))
    )
    for index, move in enumerate(moves, 1):
        if move is None:
            high[index] = None
    return pl.DataFrame({"high": pl.Series(high, dtype=pl.Int64), "low": pl.Series([0] * len(high), dtype=pl.UInt8)})


def _thermo_expr(**kwargs) -> pl.Expr:
    return thermo("high", "low", length=3, mamode="linreg", **kwargs)


def _smc_expr(**kwargs) -> pl.Expr:
    return smc("high", "high", "low", "low", abr_length=1, vol_length=3, mamode="linreg", **kwargs)


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("asint", [False, True])
@pytest.mark.parametrize("pulse", [-1, 0, 1], ids=["falling", "tie", "rising"])
def test_thermo_linreg_wide_pulses(pulse: int, asint: bool, talib: bool) -> None:
    moves = [WIDE, WIDE, WIDE + pulse]
    frame = _thermo_prices(moves)
    result = frame.select(_thermo_expr(long=1.0, short=1.0, asint=asint, talib=talib)).to_series().struct.unnest()
    raw = pl.Series("thermo", [None, *moves], dtype=pl.UInt64)
    average = frame.with_columns(raw).select(ma("linreg", "thermo", 3, talib=talib)).to_series().rename("thermo_ma")
    assert_series_equal(result["thermo"], raw)
    assert_series_equal(result["thermo_ma"], average, check_exact=True)
    assert average[-1] == float(moves[-1])
    assert result["thermo_long"].dtype == result["thermo_short"].dtype == (pl.Int64 if asint else pl.Boolean)
    endpoint = _endpoint(moves)
    assert result["thermo_long"][-1] == (moves[-1] < endpoint)
    assert result["thermo_short"][-1] == (moves[-1] > endpoint)


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("pulse", [-1, 0, 1], ids=["falling", "tie", "rising"])
@pytest.mark.parametrize("factor", [1.0, Decimal("0.9999999999999999999999999999999999999"), nextafter(1.0, 2.0)])
def test_smc_linreg_wide_pulses(pulse: int, factor: float | Decimal, talib: bool) -> None:
    ranges = [WIDE, WIDE, WIDE + pulse]
    frame = pl.DataFrame({"high": pl.Series(ranges, dtype=pl.UInt64), "low": pl.Series([0] * 3, dtype=pl.Int8)})
    # A literal expression deliberately uses the ordinary real threshold.
    actual = frame.select(_smc_expr(vol_ratio=factor, talib=talib, asint=False)).to_series().struct.unnest()
    ordinary = frame.select(_smc_expr(vol_ratio=pl.lit(factor), talib=talib, asint=False)).to_series().struct.unnest()
    flag = "SMChv" + SMC_SUFFIX
    assert actual.drop(flag).equals(ordinary.drop(flag))
    assert actual[flag].dtype == pl.Boolean
    assert actual[flag][-1] == (ranges[-1] > _endpoint(ranges) * Fraction(factor))


@pytest.mark.parametrize("talib", [False, True])
@pytest.mark.parametrize("offset", [-1, 1])
@pytest.mark.parametrize("companion", [None, float("nan"), _FloatCompanion(1.0)], ids=["null", "nan", "subclass"])
def test_thermo_linreg_mixed_grouped_companion(companion, offset: int, talib: bool) -> None:
    falling = _thermo_prices([WIDE, WIDE, WIDE - 1, WIDE]).with_columns(group=pl.lit(0))
    rising = _thermo_prices([WIDE, WIDE, WIDE + 1, WIDE]).with_columns(group=pl.lit(1))
    frame = pl.concat([falling, rising], rechunk=False).with_row_index().sort(pl.col("index") % 5, "group").lazy()
    rounded = _thermo_expr(long=1.0, short=companion, talib=talib, offset=offset, asint=False).over("group")
    full = frame.select(rounded.alias("out")).collect()["out"].struct.unnest()
    isolated = frame.select(rounded.struct.field("thermo_long")).collect().to_series()
    assert_series_equal(full["thermo_long"], isolated)
    assert isolated[2 * (3 + offset)] is True
    assert isolated[2 * (3 + offset) + 1] is False


@pytest.mark.parametrize("talib", [False, True])
def test_thermo_linreg_average_controls_interior_gap(talib: bool) -> None:
    frame = _thermo_prices([WIDE, WIDE, WIDE + 1, None, WIDE, WIDE, WIDE, WIDE - 1])
    result = frame.select(_thermo_expr(long=1.0, short=1.0, talib=talib)).to_series().struct.unnest()
    average = result.select(ma("linreg", "thermo", 3, talib=talib)).to_series().rename("thermo_ma")
    assert_series_equal(result["thermo_ma"], average, check_exact=True)
    assert result["thermo_short"][3] == 1
    assert result["thermo_long"][-1] == int(average[-1] is not None and isfinite(average[-1]))


@pytest.mark.parametrize("talib", [False, True])
def test_smc_linreg_epsilon_breaks_integer_tie(talib: bool) -> None:
    # A nonconstant linear window has an integer tie. Only its first value
    # retains epsilon, and its last fitted weight is negative.
    ranges = [1, 7, 13]
    epsilon = Fraction(1, 2**52)
    frame = pl.DataFrame({"high": ranges, "low": pl.Series([0] * 3, dtype=pl.UInt8)})
    flag = frame.select(_smc_expr(vol_ratio=1.0, talib=talib, asint=False).struct.field("SMChv" + SMC_SUFFIX))
    assert _endpoint(ranges) == 13
    assert flag.item(-1, 0) == (13 > _endpoint([1 + epsilon, 7, 13]))


@pytest.mark.parametrize("field", [None, "thermo", "thermo_ma", "thermo_long", "thermo_short"])
@pytest.mark.parametrize("terminal", ["schema", "direct", "primed"])
def test_thermo_linreg_invalid_companion_validates_isolated_fields(field, terminal: str) -> None:
    frame = _thermo_prices([WIDE, WIDE, WIDE - 1]).lazy()
    expression = _thermo_expr(long=1.0, short="bad")
    query = frame.select(expression if field is None else expression.struct.field(field))
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="arithmetic on (dtypes f64 and str|string and numeric)"
    ):
        if terminal != "direct":
            query.collect_schema()
        if terminal != "schema":
            query.collect()


def test_thermo_linreg_list_companion_fails_after_schema() -> None:
    frame = _thermo_prices([WIDE, WIDE, WIDE - 1]).lazy()
    expression = _thermo_expr(long=1.0, short=[1, 2]).struct.field("thermo")
    query = frame.select(expression)
    assert query.collect_schema()["thermo"] == pl.UInt64
    with pytest.raises((pl.exceptions.InvalidOperationError, pl.exceptions.SchemaError), match="List|list"):
        query.collect()
    with pytest.raises(TypeError):
        _thermo_expr(long=[1, 2], short=1.0)


@pytest.mark.parametrize("consumer", ["thermo", "smc"])
@pytest.mark.parametrize("factor", [Decimal("1E-39"), Decimal("1E-38")])
@pytest.mark.skipif(not Imports["talib"], reason="requires the genuine TA-Lib period validation")
def test_linreg_scale_error_precedes_c_period_on_nonflag_leaf(consumer: str, factor: Decimal) -> None:
    frame = _thermo_prices([WIDE, WIDE, WIDE - 1]).lazy()

    def query() -> pl.LazyFrame:
        if consumer == "thermo":
            signal = thermo("high", "low", length=100001, long=1.0, short=factor, mamode="linreg")
            field = "thermo"
        else:
            signal = smc(
                "high", "high", "low", "low", abr_length=1, vol_length=100001, vol_ratio=factor, mamode="linreg"
            )
            field = "SMCbi_1_50_100001_5"
        return frame.select(signal.struct.field(field))

    if factor == Decimal("1E-39"):
        with pytest.raises(pl.exceptions.PanicException, match="scale|precision"):
            query().collect_schema()
        with pytest.raises(pl.exceptions.PanicException, match="scale|precision"):
            query().collect()
    else:
        assert len(query().collect_schema()) == 1
        with pytest.raises(Exception, match="TA_BAD_PARAM"):
            query().collect()
        primed = query()
        primed.collect_schema()
        with pytest.raises(Exception, match="TA_BAD_PARAM"):
            primed.collect()


@pytest.mark.skipif(
    np.longdouble is np.float64 or np.finfo(np.longdouble).nmant <= 60, reason="needs extended precision"
)
def test_thermo_linreg_extended_literal_uses_polars_float64() -> None:
    # The extended bits would turn both strict comparisons true at this tie.
    frame = _thermo_prices([WIDE] * 3)
    delta = np.longdouble(2) ** -60
    long, short = np.longdouble(1) + delta, np.longdouble(1) - delta
    assert short < 1 < long
    assert frame.select(pl.lit(long).alias("long"), pl.lit(short).alias("short")).row(0) == (1.0, 1.0)
    result = frame.select(_thermo_expr(long=long, short=short, talib=False)).to_series().struct.unnest()
    assert result["thermo_long"][-1] == result["thermo_short"][-1] == 0


def test_smc_linreg_expression_factor_and_narrow_scope() -> None:
    window = 5000
    ranges = [2**32 - 10] * window
    ranges[1667] -= 1
    frame = pl.DataFrame({"high": ranges, "low": [0] * window, "factor": [1.0] * window})
    assert ranges[-1] - _endpoint(ranges) == Fraction(1, 4167500)
    for dtype, factor in ((pl.UInt32, 1.0), (pl.Int64, pl.col("factor"))):
        expr = smc(
            "high",
            "high",
            "low",
            "low",
            abr_length=1,
            vol_length=window,
            vol_ratio=factor,
            mamode="linreg",
            talib=False,
        )
        result = frame.cast({"high": dtype, "low": dtype}).select(expr.struct.field("SMChv_1_50_5000_5"))
        assert result.item(-1, 0) == 0


@pytest.mark.parametrize("talib", [False, True])
def test_thermo_linreg_unsigned_rail_and_scalar_low(talib: bool) -> None:
    rail = 2**64 - 1
    frame = pl.DataFrame({"high": pl.Series([0, rail, 0, rail - 1], dtype=pl.UInt64)})
    term = thermo("high", pl.lit(0, dtype=pl.Int8), length=3, long=1.0, short=1.0, mamode="linreg", talib=talib)
    query = frame.lazy().select(term.struct.field("thermo_long"))
    assert rail - 1 < _endpoint([rail, rail, rail - 1])
    assert query.collect().item(-1, 0) == 1
    assert query.collect(engine="streaming").item(-1, 0) == 1


def test_linreg_decimal_oversize_is_guarded_before_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    from polars_ti.utils import _threshold_ma

    def ratio_must_not_run(value: Decimal) -> tuple[int, int]:
        raise AssertionError(f"oversized Decimal reached ratio conversion: {value}")

    monkeypatch.setattr(_threshold_ma, "_factor", ratio_must_not_run)
    for text in ("1e-200000", "0e-50", "1e200000", "1e38", "0e50", "9" * 39):
        assert _threshold_ma.linreg_options(Decimal(text)) is None


@pytest.mark.parametrize("effective_epsilon", [False, True])
@pytest.mark.parametrize("wide", [2**62 + 1, 2**126 - 1], ids=["bounded", "python-fallback"])
def test_linreg_radix_carry_and_fallback_match_centered_oracle(wide: int, effective_epsilon: bool) -> None:
    from polars_ti.utils._threshold_ma import _bounded_linreg

    values = [wide, wide, wide, wide + 1, None, -wide, -wide, -wide + 1, -2, 0, 1, 7, 13]
    precision = 10**37
    ratios = [(1, 1), (0, 1), (precision - 1, precision), (precision + 1, precision), (-precision - 1, precision)]
    source = pl.Series("value", values, dtype=pl.Int128)
    assert (_bounded_linreg(source, 3, tuple(ratios), effective_epsilon) is None) == (wide > 2**64)
    _assert_linreg_signs(source, 3, ratios, effective_epsilon)


def _assert_linreg_signs(
    source: pl.Series, length: int, ratios: list[tuple[int, int]], effective_epsilon: bool
) -> None:
    from polars_ti.utils._threshold_ma import linreg_signs

    values = source.to_list()
    signs = source.to_frame().select(
        linreg_signs(pl.col("value"), length, tuple(ratios), effective_epsilon=effective_epsilon)
    )
    for index, (numerator, denominator) in enumerate(ratios):
        expected = []
        for row, observation in enumerate(values):
            window = values[max(row - length + 1, 0) : row + 1]
            if len(window) < length or observation is None or None in window:
                expected.append(None)
                continue
            scaled = [
                Fraction(value) + Fraction(int(effective_epsilon and -2 <= value <= 1), 2**52) for value in window
            ]
            delta = scaled[-1] - _endpoint(scaled) * Fraction(numerator, denominator)
            expected.append(int(delta > 0) - int(delta < 0))
        assert signs.to_series().struct.field(f"sign_{index}").to_list() == expected


def test_thermo_linreg_factor_qualification_uses_type_identity() -> None:
    class LooksLikeFloat(type):
        def __hash__(cls) -> int:
            return hash(float)

        def __eq__(cls, other: type) -> bool:
            return other is float or other is cls

    class Companion(_FloatCompanion, metaclass=LooksLikeFloat):
        pass

    frame = _thermo_prices([WIDE, WIDE, WIDE - 1])
    expr = _thermo_expr(long=1.0, short=Companion(1.0), talib=False)
    assert frame.select(expr.struct.field("thermo_long")).item(-1, 0) == 1


@pytest.mark.parametrize(
    ("values", "length", "factor", "epsilon", "uses_carry"),
    [
        ([WIDE, WIDE, WIDE + 1, WIDE - 1] * 70, 3, Fraction(10**37 + 1, 10**37), False, False),
        ([1, 7, 13] * 90, 3, Fraction(10**37 + 1, 10**37), True, True),
        ([-2, -1, 0, 1, 2, 2**60, 2**61 + 1] * 40, 129, Fraction(nextafter(2.0**-112, 1.0)), True, False),
    ],
    ids=["near-unity", "epsilon-tie", "tiny-factor"],
)
def test_linreg_bounded_shortcuts_and_ambiguous_ties(
    values: list[int], length: int, factor: Fraction, epsilon: bool, uses_carry: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from polars_ti.utils import _threshold_ma

    original_radix = _threshold_ma._linreg_radix_sign
    carry_used = False

    def observe_radix(window: _threshold_ma._LinregWindow, numerator: int, denominator: int) -> pl.Series | None:
        nonlocal carry_used
        carry_used = True
        return original_radix(window, numerator, denominator)

    monkeypatch.setattr(_threshold_ma, "_linreg_radix_sign", observe_radix)
    source = pl.Series("value", values, dtype=pl.Int128)
    _assert_linreg_signs(source, length, [factor.as_integer_ratio()], epsilon)
    assert carry_used is uses_carry


@pytest.mark.parametrize("offset", [2**63, -(2**63) - 1, np.uint64(2**63)], ids=["unsigned", "int128", "numpy"])
@pytest.mark.parametrize("field", [None, "thermo", "thermo_ma", "thermo_long", "thermo_short"])
@pytest.mark.parametrize("case", ["native", "requested", "competing-c-period"])
def test_thermo_linreg_streaming_validates_offset_before_average(offset, field: str | None, case: str) -> None:
    if case == "competing-c-period" and not Imports["talib"]:
        pytest.skip("requires genuine TA-Lib period validation")
    length = 100001 if case == "competing-c-period" else 3
    frame = _thermo_prices([WIDE] * 3).lazy()

    def query(short: float | None) -> pl.LazyFrame:
        term = thermo(
            "high", "low", length, long=1.0, short=short, mamode="linreg", talib=case != "native", offset=offset
        )
        return frame.select((term if field is None else term.struct.field(field)).alias("out"))

    def diagnostic(term: pl.LazyFrame) -> str:
        with pytest.raises(pl.exceptions.ComputeError, match="invalid value of 'n' in shift") as error:
            term.collect(engine="streaming")
        return str(error.value).splitlines()[0]

    expected = query(None)
    actual = query(1.0)
    assert expected.collect_schema() == actual.collect_schema()
    assert diagnostic(actual) == diagnostic(expected)
    assert diagnostic(query(1.0)) == diagnostic(query(None))


class _MultiplyingFloat(float):
    def __new__(cls, events: list[str]):
        instance = super().__new__(cls, 1.0)
        instance.events = events
        return instance

    def __mul__(self, other: pl.Expr) -> pl.Expr:
        self.events.append("mul")
        return 1.0 * other

    @property
    def __class__(self) -> type:
        self.events.append("__class__")
        raise RuntimeError("unexpected factor protocol")


class _OutputFlag:
    def __init__(self, decisions: list[bool]) -> None:
        self.decisions = decisions
        self.events: list[bool] = []

    def __bool__(self) -> bool:
        index = len(self.events)
        decision = self.decisions[index] if index < len(self.decisions) else not self.decisions[-1]
        self.events.append(decision)
        return decision


@pytest.mark.parametrize("talib", [False, True])
def test_smc_linreg_preserves_multiplier_protocol(talib: bool) -> None:
    events: list[str] = []
    frame = pl.LazyFrame({"high": [WIDE, WIDE, WIDE + 1], "low": [0] * 3})
    actual = frame.select(_smc_expr(vol_ratio=_MultiplyingFloat(events), talib=talib).alias("out"))
    original = frame.select(_smc_expr(vol_ratio=pl.lit(1.0), talib=talib).alias("out"))
    assert events == ["mul", "mul"]
    assert actual.collect_schema() == original.collect_schema()
    assert_series_equal(actual.collect()["out"], original.collect()["out"], check_exact=True)
    assert events == ["mul", "mul"]


@pytest.mark.parametrize("consumer", ["thermo", "mixed", "smc"])
@pytest.mark.parametrize("initial", [False, True], ids=["false-then-true", "true-then-false"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("talib", [False, True])
def test_linreg_reuses_ordinary_flag_representation(consumer: str, initial: bool, offset: int, talib: bool) -> None:
    from polars_ti.utils._polars import POLARS_2

    calls = 2 + int(POLARS_2) + int(POLARS_2 and consumer != "smc" and offset != 0)
    # The later unresolved/null branches can disagree with the ordinary branch.
    decisions = [not initial, initial, *([not initial] * (calls - 2))]
    output = _OutputFlag(decisions)
    if consumer == "smc":
        frame = pl.DataFrame({"high": [WIDE, WIDE, WIDE + 1, WIDE], "low": [0] * 4})
        term = _smc_expr(asint=output, vol_ratio=1.0, offset=offset, talib=talib)
        original = _smc_expr(asint=initial, vol_ratio=1.0, offset=offset, talib=talib)
        flags = tuple(name + SMC_SUFFIX for name in ("SMChv", "SMCbf", "SMCtf"))
    else:
        frame = _thermo_prices([WIDE, WIDE, WIDE - 1, WIDE])
        short = None if consumer == "mixed" else 1.0
        term = _thermo_expr(asint=output, long=1.0, short=short, offset=offset, talib=talib)
        original = _thermo_expr(asint=initial, long=1.0, short=short, offset=offset, talib=talib)
        flags = ("thermo_long", "thermo_short")
    assert output.events == decisions
    query = frame.lazy().select(term.alias("out"))
    dtype = pl.Int64 if initial else pl.Boolean
    assert all(query.collect_schema()["out"].to_schema()[field] == dtype for field in flags)
    expected = frame.select(original.alias("out"))["out"]
    assert_series_equal(query.collect()["out"], expected, check_exact=True)
    assert output.events == decisions


@pytest.mark.parametrize("consumer", ["thermo", "smc"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("talib", [False, True])
def test_linreg_reduced_low_preserves_wide_flags(consumer: str, grouped: bool, engine: str, talib: bool) -> None:
    low = pl.col("low").first()
    if consumer == "thermo":
        frame = _thermo_prices([WIDE, WIDE, WIDE + 1])
        term = thermo("high", low, length=3, long=1.0, short=1.0, mamode="linreg", talib=talib)
        target = "thermo_short"
    else:
        frame = pl.DataFrame({"high": [WIDE, WIDE, WIDE + 1], "low": [0] * 3})
        term = smc("high", "high", low, "low", abr_length=1, vol_length=3, vol_ratio=1.0, mamode="linreg", talib=talib)
        target = "SMChv" + SMC_SUFFIX
    if grouped:
        frame = pl.concat([frame.with_columns(group=pl.lit(group)) for group in (0, 1)], rechunk=False)
        term = term.over("group")
    plan = frame.lazy().select(term.alias("out"))
    assert plan.collect_schema()["out"].to_schema()[target] == pl.Int64
    full = plan.collect(engine=engine)["out"].struct.field(target)
    isolated = frame.lazy().select(term.struct.field(target)).collect(engine=engine)[target]
    assert_series_equal(full, isolated)
    assert isolated[-1] == isolated[frame.height // (2 if grouped else 1) - 1] == 1


@pytest.mark.parametrize("offset", [-1, 1])
@pytest.mark.parametrize("talib", [False, True])
def test_thermo_linreg_pure_grouped_offsets(offset: int, talib: bool) -> None:
    falling = _thermo_prices([WIDE, WIDE, WIDE - 1, WIDE]).with_columns(group=pl.lit(0))
    rising = _thermo_prices([WIDE, WIDE, WIDE + 1, WIDE]).with_columns(group=pl.lit(1))
    frame = pl.concat([falling, rising], rechunk=False).with_row_index().sort(pl.col("index") % 5, "group").lazy()
    kwargs = dict(long=1.0, short=1.0, talib=talib, asint=False)
    original = frame.select(_thermo_expr(**kwargs).over("group").alias("out")).collect()["out"].struct.unnest()
    term = _thermo_expr(offset=offset, **kwargs).over("group")
    for engine in ("in-memory", "streaming"):
        result = frame.select(term.alias("out")).collect(engine=engine)["out"].struct.unnest()
        for field in result.columns:
            assert_series_equal(
                result[field], original.select(pl.col(field).shift(offset).over(frame.collect()["group"]))[field]
            )
        assert result["thermo_long"][2 * (3 + offset)] is True
        assert result["thermo_short"][2 * (3 + offset) + 1] is True
