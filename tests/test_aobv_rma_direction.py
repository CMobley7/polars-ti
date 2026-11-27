"""Public AOBV direction and RMA compatibility controls."""

from collections.abc import Sequence
from fractions import Fraction
from math import isclose, isnan, nan
from typing import Self

import polars as pl
import pytest

import polars_ti as ti
from polars_ti._typing import IntoExpr
from polars_ti.maps import Imports
from polars_ti.volume.obv import _native_obv

RAIL = 2**63
ENGINES = ("auto", "in-memory", "streaming")
NAMES = ("OBV", "OBV_min_2", "OBV_max_2", "OBVr_2", "OBVr_3", "AOBV_LR_2", "AOBV_SR_2")
VALUES = (9, 7, 9, 3)
HIGH = (RAIL, RAIL + 1, RAIL, RAIL - 1)
Cell = int | float | None
Row = tuple[Cell, ...]


def _frame(closes: Sequence[Cell], volumes: Sequence[Cell], price: pl.DataType, volume: pl.DataType) -> pl.DataFrame:
    return pl.DataFrame([pl.Series("close", closes, dtype=price), pl.Series("volume", volumes, dtype=volume)])


def _fields(
    close: IntoExpr = "close", volume: IntoExpr = "volume", *, request_c: bool = False, offset: int = 0
) -> list[pl.Expr]:
    return ti.aobv(close, volume, fast=3, slow=2, mamode="RMA", talib=request_c, offset=offset)


def _schema(carrier: pl.DataType, prefix: str = "r") -> pl.Schema:
    names = (*NAMES[:3], f"OBV{prefix}_2", f"OBV{prefix}_3", *NAMES[5:])
    return pl.Schema(zip(names, [carrier] * 3 + [pl.Float64] * 2 + [pl.Int64] * 2, strict=True))


def _levels(
    closes: Sequence[Cell],
    volumes: Sequence[Cell],
    *,
    c_seed: bool = False,
    unsigned_product: bool = False,
) -> list[Cell]:
    state = None
    previous = None
    levels = []
    for close, volume in zip(closes, volumes, strict=True):
        if state is None:
            if close is not None and volume is not None:
                state = volume if c_seed else 0
            levels.append(state)
        else:
            direction = 0 if close is None or previous is None else int(close > previous) - int(close < previous)
            if volume is None or (unsigned_product and direction < 0):
                levels.append(None)
            else:
                state += direction * volume
                levels.append(state)
        previous = close
    return levels


def _binary_rma(levels: Sequence[Cell], length: int) -> list[float]:
    state = nan
    alpha = 1.0 / length
    values = []
    for level in levels:
        if level is not None:
            observation = float(level)
            state = observation if isnan(state) else alpha * observation + (1.0 - alpha) * state
        values.append(state)
    return values


def _fraction_rma(levels: Sequence[int], length: int) -> list[Fraction]:
    state = Fraction(levels[0])
    values = [state]
    for level in levels[1:]:
        state += (level - state) / length
        values.append(state)
    return values


def _flags(fast: Sequence[float | Fraction], slow: Sequence[float | Fraction]) -> list[tuple[int, int]]:
    flags = [(0, 0)] * min(2, len(fast))
    for index in range(2, len(fast)):
        usable = not any(isnan(value) for value in (slow[index], slow[index - 2]))
        moving = usable and slow[index] != slow[index - 2]
        flags.append((int(moving and fast[index] > fast[index - 2]), int(moving and fast[index] < fast[index - 2])))
    return flags


def _rows(
    levels: Sequence[Cell],
    *,
    private: Sequence[Cell] | None = None,
    offset: int = 0,
) -> list[Row]:
    private = levels if private is None else private
    fast, slow = _binary_rma(private, 2), _binary_rma(private, 3)
    rows: list[Row] = []
    for index, (level, fast_value, slow_value, (long, short)) in enumerate(
        zip(levels, fast, slow, _flags(fast, slow), strict=True)
    ):
        previous = levels[index - 1] if index else None
        low = min(previous, level) if previous is not None and level is not None else None
        high = max(previous, level) if previous is not None and level is not None else None
        rows.append((level, low, high, fast_value, slow_value, long, short))
    return [rows[index - offset] if 0 <= index - offset < len(rows) else (None,) * 7 for index in range(len(rows))]


def _check_rows(actual: pl.DataFrame, expected: Sequence[Row]) -> None:
    assert actual.height == len(expected)
    for got, want in zip(actual.rows(), expected, strict=True):
        # Hex distinguishes signed zeros and checks each rounded binary64 bit.
        assert tuple(value.hex() if isinstance(value, float) else value for value in got) == tuple(
            value.hex() if isinstance(value, float) else value for value in want
        )


def _check_query(query: pl.LazyFrame, schema: pl.Schema, expected: Sequence[Row], engine: str) -> None:
    assert query.collect_schema() == schema
    actual = query.collect(engine=engine)
    assert actual.schema == schema
    _check_rows(actual, expected)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("request_c", [False, True])
@pytest.mark.parametrize(
    ("closes", "volumes", "price_type", "sign"),
    [
        pytest.param((-RAIL, 0, 0, 0), (0, 1, 1, 1), pl.Int64, 1, id="signed-half-range"),
        pytest.param((-RAIL, RAIL - 1, RAIL - 1, RAIL - 1), (0, 1, 1, 1), pl.Int64, 1, id="signed-full-rise"),
        pytest.param((RAIL - 1, -RAIL, -RAIL, -RAIL), (0, 1, 1, 1), pl.Int64, -1, id="signed-full-fall"),
        pytest.param((-RAIL, 0, 0, 0), (17, 1, 1, 1), pl.Int64, 1, id="backend-seed"),
        pytest.param((-128, 127, 127, 127), (0, 1, 1, 1), pl.Int8, 1, id="narrow-signed-price"),
        pytest.param(HIGH, (0, 7, 9, 3), pl.UInt64, 0, id="high-uint64"),
        pytest.param((RAIL - 3, RAIL - 2, RAIL - 1, RAIL - 2), (0, 7, 9, 3), pl.Int64, 0, id="adjacent-signed"),
    ],
)
def test_integer_price_direction(
    closes: tuple[int, ...], volumes: tuple[int, ...], price_type: pl.DataType, sign: int, request_c: bool, engine: str
) -> None:
    """Check each published field with exact order and independent recurrences."""
    c_route = request_c and Imports["talib"]
    levels = _levels(closes, volumes, c_seed=c_route)
    private = _levels([float(close) for close in closes], volumes, c_seed=True) if c_route else levels
    public = [float(level) if level is not None else None for level in levels] if c_route else levels
    expected = _rows(public, private=private)
    if sign:
        assert private == levels
        seed = volumes[0] if c_route else 0
        exact_fast = _fraction_rma([seed, seed + sign, seed + sign, seed + sign], 2)
        exact_slow = _fraction_rma([seed, seed + sign, seed + sign, seed + sign], 3)
        assert exact_fast[-1] == seed + sign * Fraction(7, 8)
        assert exact_slow[-1] == seed + sign * Fraction(19, 27)
        assert [row[5:] for row in expected] == _flags(exact_fast, exact_slow)
        for row, fast, slow in zip(expected, exact_fast, exact_slow, strict=True):
            assert isclose(row[3], float(fast), rel_tol=1e-15)
            assert isclose(row[4], float(slow), rel_tol=1e-15)
    if closes == HIGH:
        assert [row[6] for row in expected] == ([0, 0, 0, 0] if c_route else [0, 0, 0, 1])
    frame = _frame(closes, volumes, price_type, pl.Int64)
    _check_query(
        frame.lazy().select(_fields(request_c=request_c)),
        _schema(pl.Float64 if c_route else pl.Int128),
        expected,
        engine,
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("volume_type", [pl.UInt32, pl.UInt64])
@pytest.mark.parametrize(
    ("closes", "price_type"),
    [((0, 1, 0, -1), pl.Int64), (HIGH, pl.UInt64), ((-RAIL, 0, -RAIL, 0), pl.Int64)],
)
@pytest.mark.parametrize("volumes", [VALUES, (9, 7, 0, 3)], ids=["positive-fall", "zero-fall"])
def test_unsigned_volume_retains_falling_gap(
    engine: str, volume_type: pl.DataType, closes: tuple[int, ...], price_type: pl.DataType, volumes: tuple[int, ...]
) -> None:
    """Keep unsigned private falling gaps while publishing the exact raw levels."""
    frame = _frame(closes, volumes, price_type, volume_type)
    private = _levels(closes, volumes, unsigned_product=True)
    assert private == [0, 7, None, 10 if closes[-1] > closes[-2] else None]
    expected = _rows(_levels(closes, volumes), private=private)
    _check_query(frame.lazy().select(_fields()), _schema(pl.Int128), expected, engine)


@pytest.mark.parametrize(("volume_type", "modulus"), [(pl.UInt32, 2**32), (pl.UInt64, 2**64)])
def test_unsigned_rma_private_carrier(volume_type: pl.DataType, modulus: int) -> None:
    """Retain unsigned wrap, falling gaps and the next usable observation."""
    closes = (1, 2, 3, 2, 1, 2, 2)
    volumes = (9, modulus - 1, 2, 0, 3, 7, None)
    frame = _frame(closes, volumes, pl.Int64, volume_type)
    public = _levels(closes, volumes)
    private = [None if level is None else level % modulus for level in _levels(closes, volumes, unsigned_product=True)]
    assert private == [0, modulus - 1, 1, None, None, 8, None]
    levels = _native_obv(
        pl.col("close"), pl.col("volume"), exact_volume=False, widen_direction=True, stable_cumulative_dtype=True
    )
    private_frame = frame.select(levels.alias("level"))
    assert private_frame.schema == pl.Schema({"level": volume_type})
    assert private_frame["level"].to_list() == private
    result = frame.ti.aobv(fast=2, slow=3, mamode="rma", talib=False)
    assert result.schema == _schema(pl.Int128)
    _check_rows(result, _rows(public, private=private))


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("volume_type", [pl.UInt32, pl.UInt64])
def test_grouped_unsigned_rma_restarts(engine: str, volume_type: pl.DataType) -> None:
    """Keep group-local paired seeds, rising and tied observations and falling gaps."""
    prices = ((None, 2, 3, 2, 1, None, 3, 4), (9, 8, 9, 8, 8, 7, 8, 9))
    amounts = ((1, 7, 5, 0, 4, 3, 2, 7), (None, 5, 4, 3, 1, 0, None, 8))
    pieces = [
        _frame(closes, volumes, pl.Float64, pl.Int64).with_columns(group=pl.lit(group))
        for group, (closes, volumes) in enumerate(zip(prices, amounts, strict=True))
    ]
    fields = _fields(pl.col("close").shift(0), pl.col("volume").cast(volume_type))
    query = pl.concat(pieces, rechunk=False).lazy().select([field.over("group") for field in fields])
    expected = [
        row
        for closes, volumes in zip(prices, amounts, strict=True)
        for row in _rows(_levels(closes, volumes), private=_levels(closes, volumes, unsigned_product=True))
    ]
    _check_query(query, _schema(pl.Int128), expected, engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("closes", "volumes"),
    [
        ((), ()),
        ((-RAIL,), (17,)),
        ((None,) * 4, (None,) * 4),
        ((-RAIL, 0, -RAIL, 0, 0, 0), (0, -1, -2, 3, -4, 0)),
        ((None, -RAIL, 0, None, 0, -RAIL, 0, 0), (1, 7, 1, 1, None, 1, 1, 1)),
    ],
)
def test_native_seeds_ties_and_gaps(
    engine: str, closes: tuple[int | None, ...], volumes: tuple[int | None, ...]
) -> None:
    """Keep the native missing-data masks, RMA carry and signed volume semantics."""
    frame = _frame(closes, volumes, pl.Int64, pl.Int64)
    _check_query(frame.lazy().select(_fields()), _schema(pl.Int128), _rows(_levels(closes, volumes)), engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("layout", ["flat", "inline", "chunks", "window", "group", "literal", "reduced"])
@pytest.mark.parametrize("volume_type", [pl.Int8, pl.UInt8, pl.Int16, pl.UInt16])
def test_high_unsigned_prices_with_narrow_volumes(engine: str, layout: str, volume_type: pl.DataType) -> None:
    """Exercise both optional RMA branches and group-local direction."""
    other = (RAIL + 1, RAIL, RAIL + 1, RAIL + 2)
    left = _frame(HIGH, VALUES, pl.UInt64, volume_type).with_columns(group=pl.lit(0))
    right = _frame(other, VALUES, pl.UInt64, volume_type).with_columns(group=pl.lit(1))
    inputs = [left[:1], left[1:], right[:2], right[2:]] if layout == "chunks" else [left, right]
    frame = pl.concat(inputs, rechunk=layout != "chunks").lazy()
    close, volume = pl.col("close"), pl.col("volume")
    if layout == "inline":
        close, volume = close.shift(0).alias("price"), volume.shift(0).alias("amount")
    elif layout == "literal":
        close = pl.lit(RAIL, pl.UInt64)
    elif layout == "reduced":
        close = close.first()
    offset = {"window": 1, "group": -1, "chunks": 1}.get(layout, 0)
    fields = _fields(close, volume, offset=offset)
    schema = _schema(pl.Int64 if pl.get_index_type() == pl.UInt32 else pl.Int128)
    if layout == "group":
        expected_schema = pl.Schema({"group": pl.Int32, **{name: pl.List(dtype) for name, dtype in schema.items()}})
        query = frame.group_by("group", maintain_order=True).agg(fields)
        assert query.collect_schema() == expected_schema
        actual = query.collect(engine=engine)
        assert actual.schema == expected_schema
        assert actual["group"].to_list() == [0, 1]
        for group, closes in zip(actual.iter_slices(1), (HIGH, other), strict=True):
            _check_rows(group.select(*NAMES).explode(*NAMES), _rows(_levels(closes, VALUES), offset=offset))
        return
    if layout == "window":
        fields = [field.over("group") for field in fields]
        expected = _rows(_levels(HIGH, VALUES), offset=offset) + _rows(_levels(other, VALUES), offset=offset)
    else:
        closes = (RAIL,) * 8 if layout in ("literal", "reduced") else HIGH + other
        expected = _rows(_levels(closes, VALUES * 2), offset=offset)
    _check_query(frame.select(fields), schema, expected, engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("reduced", [False, True])
def test_signed_rail_with_scalar_volume_and_selected_leaves(engine: str, reduced: bool) -> None:
    """Verify the full result and each isolated leaf for both scalar volume shapes."""
    closes = (-RAIL, 0, -RAIL, 0)
    frame = _frame(closes, (3, 5, 7, 9), pl.Int64, pl.Int64).lazy()
    fields = _fields("close", pl.col("volume").first() if reduced else pl.lit(3, pl.Int64), offset=-1)
    schema = _schema(pl.Int128)
    expected = _rows(_levels(closes, (3,) * len(closes)), offset=-1)
    _check_query(frame.select(fields), schema, expected, engine)
    for index, (field, name) in enumerate(zip(fields, NAMES, strict=True)):
        _check_query(frame.select(field), pl.Schema({name: schema[name]}), [(row[index],) for row in expected], engine)


def test_eager_and_accessor() -> None:
    """Exercise the public eager expression and DataFrame accessor."""
    closes = (RAIL - 1, -RAIL, -RAIL, -RAIL)
    frame = _frame(closes, VALUES, pl.Int64, pl.Int64)
    expected = _rows(_levels(closes, VALUES))
    eager = frame.select(_fields())
    accessor = frame.ti.aobv(fast=2, slow=3, talib=False, mamode="rma")
    assert eager.schema == accessor.schema == _schema(pl.Int128)
    _check_rows(eager, expected)
    _check_rows(accessor, expected)


@pytest.mark.parametrize(("mode", "prefix"), [([], ""), ((), ""), ("", ""), ("rubbish", "r")])
def test_mode_fallback_and_original_aliases(mode: str | list[int] | tuple[()], prefix: str) -> None:
    """Preserve EMA fallback and original aliases even when the prefix is r."""
    frame = _frame((0, 1, 1, 1), VALUES, pl.Int64, pl.Int64).lazy()
    expected = [
        (0, None, None, nan, nan, 0, 0),
        (7, 0, 7, 3.5, nan, 0, 0),
        (7, 7, 7, 5.833333333333333, 4.666666666666667, 0, 0),
        (7, 7, 7, 6.611111111111111, 5.833333333333333, 0, 0),
    ]
    query = frame.select(ti.aobv("close", "volume", fast=2, slow=3, mamode=mode, talib=False))
    _check_query(query, _schema(pl.Int128, prefix), expected, "in-memory")


@pytest.mark.parametrize("accessor", [False, True])
@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"fast": 0, "mamode": [1]}, ValueError, "fast must be an integer >= 1"),
        ({"slow": 0, "mamode": [1]}, ValueError, "slow must be an integer >= 1"),
        ({"mamode": [1]}, AttributeError, "has no attribute 'lower'"),
        ({"min_lookback": -1, "offset": pl.lit(1)}, OverflowError, "can't convert negative int to unsigned"),
        ({"offset": pl.lit(1)}, TypeError, "truth value of an Expr is ambiguous"),
    ],
)
def test_validation_order(
    accessor: bool, options: dict[str, int | str | list[int] | pl.Expr], error: type[Exception], message: str
) -> None:
    """Validate arguments in the original order through both public entry points."""
    frame = _frame((0, 1, 1, 1), VALUES, pl.Int64, pl.Int64)
    params = {"mamode": "rma", "talib": False, **options}
    with pytest.raises(error, match=message):
        if accessor:
            frame.ti.aobv(**params)
        else:
            ti.aobv("close", "volume", **params)


def test_invalid_run_length_fails_during_collection() -> None:
    """Keep the diagnostic for a missing run-length expression."""
    frame = _frame((0, 1, 1, 1), VALUES, pl.Int64, pl.Int64)
    fields = ti.aobv("close", "volume", fast=2, slow=3, mamode="rma", talib=False, run_length="bad")
    query = frame.lazy().select(fields)
    assert query.collect_schema().names()[-2:] == ["AOBV_LR_bad", "AOBV_SR_bad"]
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match='unable to find column "bad"'):
        query.collect(engine="in-memory")
    with pytest.raises(pl.exceptions.ColumnNotFoundError, match='unable to find column "bad"'):
        frame.ti.aobv(fast=2, slow=3, mamode="rma", talib=False, run_length="bad")


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("closes", "volumes", "price_type", "volume_type", "carrier", "levels"),
    [
        ((1.0, 5.0, 5.0, 1.0), VALUES, pl.Float64, pl.Float64, pl.Float64, (0.0, 7.0, 7.0, 4.0)),
        ((-RAIL, 0, 0, 0), VALUES, pl.Int64, pl.Float32, pl.Float32, (0.0, 7.0, 7.0, 7.0)),
        ((-128, 127, 126, 125), VALUES, pl.Int8, pl.Int8, pl.Int64, (0, 7, -2, -5)),
        ((1, 2, 2, 1), VALUES, pl.Int128, pl.Int64, pl.Int64, (0, 7, 7, 4)),
        ((1, 2, 2, 1), VALUES, pl.UInt128, pl.Int64, pl.Int64, (0, 7, 7, 10)),
        ((None,) * 4, VALUES, pl.Null, pl.Int64, pl.Int64, (None,) * 4),
    ],
)
def test_existing_price_and_volume_routes(
    engine: str,
    closes: tuple[Cell, ...],
    volumes: tuple[int, ...],
    price_type: pl.DataType,
    volume_type: pl.DataType,
    carrier: pl.DataType,
    levels: tuple[Cell, ...],
) -> None:
    """Preserve the established results for types outside the private direction change."""
    frame = _frame(closes, volumes, price_type, volume_type)
    _check_query(frame.lazy().select(_fields()), _schema(carrier), _rows(levels), engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_original_decimal_price_diagnostic(engine: str) -> None:
    """Preserve the unsupported Decimal price diagnostic and failure phase."""
    frame = _frame((1, 2, 2, 1), VALUES, pl.Decimal(24, 2), pl.Int64)
    query = frame.lazy().select(_fields())
    assert query.collect_schema() == _schema(pl.Int64)
    with pytest.raises(pl.exceptions.InvalidOperationError, match="is_finite.*not supported.*decimal"):
        query.collect(engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_signed_cumulative_volume_wrap_is_a_separate_issue(engine: str) -> None:
    """Grade historical private accumulation separately from exact public levels."""
    closes = (0, 1, 2, 1, 0)
    volumes = (1, *((RAIL - 1,) * 4))
    levels = _levels(closes, volumes)
    private = [((level + RAIL) % (2 * RAIL)) - RAIL if level is not None else None for level in levels]
    expected = _rows(levels, private=private)
    assert expected[-1][5:] == (1, 0)
    assert _rows(levels)[-1][5:] == (0, 1)
    frame = _frame(closes, volumes, pl.Int64, pl.Int64)
    _check_query(frame.lazy().select(_fields()), _schema(pl.Int128), expected, engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_binary64_rma_boundary_keeps_exact_rational_distinction(engine: str) -> None:
    """Keep rounding at the existing binary64 input and recurrence boundary."""
    half_rail = RAIL // 2
    closes, volumes = (0, 1, 0), (0, half_rail, 3 * half_rail // 2 - 1)
    levels = [0, half_rail, 1 - half_rail // 2]
    assert _levels(closes, volumes) == levels
    assert _fraction_rma(levels, 2)[-1] == Fraction(1, 2)
    expected = _rows(levels)
    assert expected[-1][3:] == (0.0, expected[-1][4], 0, 0)
    frame = _frame(closes, volumes, pl.Int64, pl.Int64)
    _check_query(frame.lazy().select(_fields()), _schema(pl.Int128), expected, engine)


class _ModeProbe:
    """Trace outer mode resolution and callbacks on each returned string."""

    def __init__(
        self,
        mode: str,
        *,
        inner_limit: int = 2,
        inner_spelling: str | None = None,
        spellings: dict[int, str] | None = None,
    ) -> None:
        self.events: list[tuple[str, int]] = []
        self.rma_comparisons: list[int] = []
        resolution = calls = 0
        probe = self

        class LoweredMode(str):
            ordinal: int
            __hash__ = str.__hash__

            def __new__(cls, value: str, ordinal: int) -> Self:
                instance = super().__new__(cls, value)
                instance.ordinal = ordinal
                return instance

            def lower(self) -> str:
                nonlocal calls
                calls += 1
                probe.events.append(("inner", self.ordinal))
                if calls > inner_limit:
                    raise ValueError("unexpected lower of the resolved mode")
                return super().lower() if inner_spelling is None else inner_spelling

            def __eq__(self, other: object) -> bool:
                if type(other) is str and other == "rma":
                    probe.rma_comparisons.append(self.ordinal)
                return super().__eq__(other)

        class Mode(str):
            def __len__(self) -> int:
                probe.events.append(("len", 0))
                return super().__len__()

            def lower(self) -> str:
                nonlocal resolution
                resolution += 1
                probe.events.append(("outer", resolution))
                lowered = super().lower()
                return LoweredMode(lowered if spellings is None else spellings.get(resolution, lowered), resolution)

        self.value = Mode(mode)


_MODE_OUTER_ORDER = [("len", 0), *(("outer", ordinal) for ordinal in range(1, 10))]
_MODE_NONEXACT_ORDER = [
    *_MODE_OUTER_ORDER[:6],
    ("inner", 5),
    *_MODE_OUTER_ORDER[6:8],
    ("inner", 7),
    *_MODE_OUTER_ORDER[8:],
]
_MODE_REQUESTS = [
    False,
    pytest.param(True, marks=pytest.mark.skipif(Imports["talib"], reason="TA-Lib absent fallback")),
]


def _select_mode(frame: pl.DataFrame, mode: str, *, request_c: bool = False) -> pl.LazyFrame:
    return frame.lazy().select(ti.aobv("close", "volume", fast=2, slow=3, mamode=mode, talib=request_c))


def _seeded_ema(levels: Sequence[int], period: int, *, exact: bool = False) -> list[float]:
    seed = Fraction(sum(levels[:period]), period)
    values = [nan] * (period - 1) + [float(seed)]
    alpha = 2.0 / (period + 1)
    for level in levels[period:]:
        if exact:
            seed += Fraction(2, period + 1) * (level - seed)
            values.append(float(seed))
        else:
            values.append(alpha * level + (1.0 - alpha) * values[-1])
    return values


def _rows_with_averages(levels: Sequence[int], fast: list[float], slow: list[float]) -> list[Row]:
    return [
        (*row[:3], fast_value, slow_value, long, short)
        for row, fast_value, slow_value, (long, short) in zip(
            _rows(levels), fast, slow, _flags(fast, slow), strict=True
        )
    ]


@pytest.mark.parametrize("request_c", _MODE_REQUESTS)
@pytest.mark.parametrize("accessor", [False, True])
def test_mode_subclass_rma_preserves_callback_order(request_c: bool, accessor: bool) -> None:
    """Call the returned RMA token only from its original downstream MA sites."""
    closes = (0, 1, 0, -1)
    frame = _frame(closes, VALUES, pl.Int64, pl.Int64)
    expected = _rows(_levels(closes, VALUES))
    probe = _ModeProbe("RMA")
    if accessor:
        actual = frame.ti.aobv(fast=2, slow=3, mamode=probe.value, talib=request_c)
        assert actual.schema == _schema(pl.Int128)
        _check_rows(actual, expected)
    else:
        query = _select_mode(frame, probe.value, request_c=request_c)
        assert probe.events == _MODE_NONEXACT_ORDER
        _check_query(query, _schema(pl.Int128), expected, "in-memory")
    assert probe.events == _MODE_NONEXACT_ORDER


@pytest.mark.parametrize("request_c", _MODE_REQUESTS)
def test_mode_subclass_rma_recovers_high_unsigned_prices(request_c: bool) -> None:
    """Recover high UInt64 streaming with the historical mode callback order."""
    frame = _frame(HIGH, VALUES, pl.UInt64, pl.Int64)
    probe = _ModeProbe("RMA")
    expected = _rows(_levels(HIGH, VALUES))
    assert expected[-1][-1] == 1
    _check_query(_select_mode(frame, probe.value, request_c=request_c), _schema(pl.Int128), expected, "streaming")
    assert probe.events == _MODE_NONEXACT_ORDER


@pytest.mark.parametrize("mode", ["EMA", "SMA", "WMA", "SWMA", "TRIMA"])
def test_mode_subclass_exact_modes_short_circuit(mode: str) -> None:
    """Reduce exact volumes without re-lowering the token or testing the RMA spelling."""
    frame = _frame((0, 1, 0, -1), VALUES, pl.Int64, pl.Int64)
    probe = _ModeProbe(mode, inner_limit=0)
    expected = _select_mode(frame, mode).collect(engine="in-memory")
    _check_query(_select_mode(frame, probe.value), expected.schema, expected.rows(), "in-memory")
    assert probe.events == _MODE_OUTER_ORDER
    assert 3 not in probe.rma_comparisons


def test_mode_subclass_dema_keeps_callback_order() -> None:
    """Preserve two downstream token calls for a non-exact mode other than RMA."""
    frame = _frame((0, 1, 0, -1, 1, 2, 1, 0), VALUES * 2, pl.Int64, pl.Int64)
    probe = _ModeProbe("DEMA")
    expected = _select_mode(frame, "DEMA").collect(engine="in-memory")
    _check_query(_select_mode(frame, probe.value), expected.schema, expected.rows(), "in-memory")
    assert probe.events == _MODE_NONEXACT_ORDER


def test_mode_subclass_preserves_downstream_constructor_error() -> None:
    """Keep an intentional token failure at the original slow-average construction site."""
    frame = _frame((0, 1, 0, -1), VALUES, pl.Int64, pl.Int64)
    probe = _ModeProbe("RMA", inner_limit=1)
    with pytest.raises(ValueError, match="unexpected lower of the resolved mode"):
        _select_mode(frame, probe.value)
    assert probe.events == _MODE_NONEXACT_ORDER[:-2]


@pytest.mark.parametrize(
    ("closes", "volume_type", "carrier", "levels"),
    [
        ((0, 1, 0, -1), pl.Int64, pl.Int128, (0, 7, -2, -5)),
        ((0, 1, 0, -1), pl.Int8, pl.Int64, (0, 7, -2, -5)),
        ((-RAIL, 0, 0, 0), pl.Int64, pl.Int128, (0, 7, 7, 7)),
    ],
    ids=["wide", "narrow", "signed-rail"],
)
def test_mode_subclass_rma_token_lowering_to_ema(
    closes: tuple[int, ...], volume_type: pl.DataType, carrier: pl.DataType, levels: tuple[int, ...]
) -> None:
    """Retain RMA on wide private input and downstream EMA selection on narrow volume."""
    frame = _frame(closes, VALUES, pl.Int64, volume_type)
    # The downstream token is allowed to select a different smoother.
    probe = _ModeProbe("RMA", inner_limit=3, inner_spelling="ema")
    expected = (
        _rows_with_averages(levels, _seeded_ema(levels, 2), _seeded_ema(levels, 3))
        if volume_type == pl.Int8
        else _rows(levels)
    )
    _check_query(_select_mode(frame, probe.value), _schema(carrier), expected, "in-memory")
    assert probe.events == _MODE_NONEXACT_ORDER


def test_mode_subclass_ema_token_lowering_to_rma() -> None:
    """Keep the exact EMA projection available with high UInt64 streaming input."""
    frame = _frame(HIGH, VALUES, pl.UInt64, pl.Int64)
    probe = _ModeProbe("EMA", inner_limit=1, inner_spelling="rma")
    levels = (0, 7, -2, -5)
    expected = _rows_with_averages(levels, _seeded_ema(levels, 2, exact=True), _seeded_ema(levels, 3, exact=True))
    _check_query(_select_mode(frame, probe.value), _schema(pl.Int128, "e"), expected, "streaming")
    assert probe.events == _MODE_OUTER_ORDER
    assert 3 not in probe.rma_comparisons


@pytest.mark.parametrize("legacy_mode", ["rma", "ema"])
def test_mode_subclass_stateful_resolution_uses_the_third_token(legacy_mode: str) -> None:
    """Synchronize both legacy input decisions with the same historical resolution."""
    if legacy_mode == "rma":
        levels = (0, 7, 7, 7)
        frame = _frame((-RAIL, 0, 0, 0), VALUES, pl.Int64, pl.Int64)
        probe = _ModeProbe("RMA", inner_limit=3, spellings={4: "ema"})
        expected = _rows_with_averages(levels, _seeded_ema(levels, 2), _binary_rma(levels, 3))
        order = _MODE_NONEXACT_ORDER
    else:
        levels = (0, 7, -2, -5)
        frame = _frame(HIGH, VALUES, pl.UInt64, pl.Int64)
        probe = _ModeProbe("EMA", inner_limit=1, inner_spelling="rma", spellings={4: "rma"})
        expected = _rows_with_averages(levels, _seeded_ema(levels, 2, exact=True), _seeded_ema(levels, 3, exact=True))
        order = _MODE_OUTER_ORDER
    _check_query(_select_mode(frame, probe.value), _schema(pl.Int128, legacy_mode[0]), expected, "streaming")
    assert probe.events == order
    assert (3 in probe.rma_comparisons) == (legacy_mode == "rma")


@pytest.mark.parametrize("value", [2**63, 2**64 - 1])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_high_adaptive_literal_uses_resolved_uint64(value: int, engine: str) -> None:
    frame = pl.LazyFrame({"p": [0, 1, 0, -1]})

    def output(volume: pl.Expr) -> pl.DataFrame:
        return frame.select(ti.aobv("p", volume, fast=2, slow=3, mamode="rma", talib=False)).collect(engine=engine)

    actual = output(pl.lit(value))
    typed = output(pl.lit(value, dtype=pl.UInt64))
    assert actual.schema == typed.schema
    assert actual.equals(typed)
    assert actual["OBV"].to_list() == [0, value, 0, -value]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("scalar_price", [False, True])
@pytest.mark.parametrize("volume_type", [pl.Int64, pl.UInt64])
def test_grouped_rma_broadcasts_one_scalar_operand(volume_type: pl.DataType, scalar_price: bool, engine: str) -> None:
    """Raw and private levels restart at each interleaved group boundary."""
    prices, volumes, groups = [3, 4, 2, 5, 6, 2], [2, 1, 7, 8, 9, 3], [4, 1, 4, 3, 1, 1]
    frame = _frame(prices, volumes, pl.Int64, volume_type).with_columns(g=pl.Series(groups)).lazy()
    price = pl.lit(11, dtype=pl.Int64) if scalar_price else pl.col("close")
    amount = pl.col("volume") if scalar_price else pl.lit(7, dtype=volume_type)
    result = frame.group_by("g", maintain_order=True).agg(_fields(price, amount)).collect(engine=engine)
    assert result["g"].to_list() == [4, 1, 3]
    for group, selected in result.partition_by("g", maintain_order=True, as_dict=True).items():
        indices = [i for i, g in enumerate(groups) if g == group[0]]
        closes = [11 if scalar_price else prices[i] for i in indices]
        sizes = [volumes[i] if scalar_price else 7 for i in indices]
        expected = _rows(
            _levels(closes, sizes), private=_levels(closes, sizes, unsigned_product=volume_type == pl.UInt64)
        )
        fields = selected.select(*NAMES).explode(*NAMES)
        assert fields.schema == _schema(pl.Int128)
        _check_rows(fields, expected)
