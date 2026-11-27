"""Native MIDPOINT flag oracles for the dependency upgrade."""

from importlib import import_module
from itertools import product
from math import inf, nan

import polars as pl
import pytest

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils._movement import direction
from polars_ti.utils._polars import POLARS_2, POLARS_21
from tests.test_integer_volume_accumulators import _legacy_obv

ENGINES = ("in-memory", "auto", "streaming")


def flags_from_averages(
    fast: pl.Series, slow: pl.Series, period: int, offset: int = 0
) -> list[tuple[int | None, int | None]]:
    """Calculate historical flag values with Python IEEE comparisons."""
    differences: list[list[float | None]] = []
    for average in (fast, slow):
        values = average.to_list()
        deltas = [
            value - prior if value is not None and prior is not None else None
            for row, value in enumerate(values)
            for prior in [values[row - period] if 0 <= row - period < len(values) else None]
        ]
        differences.append(pl.Series(deltas, dtype=average.dtype).to_list())
    unshifted = [
        (int(rising), int(falling))
        for fast_delta, slow_delta in zip(*differences, strict=True)
        for active in [slow_delta is not None and abs(slow_delta) > 0]
        for rising, falling in [
            (active and fast_delta is not None and fast_delta > 0, active and fast_delta is not None and fast_delta < 0)
        ]
    ]
    return [
        unshifted[row - offset] if 0 <= row - offset < len(unshifted) else (None, None) for row in range(len(unshifted))
    ]


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 native MIDPOINT flag projection")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_aobv_midpoint_flags_obey_ieee_deltas_with_public_shift(
    monkeypatch: pytest.MonkeyPatch, engine: str, dtype: type[pl.DataType]
) -> None:
    tiny = 2.0 ** (-149 if dtype == pl.Float32 else -1074)
    values = [None, nan, -inf, -5.0, -tiny, -0.0, 0.0, tiny, 5.0, inf]
    fast, slow = zip(*product(values, repeat=2), strict=True)
    # One zero anchor before each pair produces explicit signed deltas.
    # The opposite signs and nonfinite differences also exercise the next rows.
    fast = pl.Series("fast", [value for sample in fast for value in (0.0, sample)], dtype=dtype)
    slow = pl.Series("slow", [value for sample in slow for value in (0.0, sample)], dtype=dtype)
    frame = pl.DataFrame([fast, slow]).with_columns(c=pl.lit(1), v=pl.lit(2)).lazy()

    def fixed_ma(_mode: str, _source: pl.Expr, length: int, **_options: bool) -> pl.Expr:
        return pl.col("fast" if length == 2 else "slow")

    monkeypatch.setattr(import_module("polars_ti.ma"), "ma", fixed_ma)
    fields = ti.aobv("c", "v", fast=2, slow=3, run_length=1, offset=-1, mamode="midpoint", talib=False)
    expected = flags_from_averages(fast, slow, 1, -1)
    assert (1, 0) in expected and (0, 1) in expected
    for field, column in zip(fields[-2:], zip(*expected, strict=True), strict=True):
        actual = frame.select(field).collect(engine=engine).to_series()
        assert actual.dtype == pl.Int64
        assert actual.to_list() == list(column)


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 native MIDPOINT flag projection")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64, pl.UInt128])
@pytest.mark.parametrize("layout", ["flat", "broadcast", "grouped"])
def test_aobv_midpoint_flags_follow_emitted_averages(engine: str, dtype: type[pl.DataType], layout: str) -> None:
    close = [1, 3, 2, 8, 1, 19, 3, 2, None, 1, 2, 7] * 2
    volume = [1, 2, 5, 3, 7, 8, 0, 2, 7, 3, 1, 8] * 2
    if dtype == pl.UInt128:
        # Exercise the signed midpoint carrier and unsigned levels above it.
        volume = [value * (2**124 + 1) for value in volume]
    frame = pl.LazyFrame({"c": close, "v": pl.Series(volume, dtype=dtype), "g": [0] * 12 + [1] * 12})
    fields = ti.aobv("c", "v", fast=2, slow=3, run_length=1, mamode="midpoint", talib=False)
    column_names = [field.meta.output_name() for field in fields]
    if layout == "grouped":
        query = frame.group_by("g", maintain_order=True).agg(fields)
        if dtype == pl.UInt128:
            legacy = _legacy_obv(pl.col("c"), pl.col("v"))
            try:
                frame.group_by("g", maintain_order=True).agg(legacy).collect(engine=engine)
            except pl.exceptions.PanicException as exc:
                assert "Expected list[i64], got u128" in str(exc)
                with pytest.raises(pl.exceptions.PanicException, match=r"Expected list\[i64\], got u128"):
                    query.collect(engine=engine)
                return
        result = query.collect(engine=engine)
        chunks = [group.select(column_names).explode(column_names) for group in result.iter_slices(1)]
    elif layout == "broadcast":
        chunks = [frame.with_columns(fields).select(column_names).collect(engine=engine)]
    else:
        chunks = [frame.select(fields).collect(engine=engine)]
    for group_index, chunk in enumerate(chunks):
        if dtype == pl.UInt128 and layout == "grouped":
            start = group_index * 12
            prices = close[start : start + 12]
            amounts = volume[start : start + 12]
            total = 0
            levels: list[int | None] = [total]
            for prior, price, amount in zip(prices, prices[1:], amounts[1:]):
                if prior is not None and price is not None and price < prior:
                    levels.append(None)
                    continue
                if prior is not None and price is not None and price > prior:
                    total = (total + amount) % (2**128)
                levels.append(total)
            assert chunk[column_names[0]].dtype == pl.UInt128
            assert chunk[column_names[0]].to_list() == levels
            flat = frame.filter(pl.col("g") == group_index).select(fields).collect(engine="in-memory")
            assert chunk.schema == flat.schema and chunk.equals(flat)
        assert chunk.select(column_names[-2:]).rows() == flags_from_averages(
            chunk[column_names[3]], chunk[column_names[4]], 1
        )
    if dtype != pl.UInt128:
        combined = pl.concat(chunks).select(column_names[-2:]).rows()
        assert (1, 0) in combined and (0, 1) in combined


@pytest.mark.skipif(POLARS_2, reason="Polars 1.x native MIDPOINT flag dispatch")
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("offset", [-1, 1])
@pytest.mark.parametrize("grouped", [False, True])
def test_aobv_historical_midpoint_flag_results(
    monkeypatch: pytest.MonkeyPatch, engine: str, offset: int, grouped: bool
) -> None:
    calls: list[tuple[bool, bool]] = []

    def record_direction(
        price: pl.Expr,
        length: int,
        strict: bool,
        drift: int,
        factor: float | None,
        *,
        rising: bool,
        guarded_diff: bool = True,
    ) -> pl.Expr:
        calls.append((rising, guarded_diff))
        return direction(price, length, strict, drift, factor, rising=rising, guarded_diff=guarded_diff)

    monkeypatch.setattr(import_module("polars_ti.volume.aobv"), "direction", record_direction)
    prices = [1, 3, 2, 8, 1, 19, 3, 2, None, 1, 2, 7]
    volumes = [1, 2, 5, 3, 7, 8, 0, 2, 7, 3, 1, 8]
    frame = pl.LazyFrame({"c": prices * 2, "v": volumes + volumes[::-1], "g": [0] * 12 + [1] * 12})
    options = {"talib": False} if Imports["talib"] else {}
    params = {"fast": 2, "slow": 3, "run_length": 1, **options}
    unshifted = ti.aobv("c", "v", mamode="midpoint", **params)
    shifted = ti.aobv("c", "v", mamode="midpoint", offset=offset, **params)
    expressions = [*unshifted[3:5], *shifted[-2:]]
    fields = [expression.meta.output_name() for expression in expressions]
    if grouped:
        result = frame.group_by("g", maintain_order=True).agg(expressions).collect(engine=engine)
        chunks = [pl.DataFrame([group[name][0].alias(name) for name in fields]) for group in result.iter_slices(1)]
    else:
        chunks = [frame.select(expressions).collect(engine=engine)]
    for chunk in chunks:
        assert chunk.select(fields[-2:]).dtypes == [pl.Int64, pl.Int64]
        assert chunk.select(fields[-2:]).rows() == flags_from_averages(chunk[fields[0]], chunk[fields[1]], 1, offset)
    assert calls == [(rising, False) for rising in (True, False, True, False, True, False) * 2]


@pytest.mark.skipif(POLARS_2, reason="Polars 1.x native MIDPOINT validation")
def test_aobv_historical_midpoint_validates_rolling_before_offset() -> None:
    options = {"talib": False} if Imports["talib"] else {}
    invalid_offset = pl.lit(1)
    with pytest.raises(OverflowError, match="can't convert negative int to unsigned"):
        ti.aobv("c", "v", mamode="midpoint", min_lookback=-1, offset=invalid_offset, **options)
    with pytest.raises(TypeError, match="truth value of an Expr is ambiguous"):
        ti.aobv("c", "v", mamode="midpoint", min_lookback=1, offset=invalid_offset, **options)
