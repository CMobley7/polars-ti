"""Engine and physical dtype contracts for the documented Polars endpoints."""

import os
import subprocess
import sys
from hashlib import sha256

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.utils._polars import POLARS_21, POLARS_MAJOR_MINOR

ENGINES = ("in-memory", "auto", "streaming")


def _prices() -> pl.LazyFrame:
    frame = pl.LazyFrame(
        {
            "p": pl.Series([10, 8, 9, 15, 12, 16], dtype=pl.Int16),
            "low": pl.Series([3, 7, 15, 5, 10, 4], dtype=pl.Int8),
            "v": pl.Series([None] * 6, dtype=pl.Null),
            "unusable": [b"x"] * 6,
        }
    )
    return frame.with_columns(high=pl.when(pl.lit(False)).then(pl.col("unusable") * 1).otherwise(pl.col("p")))


def _native() -> dict[str, bool]:
    return {"talib": False} if Imports["talib"] else {}


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("computed_null", [True, False])
def test_native_sma_bbands_retains_typed_alternatives_and_engine_diagnostics(engine: str, computed_null: bool) -> None:
    frame = _prices()
    price = pl.col("v") / 2.0 if computed_null else pl.col("high")
    known = pl.col("v").cast(pl.Float64) / 2.0 if computed_null else pl.col("p")
    typed = known if computed_null else price.cast(pl.Int16)
    for projection in (
        lambda expr: ti.bbands(expr, length=2, **_native()),
        lambda expr: expr.rolling_mean(2),
        lambda expr: expr.rolling_std(2, ddof=0),
    ):
        reference = frame.select(projection(known).alias("result")).collect(engine="in-memory")
        assert_frame_equal(
            frame.select(projection(typed).alias("result")).collect(engine=engine), reference, check_exact=True
        )
        original = frame.select(projection(price).alias("result"))
        unresolved = frame.select(price).collect_schema().dtypes()[0] in (pl.Unknown, pl.Null)
        if POLARS_21 and engine != "in-memory" and unresolved:
            observed = "Float64" if computed_null else "Int16"
            with pytest.raises(
                pl.exceptions.SchemaError, match=f"type {observed} is incompatible with expected type Null"
            ):
                original.collect(engine=engine)
        else:
            assert_frame_equal(original.collect(engine=engine), reference, check_exact=True)

    bare = frame.select(price).collect(engine=engine)
    values = [None] * 6 if computed_null else [10, 8, 9, 15, 12, 16]
    assert bare.to_series().to_list() == values
    nulls = frame.select(ti.bbands("v", length=2, **_native()).alias("result")).collect(engine=engine)
    null_reference = frame.select(ti.bbands(pl.col("v").cast(pl.Float64), length=2, **_native()).alias("result"))
    assert_frame_equal(nulls, null_reference.collect(engine="in-memory"), check_exact=True)


@pytest.mark.parametrize("engine", ENGINES)
def test_native_sma_bbands_typed_float32_recovery_preserves_lower_band(engine: str) -> None:
    values = [1.13, 2.12, 3.25, 3.62, 6.17, 2.03]
    frame = pl.LazyFrame({"p": pl.Series(values, dtype=pl.Float32), "unusable": [b"x"] * len(values)})
    frame = frame.with_columns(high=pl.when(pl.lit(False)).then(pl.col("unusable") * 1).otherwise(pl.col("p")))
    assert frame.collect_schema()["high"] == pl.Unknown

    def lower(price: pl.Expr) -> pl.Expr:
        return ti.bbands(price, length=2, **_native()).struct.field("BBL_2_2.0")

    restored = frame.select(lower(pl.col("high").cast(pl.Float32))).collect(engine=engine)
    exact = frame.select(lower(pl.col("p"))).collect(engine="in-memory")
    assert_frame_equal(restored, exact, check_exact=True)
    generic = frame.select(lower(pl.col("high").cast(pl.Float64))).collect(engine=engine)
    assert restored[-1, 0] == -0.03999984264373779
    assert generic[-1, 0] == -0.040000081062316895


def _reduced_outputs(price: pl.Expr) -> tuple[pl.Expr, ...]:
    low = pl.col("low")
    smc = ti.smc(price, price, low, low, abr_length=2, vol_length=2, **_native())
    thermo = ti.thermo(price, low, length=2, **_native())
    return (price, smc, smc.struct.field("SMCbp_2_50_2_5"), thermo, thermo.struct.field("thermo"))


@pytest.mark.parametrize("engine", ENGINES)
def test_flat_reduced_unknown_prices_preserve_error_and_typed_publication(engine: str) -> None:
    frame = _prices()
    high = pl.col("high")
    original = _reduced_outputs(high.first())
    typed = _reduced_outputs(high.cast(pl.Int16).first())
    known = _reduced_outputs(pl.col("p").first())
    after_first = _reduced_outputs(high.first().cast(pl.Int16))
    materialized = frame.collect(engine="in-memory").lazy()
    materialized_outputs = _reduced_outputs(high.first())

    def query(expression: pl.Expr, inputs: pl.LazyFrame = frame) -> pl.LazyFrame:
        return inputs.select(expression.alias("result"))

    for index, (raw, before, reference, after, materialized_field) in enumerate(
        zip(original, typed, known, after_first, materialized_outputs, strict=True)
    ):
        historical = query(raw).collect(engine="in-memory")
        expected = query(reference).collect(engine=engine)
        restored = query(before).collect(engine=engine)
        assert_frame_equal(restored, expected, check_exact=True)
        assert_frame_equal(query(materialized_field, materialized).collect(engine=engine), expected, check_exact=True)
        assert_frame_equal(restored.cast(historical.schema), historical, check_exact=True)
        if index == 1:
            lower, upper = "SMCbi_2_50_2_5", "SMCti_2_50_2_5"
            assert [historical.unnest("result").schema[name] for name in (lower, upper)] == [pl.Int16] * 2
            assert [restored.unnest("result").schema[name] for name in (lower, upper)] == [pl.Int32] * 2
        if index == 4:
            assert historical.dtypes == [pl.Int16]
            assert restored.dtypes == [pl.UInt16]
        if engine == "streaming" or (engine == "auto" and POLARS_21):
            with pytest.raises(pl.exceptions.SchemaError, match="failed to materialize unknown type"):
                query(raw).collect(engine=engine)
            if POLARS_21:
                with pytest.raises(pl.exceptions.SchemaError, match="failed to materialize unknown type"):
                    query(after).collect(engine=engine)
        else:
            assert_frame_equal(query(raw).collect(engine=engine), historical, check_exact=True)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("offset", [0, -1, 1])
@pytest.mark.parametrize("unknown_high", [True, False])
def test_flat_mixed_width_thermo_retains_endpoint_carrier_and_streaming_boundary(
    engine: str, unknown_high: bool, offset: int
) -> None:
    _check_flat_mixed_width_thermo(engine, unknown_high, offset)


def _check_flat_mixed_width_thermo(
    engine: str, unknown_high: bool, offset: int, *, expected_workers: int | None = None
) -> None:
    frame = _prices()
    unknown, narrow = pl.col("high"), pl.col("low")
    high, low = (unknown, narrow) if unknown_high else (narrow, unknown)
    field = ti.thermo(high, low, length=2, offset=offset, **_native())
    full = frame.select(field.alias("result"))
    raw = frame.select(field.struct.field("thermo"))
    historical_full = full.collect(engine="in-memory")
    historical_raw = historical_full.unnest("result").select("thermo")
    values = [None, 4, 8, 10, 5, 6]
    shifted = [values[row - offset] if 0 <= row - offset < len(values) else None for row in range(len(values))]
    carrier = pl.Int16 if unknown_high or POLARS_MAJOR_MINOR == (1, 41) else pl.Int8
    assert historical_raw.schema["thermo"] == carrier
    assert historical_raw["thermo"].to_list() == shifted
    assert raw.collect_schema()["thermo"] == pl.Unknown
    assert full.collect_schema()["result"].fields[0] == pl.Field("thermo", pl.Unknown)
    if POLARS_21 and engine != "in-memory":

        def gather(source: pl.Expr, periods: int) -> pl.Expr:
            return source.gather(pl.int_range(source.len(), dtype=pl.Int64).shift(periods))

        # Reproduce the Polars movement selection with no indicator expressions.
        high_lag = gather(high, 1) if unknown_high else high.shift(1)
        low_lag = low.shift(1) if unknown_high else gather(low, 1)
        high_move, low_move = (high - high_lag).abs(), (low_lag - low).abs()
        if unknown_high:
            # An independent positional gather materializes the comparator with its
            # input extent while retaining the endpoint's partition boundary.
            high_move = gather(high_move, 0)
        movement = pl.when(high_move < low_move).then(low_move).otherwise(high_move)
        control = frame.select((gather(movement, offset) if offset else movement).alias("thermo"))
        assert control.collect_schema() == raw.collect_schema()
        mismatch = "type Int8 is incompatible with expected type Int16"
        try:
            expected = control.collect(engine=engine)
        except pl.exceptions.PanicException as exc:
            assert mismatch in str(exc)
            assert expected_workers != 4
            for query in (full, raw):
                with pytest.raises(pl.exceptions.PanicException, match=mismatch):
                    query.collect(engine=engine)
        else:
            if expected_workers == 2:
                assert not unknown_high and expected.schema["thermo"] == pl.Int8
            if unknown_high:
                assert expected.schema["thermo"] == pl.Int16
            elif expected.schema["thermo"] == pl.Int8:
                assert_frame_equal(expected, historical_raw, check_exact=True)
            else:
                assert expected.schema["thermo"] == pl.Int16
            assert expected["thermo"].to_list() == shifted
            assert_frame_equal(raw.collect(engine=engine), expected, check_exact=True)
            published = historical_full.unnest("result").with_columns(pl.col("thermo").cast(expected.schema["thermo"]))
            assert_frame_equal(full.collect(engine=engine).unnest("result"), published, check_exact=True)
    elif engine == "streaming":
        for query in (full, raw):
            with pytest.raises(pl.exceptions.PanicException, match="constructing a Series with data type Unknown"):
                query.collect(engine=engine)
    else:
        assert_frame_equal(full.collect(engine=engine), historical_full, check_exact=True)
        assert_frame_equal(raw.collect(engine=engine), historical_raw, check_exact=True)


@pytest.mark.skipif(not POLARS_21, reason="Polars 2.1 streaming partition witness")
@pytest.mark.parametrize("workers", [2, 4, None])
def test_flat_mixed_width_thermo_in_fresh_worker_pools(workers: int | None) -> None:
    env = os.environ.copy()
    if workers is None:
        env.pop("POLARS_MAX_THREADS", None)
    else:
        env["POLARS_MAX_THREADS"] = str(workers)
    program = """
import runpy
import sys
from itertools import product
import polars as pl

check = runpy.run_path(sys.argv[1])["_check_flat_mixed_width_thermo"]
workers = int(sys.argv[2]) if sys.argv[2] else None
if workers is not None:
    assert pl.thread_pool_size() == workers
for engine, unknown_high, offset in product(("auto", "streaming"), (True, False), (-1, 0, 1)):
    check(engine, unknown_high, offset, expected_workers=workers)
"""
    subprocess.run([sys.executable, "-c", program, __file__, str(workers or "")], env=env, check=True)


def test_unknown_high_thermo_preserves_four_worker_streaming() -> None:
    program = """
import runpy
import sys
import polars as pl
from polars.testing import assert_frame_equal
import polars_ti as ti
frame = runpy.run_path(sys.argv[1])["_prices"]()
assert pl.thread_pool_size() == 4
for offset in (-1, 0, 1):
    field = ti.thermo("high", "low", length=2, offset=offset, talib=False)
    q = frame.select(field.alias("result"))
    ctrl = q.collect(engine="in-memory").unnest("result")
    raw = [None, 4, 8, 10, 5, 6]
    assert ctrl["thermo"].dtype == pl.Int16
    assert ctrl["thermo"].to_list() == [raw[i-offset] if 0<=i-offset<len(raw) else None for i in range(len(raw))]
    assert q.collect_schema()["result"].fields[0] == pl.Field("thermo", pl.Unknown)
    for engine in ("auto", "streaming"):
        assert_frame_equal(q.collect(engine=engine).unnest("result"), ctrl, check_exact=True)
        assert_frame_equal(frame.select(field.struct.field("thermo")).collect(engine=engine), ctrl.select("thermo"), check_exact=True)
"""
    subprocess.run([sys.executable, "-c", program, __file__], env={**os.environ, "POLARS_MAX_THREADS": "4"}, check=True)


@pytest.mark.parametrize("unknown", [False, True])
@pytest.mark.parametrize("terminal", ["schema", "in-memory", "streaming"])
def test_thermo_preserves_caller_dtype_traversal(unknown: bool, terminal: str) -> None:
    """Resolve each caller input in the historical order, including late rejection boundaries."""
    events: list[str] = []
    limit, digest = (
        (364, "8cf77c47263471b549273b2b7816e893f0c9554925bcf59ffa68314ca1d2a333")
        if unknown
        else (2044, "34e7347867cbfbf3ad8cb8bb6e3c5b3c1a31dfac2e9c4d79627656a5730f96d8")
    )

    def high(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        assert dtype == (pl.Unknown if unknown else pl.Int16)
        events.append("H")
        if len(events) > limit:
            raise ValueError("unexpected high resolution")
        return expr

    def low(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
        assert dtype == pl.Int8
        events.append("L")
        if len(events) > limit:
            raise ValueError("unexpected low resolution")
        return expr

    name = "high" if unknown else "p"
    query = _prices().select(
        ti.thermo(pl.col(name).pipe_with_dtype(high), pl.col("low").pipe_with_dtype(low), length=2, talib=False)
    )
    base = _prices().select(ti.thermo(name, "low", length=2, talib=False))
    if terminal == "schema":
        assert query.collect_schema() == base.collect_schema()
    else:
        try:
            expected = base.collect(engine=terminal)
        except pl.exceptions.PanicException as error:
            with pytest.raises(pl.exceptions.PanicException) as observed:
                query.collect(engine=terminal)
            assert str(observed.value).splitlines()[0] == str(error).splitlines()[0]
        else:
            assert_frame_equal(query.collect(engine=terminal), expected)
    assert len(events) == limit
    assert sha256("".join(events).encode()).hexdigest() == digest
