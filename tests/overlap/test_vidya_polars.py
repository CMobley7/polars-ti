# -*- coding: utf-8 -*-
"""Unit tests for polars_ti/overlap/vidya.py Polars implementation."""

from decimal import Decimal
from enum import IntEnum

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.maps import Imports
from polars_ti.overlap.vidya import nb_vidya, vidya


class TestPlVidya:
    """Tests for pl_vidya - Variable Index Dynamic Average."""

    @pytest.fixture
    def sample_data(self):
        """Generate sample data for testing."""
        np.random.seed(42)
        close = 100 + np.random.randn(200).cumsum()
        return {
            "pd_series": close,
            "pl_df": pl.DataFrame({"close": close}),
        }

    def test_returns_expression(self):
        """Returns a Polars expression."""
        result = vidya("close", length=14)
        assert isinstance(result, pl.Expr)

    def test_output_has_correct_alias(self, sample_data):
        """Output column has correct alias."""
        result = sample_data["pl_df"].select(vidya("close", length=14))
        assert result.columns[0] == "VIDYA_14"

    def test_with_null_values(self):
        """Handles null values gracefully."""
        df = pl.DataFrame({"close": [None] + [100.0] * 49})
        result = df.select(vidya("close", length=14))
        assert result.height == 50

    def test_with_zeros(self):
        """Handles zero values."""
        df = pl.DataFrame({"close": [0.0] * 5 + [100.0] * 45})
        result = df.select(vidya("close", length=14))
        assert result.height == 50

    def test_lazy_execution(self, sample_data):
        """Works with LazyFrame."""
        lazy_df = sample_data["pl_df"].lazy()
        result = lazy_df.select(vidya("close", length=14)).collect()
        assert "VIDYA_14" in result.columns

    @staticmethod
    def _classic_vidya(close: np.ndarray, length: int = 14, drift: int = 1) -> np.ndarray:
        """Independent reproduction of pandas-ta-classic's vidya (commit 1474768).

        Inlined CMO (rolling pos/neg sums, NOT scaled by 100, no TA-Lib), SMA
        seed at index length-1, then the convex-combination recurrence."""
        n = close.size
        mom = np.concatenate([np.full(drift, np.nan), close[drift:] - close[:-drift]])
        pos = np.clip(mom, 0, None)
        neg = np.abs(np.clip(mom, None, 0))
        pos_sum = pl.Series(pos).rolling_sum(window_size=length, min_samples=length).to_numpy()
        neg_sum = pl.Series(neg).rolling_sum(window_size=length, min_samples=length).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            cmo = (pos_sum - neg_sum) / (pos_sum + neg_sum)
        abs_cmo = np.abs(cmo)
        alpha = 2.0 / (length + 1)
        out = np.full(n, np.nan)
        out[length - 1] = close[:length].mean()
        for i in range(length, n):
            out[i] = alpha * abs_cmo[i] * close[i] + out[i - 1] * (1 - alpha * abs_cmo[i])
        return out

    def test_native_matches_classic_fork(self):
        """classic 1474768: SMA-seeded VIDYA. There is no TA-Lib VIDYA, so the
        native (talib=False) output is validated against the classic fork's
        formula (inlined native CMO). The old zero-seed produced a materially
        wrong transient; the SMA seed matches the classic reference."""
        df = pl.read_csv("data/SPY_D.csv", try_parse_dates=True).head(1500)
        close = df["close"].to_numpy().astype(float)
        ref = self._classic_vidya(close, length=14, drift=1)
        got = df.select(vidya("close", length=14, drift=1, talib=False)).to_series().to_numpy()
        # Seed lands at index length-1 (13).
        assert not np.isnan(got[13])
        assert np.all(np.isnan(got[:13]))
        mask = ~np.isnan(ref) & ~np.isnan(got)
        assert mask.sum() > 1000
        assert np.max(np.abs(ref[mask] - got[mask])) < 1e-9


@pytest.mark.parametrize("requested", [False, True])
def test_drifted_vidya_public_routes(requested):
    """The seed follows the drifted CMO geometry on all public paths."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    name = "VIDYA_2"
    arguments = {"length": 2, "drift": 2, "talib": requested}
    study = ti.Study(name="drifted VIDYA", ti=[dict(kind="vidya", length=2, drift=2)])
    outputs = (
        frame.select(ti.vidya("close", **arguments))[name],
        frame.lazy().select(ti.vidya((pl.col("close") * 2 / 2).alias("price"), **arguments)).collect()[name],
        frame.select(ti.ma("vidya", "close", **arguments))[name],
        frame.ti.vidya(**arguments)[name],
        frame.ti.study(study, talib=requested, errors="raise")[name],
    )
    for output in outputs:
        assert output.name == name and output.dtype == pl.Float64 and output.null_count() == 0
        assert output.is_nan().to_list() == [True, True, False, False]
        np.testing.assert_allclose(output[2:].to_numpy(), [12, 44 / 3])


@pytest.mark.parametrize(
    "closes, drift, expected",
    [
        ([10, 11, 13], 2, [np.nan, np.nan, 12]),
        ([10, 11], 2, [np.nan, np.nan]),
        ([10, 11, 13, 16], 8, [np.nan] * 4),
        ([10] * 6, 4, [np.nan] * 4 + [10, 10]),
        ([10, None, 13, 16, 19], 2, [np.nan] * 5),
        ([10, 11, 13, 16, None, 21], 2, [np.nan, np.nan, 12, 44 / 3, np.nan, np.nan]),
    ],
    ids=["seed-only", "short-by-one", "long-drift", "flat", "seed-gap", "later-gap"],
)
def test_drifted_vidya_seed_boundaries(closes, drift, expected):
    """Missing seed inputs and later gaps preserve the local recurrence."""
    frame = pl.DataFrame({"close": closes}, schema={"close": pl.Float64})
    output = frame.select(ti.vidya("close", length=2, drift=drift, talib=False)).to_series()
    assert output.null_count() == 0
    np.testing.assert_allclose(output.to_numpy(), expected)


def test_drifted_vidya_mixed_sign_cmo():
    """The first update uses fractional absolute CMO from both momentum signs."""
    closes = [10.0, 14.0, 13.0, 12.0, 17.0, 11.0, 16.0]
    length, drift = 2, 2
    seed_index = length + drift - 2
    expected = [np.nan] * seed_index + [sum(closes[seed_index - length + 1 : seed_index + 1]) / length]
    for row in range(seed_index + 1, len(closes)):
        moves = [closes[index] - closes[index - drift] for index in range(row - length + 1, row + 1)]
        magnitude = sum(map(abs, moves))
        weight = 2 / (length + 1) * abs(sum(moves)) / magnitude if magnitude else 0
        expected.append(weight * closes[row] + (1 - weight) * expected[-1])
    assert 0 < abs((closes[2] - closes[0]) + (closes[3] - closes[1])) < 5
    result = pl.DataFrame({"close": closes}).select(ti.vidya("close", length=length, drift=drift, talib=True))
    np.testing.assert_allclose(result.to_series().to_numpy(), expected)


def test_drifted_vidya_restores_prefix_before_offset():
    """The shifted Float64 result distinguishes null padding from NaN warmup."""
    frame = pl.DataFrame({"close": [None, np.nan, 10.0, 11.0, 13.0, 16.0, 18.0]})
    output = frame.select(ti.vidya("close", length=2, drift=2, offset=1)).to_series()
    assert output.is_null().to_list() == [True, False, False, False, False, False, False]
    assert output.is_nan().to_list() == [None, True, True, True, True, False, False]
    np.testing.assert_allclose(output[5:].to_numpy(), [12, 44 / 3])


def test_drifted_vidya_narrow_numpy_counts():
    """A valid seed index can exceed the range of both input count dtypes."""
    frame = pl.DataFrame({"close": np.arange(1, 163, dtype=np.float64)})
    output = frame.select(ti.vidya("close", length=np.int8(100), drift=np.int8(60), talib=False)).to_series()
    assert output.name == "VIDYA_100" and output.null_count() == 0
    assert (~output.is_nan()).arg_true().to_list() == [158, 159, 160, 161]
    assert output[158] == 109.5
    assert output[159] == pytest.approx(110.5)


@pytest.mark.parametrize(
    "drift, expected",
    [
        (0, [np.nan, 10.5, 10.5, 10.5]),
        (-1, [np.nan, 10.5, 73 / 6, 73 / 6]),
        (1, [np.nan, 10.5, 73 / 6, 265 / 18]),
    ],
)
def test_vidya_nonpositive_and_unit_drift(drift, expected):
    """Earlier seed placement remains valid for the existing drift-one and nonpositive routes."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    output = frame.select(ti.vidya("close", length=2, drift=drift, talib=False)).to_series()
    np.testing.assert_allclose(output.to_numpy(), expected)


def test_vidya_kernel_four_arguments_and_ott_default():
    """The original kernel signature and OTT's default VIDYA center agree."""
    closes = np.array([10.0, 11.0, 13.0, 16.0])
    expected = [np.nan, 10.5, 73 / 6, 265 / 18]
    np.testing.assert_allclose(nb_vidya(closes, np.ones(4), 2 / 3, 2), expected)
    frame = pl.DataFrame({"close": closes})
    output = frame.select(ti.ott("close", length=2, talib=False)).unnest("OTT_2_2.4")
    np.testing.assert_allclose(output["OTTSL_2_2.4"].to_numpy(), expected)


class _Drift(IntEnum):
    UNIT = 1
    TWO = 2


_UNIT = [np.nan, 10.5, 73 / 6, 265 / 18]
_TWO = [np.nan, np.nan, 12.0, 44 / 3]


@pytest.mark.parametrize(
    "drift, rows, expected",
    [
        pytest.param(1.5, 2, _UNIT, id="fractional-unit-seed-only"),
        pytest.param(1.5, 4, _UNIT, id="fractional-unit-full"),
        pytest.param(np.float32(1.5), 2, _UNIT, id="float32-unit-seed-only"),
        pytest.param(pl.lit(1), 2, _UNIT, id="literal-unit"),
        pytest.param(np.float16(1), 4, _UNIT, id="float16-unit"),
        pytest.param(Decimal(1), 4, _UNIT, id="decimal-unit"),
        pytest.param(_Drift.UNIT, 4, _UNIT, id="enum-unit"),
        pytest.param(True, 4, _UNIT, id="boolean-unit"),
        pytest.param(2.5, 3, _TWO, id="fractional-two-seed-only"),
        pytest.param(2.5, 4, _TWO, id="fractional-two-full"),
        pytest.param(np.float16(2), 4, _TWO, id="float16-two"),
        pytest.param(Decimal("2.5"), 3, _TWO, id="decimal-two-seed-only"),
        pytest.param(pl.lit(2), 4, _TWO, id="literal-two"),
        pytest.param(pl.lit(1) + 1, 4, _TWO, id="computed-literal-two"),
        pytest.param(pl.col("").count() - 2, 4, _TWO, id="computed-batch-lag"),
        pytest.param(np.timedelta64(2, "ns"), 4, _TWO, id="duration-two"),
        pytest.param(_Drift.TWO, 4, _TWO, id="enum-two"),
        pytest.param(-1.5, 4, [np.nan, 10.5, 73 / 6, 73 / 6], id="fractional-negative"),
        pytest.param(0.5, 4, [np.nan, 10.5, 10.5, 10.5], id="fractional-zero"),
        pytest.param(False, 4, [np.nan, 10.5, 10.5, 10.5], id="boolean-zero"),
    ],
)
def test_vidya_seed_uses_native_effective_lag(drift, rows, expected):
    """Polars' native scalar lag determines both CMO and seed geometry."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0][:rows]})
    output = frame.select(ti.vidya("close", length=2, drift=drift, talib=False)).to_series()
    assert output.name == "VIDYA_2" and output.dtype == pl.Float64 and output.null_count() == 0
    np.testing.assert_allclose(output.to_numpy(), expected[:rows])


@pytest.mark.parametrize("lag", [np.float16(1), Decimal(1), True, _Drift.UNIT], ids=["half", "decimal", "bool", "enum"])
def test_vidya_effective_unit_keeps_its_backend(lag, monkeypatch):
    """Unit-like inputs still reach the real binding when it is requested and available."""
    calls = []
    if Imports["talib"]:
        import talib

        c_vidya = talib.VIDYA

        def recorded(prices, timeperiod, cmoperiod):
            calls.append((timeperiod, cmoperiod))
            return c_vidya(prices, timeperiod=timeperiod, cmoperiod=cmoperiod)

        monkeypatch.setattr(talib, "VIDYA", recorded)

    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    native = frame.select(ti.vidya("close", length=2, drift=lag, talib=False)).to_series()
    np.testing.assert_allclose(native.to_numpy(), _UNIT)
    assert calls == []
    result = frame.select(ti.vidya("close", length=2, drift=lag, talib=True)).to_series()
    # TA-Lib starts from the first price and follows each rise with weight 2/3.
    expected = [np.nan, np.nan, 110 / 9, 398 / 27] if Imports["talib"] else _UNIT
    np.testing.assert_allclose(result.to_numpy(), expected)
    assert calls == ([(2, 2)] if Imports["talib"] else [])


def test_vidya_expr_lag_keeps_requested_backend_phase():
    """The original C eligibility check still owns Expr truth-value rejection."""
    frame = pl.DataFrame({"close": [10.0, 11.0]})
    expression = ti.vidya("close", length=2, drift=pl.lit(1), talib=True)
    if Imports["talib"]:
        with pytest.raises(TypeError, match="truth value of an Expr is ambiguous"):
            frame.select(expression)
    else:
        np.testing.assert_allclose(frame.select(expression).to_series().to_numpy(), _UNIT[:2])


@pytest.mark.parametrize(
    "lag, error, message",
    [
        pytest.param(np.array(2), pl.exceptions.ShapeError, "'n' must be a scalar value", id="array"),
        pytest.param(pl.col(""), pl.exceptions.ShapeError, "'n' must be a scalar value", id="column"),
        pytest.param(
            np.uint64(2**64 - 1), pl.exceptions.InvalidOperationError, "to `i64` failed", id="uint64-overflow"
        ),
        pytest.param(None, pl.exceptions.ComputeError, "'n' can not be None for diff", id="null"),
        pytest.param(pl.col("^missing.*$").first(), IndexError, "index 0 is out of bounds", id="empty-regex"),
        pytest.param(pl.all().exclude("").first(), IndexError, "index 0 is out of bounds", id="empty-exclusion"),
        pytest.param(
            pl.struct(a=pl.lit(2), b=pl.lit(3)).struct.unnest(),
            pl.exceptions.DuplicateError,
            "duplicate output name",
            id="multiple-lag-columns",
        ),
        pytest.param(
            pl.struct(a=pl.lit(2), b=pl.lit("2").cast(pl.Categorical)).struct.unnest(),
            pl.exceptions.DuplicateError,
            "duplicate output name",
            id="multiple-mixed-lag-columns",
        ),
        pytest.param(
            pl.Series(["2"], dtype=pl.Categorical),
            pl.exceptions.ShapeError,
            "'n' must be a scalar value",
            id="categorical-series",
        ),
    ],
)
def test_vidya_native_lag_preserves_polars_evaluation_errors(lag, error, message):
    """Keep Polars as the owner of invalid lag values and scalar cardinality."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    expression = ti.vidya("close", length=2, drift=lag, talib=False)
    assert isinstance(expression, pl.Expr)
    with pytest.raises(error, match=message):
        frame.select(expression)


@pytest.mark.parametrize(
    "lag",
    [
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="positive-infinity"),
        pytest.param(float("-inf"), id="negative-infinity"),
        pytest.param(1e30, id="out-of-range-float"),
        pytest.param(pl.lit(2**64 + 2), id="out-of-range-integer-literal"),
        pytest.param(pl.lit(2**63 - 1) + 1, id="out-of-range-integer-expression"),
    ],
)
def test_vidya_native_lag_rejects_invalid_dynamic_numeric_casts(lag):
    """Effective lag resolution keeps Polars' strict integer conversion."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    expression = ti.vidya("close", length=2, drift=lag, talib=False)
    with pytest.raises(pl.exceptions.InvalidOperationError, match="to `i64` failed"):
        frame.lazy().select(expression).collect()


def test_vidya_default_backend_rejects_nan_lag():
    """The default route rejects NaN even when the C binding is installed."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    expression = ti.vidya("close", length=2, drift=float("nan"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="to `i64` failed"):
        frame.select(expression)


@pytest.mark.parametrize(
    "category",
    [
        pytest.param(pl.col("").first().cast(pl.String).cast(pl.Categorical), id="computed"),
        pytest.param(pl.lit("2").cast(pl.Categorical), id="literal"),
    ],
)
def test_vidya_rejects_expanded_lag_before_invalid_cast(category: pl.Expr) -> None:
    """Native diff planning rejects a multi-column lag before either field is evaluated."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    lag = pl.struct(a=category.cast(pl.Int64), b=category).struct.unnest()
    expression = ti.vidya("close", length=2, drift=lag, talib=False)
    assert isinstance(expression, pl.Expr)
    query = frame.lazy().select(expression)
    assert query.collect_schema() == {"VIDYA_2": pl.Float64}
    with pytest.raises(pl.exceptions.DuplicateError, match="duplicate output name ''") as failure:
        query.collect()
    assert failure.value.__cause__ is None


def test_vidya_rejects_expanded_lag_without_invoking_typed_callback() -> None:
    """A typed callback in an invalid projection never receives a batch."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    calls: list[int] = []

    def raising_lag(batch: pl.Series) -> int:
        """Record any unexpected evaluation before raising."""
        calls.append(len(batch))
        raise RuntimeError(f"lag callback invoked for {len(batch)} prices")

    category = pl.col("").first().cast(pl.String).cast(pl.Categorical)
    callback = pl.col("").map_batches(raising_lag, return_dtype=pl.Int64, returns_scalar=True)
    lag = pl.struct(a=category, b=callback).struct.unnest()
    expression = ti.vidya("close", length=2, drift=lag, talib=False)
    assert isinstance(expression, pl.Expr)
    query = frame.lazy().select(expression)
    assert query.collect_schema() == {"VIDYA_2": pl.Float64}
    assert calls == []
    with pytest.raises(pl.exceptions.DuplicateError, match="duplicate output name ''") as failure:
        query.collect()
    assert calls == []
    assert failure.value.__cause__ is None


@pytest.mark.parametrize("values", [pytest.param([2, 3], id="multiple"), pytest.param([], id="empty")])
def test_vidya_rejects_non_unit_scalar_callback_result_without_retry(values: list[int]) -> None:
    """Check the resolved cardinality before casting without rerunning the callback."""
    frame = pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0]})
    calls: list[int] = []

    def non_unit_lag(batch: pl.Series) -> pl.Series:
        """Reject any retry after returning a malformed scalar result."""
        calls.append(len(batch))
        if len(calls) != 1:
            raise ValueError("invalid lag callback was invoked again")
        return pl.Series(values, dtype=pl.Int64)

    lag = pl.col("").map_batches(non_unit_lag, return_dtype=pl.Int64, returns_scalar=True)
    expression = ti.vidya("close", length=2, drift=lag, talib=False)
    with pytest.raises(pl.exceptions.ComputeError, match=r"n must be a single value\.") as failure:
        frame.select(expression)
    assert calls == [4]
    assert failure.value.__cause__ is None
