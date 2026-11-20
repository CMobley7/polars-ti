"""Closed integer-price audit for default AllStudy settings and actual backends."""

import re
import warnings
from fractions import Fraction

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polars_ti as ti
from polars_ti.maps import Imports
from tests.test_indicator_price_consumers import PRICE_PATTERN, _frame

type Leaf = tuple[str, str | None]

# Exact residual counts for the reviewed four-indicator delivery.
FINITE_RESIDUALS: dict[Leaf, int] = {
    ("DRAWDOWN", "DD"): 49,
    ("SMC_14_50_20_5", "SMCbi_14_50_20_5"): 99,
    ("SMC_14_50_20_5", "SMCbp_14_50_20_5"): 300,
    ("SMC_14_50_20_5", "SMChv_14_50_20_5"): 253,
    ("SMC_14_50_20_5", "SMCtf_14_50_20_5"): 48,
    ("SMC_14_50_20_5", "SMCti_14_50_20_5"): 101,
    ("SMC_14_50_20_5", "SMCtp_14_50_20_5"): 300,
    ("THERMO_20_2_0.5", "thermo"): 100,
    ("THERMO_20_2_0.5", "thermo_long"): 46,
    ("THERMO_20_2_0.5", "thermo_ma"): 280,
    ("TSV_18_10", None): 282,
    ("TSVs_18_10", None): 273,
}

TSV_FIELDS = ("TSV_18_10", "TSVs_18_10", "TSVr_18_10")
EXPECTED_NAN_MASKS: dict[Leaf, tuple[int, int]] = {("TSVr_18_10", None): (0, 273)}
EXPECTED_DTYPE_PAIRS: dict[Leaf, tuple[pl.DataType, pl.DataType]] = {
    ("DC_20_20", "DCL_20_20"): (pl.Int8, pl.Float64),
    ("DC_20_20", "DCU_20_20"): (pl.Int8, pl.Float64),
    ("DRAWDOWN", "DD"): (pl.Int8, pl.Float64),
    ("ICHIMOKU_9_26_52", "ICS_26"): (pl.Int8, pl.Float64),
    ("PVOL", None): (pl.Int128, pl.Float64),
    ("SMC_14_50_20_5", "SMCbi_14_50_20_5"): (pl.Int8, pl.Float64),
    ("SMC_14_50_20_5", "SMCti_14_50_20_5"): (pl.Int8, pl.Float64),
    ("THERMO_20_2_0.5", "thermo"): (pl.Int8, pl.Float64),
    ("TSV_18_10", None): (pl.Int64, pl.Float64),
}
MISSING_SPECS = ("beta", "correl", "long_run", "mavp", "short_run", "tsignals", "xsignals")


def _leaves(frame: pl.DataFrame, source_names: set[str]) -> dict[Leaf, pl.Series]:
    return {
        identity: leaf
        for column in frame
        if column.name not in source_names
        for identity, leaf in (
            (((column.name, field), column.struct.field(field)) for field in column.struct.fields)
            if isinstance(column.dtype, pl.Struct)
            else (((column.name, None), column),)
        )
    }


def _numeric(column: pl.Series) -> bool:
    return column.dtype.is_numeric() or column.dtype == pl.Boolean


def _disagreement_count(left: pl.Series, right: pl.Series, joint: np.ndarray) -> int:
    if left.dtype.is_float() and right.dtype.is_float():
        return int(np.count_nonzero(~np.isclose(left.to_numpy()[joint], right.to_numpy()[joint])))
    return sum(
        left_value != right_value
        for left_value, right_value, finite in zip(left.to_list(), right.to_list(), joint, strict=True)
        if finite
    )


@pytest.mark.parametrize("requested", [False, True])
def test_closed_integer_price_study(requested: bool) -> None:
    if requested and not Imports["talib"]:
        pytest.skip("explicit accelerated mode requires actual TA-Lib")

    source = _frame(list(PRICE_PATTERN * 50))
    reference = source.with_columns(pl.col("open", "high", "low", "close").cast(pl.Float64))
    observed, promoted = (
        frame.ti.study(ti.AllStudy, errors="ignore", talib=requested) for frame in (source, reference)
    )
    for frame in (source, reference):
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            reported = frame.ti.study(ti.AllStudy, errors="warn", talib=requested)
        assert reported.height == len(source)
        study_warnings = [str(record.message) for record in records if str(record.message).startswith("study():")]
        assert len(study_warnings) == 1
        match = re.match(r"study\(\): (\d+) indicator\(s\) failed and were skipped \[(.*?)\]", study_warnings[0])
        assert match and int(match[1]) == 7 and tuple(match[2].split(", ")) == MISSING_SPECS
        reasons = dict(re.findall(r"(\w+): KeyError: .Column '([^']+)' not found", study_warnings[0]))
        assert reasons == {
            "beta": "benchmark",
            "correl": "benchmark",
            "long_run": "fast",
            "mavp": "periods",
            "short_run": "fast",
            "tsignals": "trend",
            "xsignals": "signal",
        }
        print("Missing specifications", reasons)

    assert observed.columns == promoted.columns
    for input_frame, result in ((source, observed), (reference, promoted)):
        assert_frame_equal(result.select(input_frame.columns), input_frame, check_exact=True)
    assert observed.width - source.width == 288
    integer_leaves = _leaves(observed, set(source.columns))
    real_leaves = _leaves(promoted, set(source.columns))
    assert list(integer_leaves) == list(real_leaves)
    assert len(integer_leaves) == 418
    for field in ("OBV", "OBV_min_2", "OBV_max_2"):
        for leaves in (integer_leaves, real_leaves):
            assert leaves[(field, None)].dtype == (pl.Float64 if requested else pl.Int128)
    assert integer_leaves[("PVOL", None)].dtype == pl.Int128
    assert real_leaves[("PVOL", None)].dtype == pl.Float64
    assert [integer_leaves[(field, None)].dtype for field in TSV_FIELDS] == [pl.Int64, pl.Float64, pl.Float64]
    assert [real_leaves[(field, None)].dtype for field in TSV_FIELDS] == [pl.Float64] * 3
    for leaves in (integer_leaves, real_leaves):
        assert leaves[("TTM_TRND_6", None)].dtype == pl.Int32
        assert leaves[("MOM_10", None)].dtype == pl.Float64

    # The standalone and Study projections must agree at each position.
    # Use the parent formula to pin both history masks and values independently
    # of the indicator expression used by the Study.
    close = pl.col("close")
    change = close.diff()
    gate = pl.when(change > 0).then(1).when(change < 0).then(-1).otherwise(0).abs()
    raw = (pl.col("volume") * gate * change).rolling_sum(18, min_samples=18)
    average = ti.ma("sma", raw, 10)
    historical = [
        expression.alias(name) for expression, name in zip((raw, average, raw / average), TSV_FIELDS, strict=True)
    ]
    for source_frame, study_frame in ((source, observed), (reference, promoted)):
        outputs = ti.wb_tsv("close", "volume")
        for fields in (outputs[:1], outputs):
            output_names = [field.meta.output_name() for field in fields]
            actual = source_frame.lazy().select(fields)
            expected = source_frame.lazy().select(historical[: len(fields)])
            assert actual.collect_schema() == expected.collect_schema()
            expected_result = expected.collect()
            for engine in ("auto", "streaming"):
                assert_frame_equal(actual.collect(engine=engine), expected_result, check_exact=True)
            assert_frame_equal(study_frame.select(output_names), expected_result, check_exact=True)

    numerics: dict[Leaf, int] = {}
    nan_masks: dict[Leaf, tuple[int, int]] = {}
    dtype_pairs: dict[Leaf, tuple[pl.DataType, pl.DataType]] = {}
    for identity, left in integer_leaves.items():
        right = real_leaves[identity]
        if left.dtype != right.dtype:
            dtype_pairs[identity] = (left.dtype, right.dtype)
        assert left.is_null().equals(right.is_null(), check_names=False), identity
        if not (_numeric(left) and _numeric(right)):
            assert left.equals(right), identity
            continue
        left_array = left.cast(pl.Float64).to_numpy()
        right_array = right.cast(pl.Float64).to_numpy()
        assert np.array_equal(np.isposinf(left_array), np.isposinf(right_array)), identity
        assert np.array_equal(np.isneginf(left_array), np.isneginf(right_array)), identity
        left_nan = np.isnan(left_array) & ~left.is_null().to_numpy()
        right_nan = np.isnan(right_array) & ~right.is_null().to_numpy()
        if not np.array_equal(left_nan, right_nan):
            nan_masks[identity] = (int((left_nan & ~right_nan).sum()), int((right_nan & ~left_nan).sum()))
        joint = np.isfinite(left_array) & np.isfinite(right_array)
        if count := _disagreement_count(left, right, joint):
            numerics[identity] = count

    print(f"Polars {pl.__version__}, TA-Lib installed {Imports['talib']}, requested {requested}")
    print("Finite residuals", numerics)
    print("NaN masks", nan_masks)
    print("Dtype residuals", dtype_pairs)
    expected_counts = FINITE_RESIDUALS | {("SMC_14_50_20_5", "SMChv_14_50_20_5"): 234 if requested else 253}
    assert numerics == expected_counts
    assert (len({outer for outer, _ in numerics}), len(numerics)) == (5, 12)
    assert nan_masks == EXPECTED_NAN_MASKS
    assert dtype_pairs == EXPECTED_DTYPE_PAIRS


def test_study_inherited_atr_terms_and_unaffected_flags() -> None:
    rows = list(PRICE_PATTERN * 50)
    source = _frame(rows)
    high, low, _, close = (list(values) for values in zip(*rows, strict=True))
    true_ranges = [
        max(high[index] - low[index], abs(high[index] - close[index - 1]), abs(close[index - 1] - low[index]))
        for index in range(1, len(rows))
    ]
    # AlphaTrend's SMA ATR and Choppiness's one-period ATR are shared inputs.
    selected = source.select(
        ti.atr("high", "low", "close", length=14, mamode="sma", talib=False),
        ti.atr("high", "low", "close", length=1, talib=False),
    )
    assert selected["ATRs_14"][14] == pytest.approx(float(Fraction(sum(true_ranges[:14]), 14)))
    assert selected["ATRr_1"][1:].to_list() == true_ranges
    expressions = (
        ti.cdl_doji("open", "high", "low", "close", talib=False).alias("doji_integer"),
        ti.cdl_doji("open", "high", "low", "close", asint=False, talib=False).alias("doji_boolean"),
    )
    reference = source.with_columns(pl.col("open", "high", "low", "close").cast(pl.Float64))
    assert source.select(expressions).equals(reference.select(expressions))
    assert source.select(expressions).dtypes == [pl.Int64, pl.Boolean]
