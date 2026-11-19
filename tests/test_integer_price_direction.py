"""Check directional indicators against exact price and volume comparisons."""

import math
from fractions import Fraction

import numpy as np
import polars as pl
import pytest

import polars_ti as ti

_A = 2**63


def _directions(
    prices: list[int | None], *, rising: bool, length: int, drift: int, strict: bool, percent: float | None
) -> list[bool]:
    factor = 1.0
    if percent is not None and percent > 0:
        factor = 1 + 0.01 * percent if rising else 1 - 0.01 * percent
    scale = Fraction(factor)

    def compare(row: int, lag: int) -> bool:
        if not 0 <= row < len(prices) or not 0 <= row - lag < len(prices):
            return False
        current, previous = prices[row], prices[row - lag]
        if current is None or previous is None:
            return False
        left = current if strict else current * scale
        right = previous * scale
        return left > right if rising else left < right

    if not strict:
        return [compare(row, length) for row in range(len(prices))]
    return [
        compare(row, drift)
        and (length < 3 or all(compare(index, 1) for index in range(row + drift - length + 1, row + drift - 1)))
        for row in range(len(prices))
    ]


@pytest.mark.parametrize(
    "dtype,prices",
    [
        (pl.Int8, [127, -128, 127, None, -126, -126, -127, 0]),
        (pl.UInt8, [255, 0, 255, None, 1, 1, 0, 5]),
        (pl.Int64, [_A - 1, -_A, -_A + 1, None, _A - 1, _A - 2, _A - 2, 0]),
        (pl.UInt64, [_A + 1, _A, _A + 1, None, 2**64 - 1, 0, 0, 1]),
    ],
)
@pytest.mark.parametrize("strict,length,drift,offset", [(False, 1, 2, 0), (False, 2, 1, -1), (True, 3, 2, 1)])
def test_direction_bits_preserve_warmups_strict_adjacency_and_offsets(
    dtype: pl.DataType, prices: list[int | None], strict: bool, length: int, drift: int, offset: int
) -> None:
    frame = pl.Series("close", prices, dtype=dtype).to_frame()
    expressions = [
        ti.increasing("close", length, strict, True, drift=drift, offset=offset),
        ti.decreasing("close", length, strict, False, drift=drift, offset=offset),
    ]
    prefix = "S" if strict else ""
    query = frame.lazy().select(expressions)
    assert query.collect_schema() == pl.Schema({f"{prefix}INC_{length}": pl.Int64, f"{prefix}DEC_{length}": pl.Boolean})
    result = query.collect()
    assert result.equals(frame.select(expressions))
    for rising, output in zip((True, False), result, strict=True):
        expected = _directions(prices, rising=rising, length=length, drift=drift, strict=strict, percent=None)
        shifted = [expected[row - offset] if 0 <= row - offset < len(prices) else None for row in range(len(prices))]
        assert output.to_list() == shifted


@pytest.mark.parametrize(
    "rising,dtype,prices,percent",
    [
        (True, pl.UInt64, [_A // 2, _A + 1, _A // 2, None, _A // 2, _A], 100.0),
        (False, pl.UInt64, [_A, _A // 2 - 1, _A, None, _A, _A // 2], 50.0),
        (False, pl.Int64, [-3, 2, 0, -2, 4, -5, 0], 300.0),
        (False, pl.Int64, [-1, -2, 0, -1, 1, -1, 0], 100.0),
        (True, pl.Int64, [-1, 0, 1, -1, _A - 1, 0], 1e300),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_percentage_direction_compares_original_integers_to_binary64_threshold(
    rising: bool, dtype: pl.DataType, prices: list[int | None], percent: float, strict: bool
) -> None:
    frame = pl.Series("close", prices, dtype=dtype).to_frame()
    indicator = ti.increasing if rising else ti.decreasing
    expr = indicator("close", 1, strict, False, percent)
    expected = _directions(prices, rising=rising, length=1, drift=1, strict=strict, percent=percent)
    result = frame.lazy().select(expr).collect().to_series()
    assert result.name == f"{'S' if strict else ''}{'INC' if rising else 'DEC'}p_1_{0.01 * percent}"
    assert result.dtype == pl.Boolean
    assert result.to_list() == expected


def test_psl_native_counts_exact_moves_and_original_mixed_open_order() -> None:
    close = [127, -128, 127, None, 120, 121]
    frame = pl.Series("close", close, dtype=pl.Int8).to_frame()
    result = frame.select(ti.psl("close", length=2)).to_series()
    assert result.name == "PSL_2" and result.dtype == pl.Float64
    assert result.to_list() == [None, 0.0, 50.0, 50.0, 0.0, 50.0]
    other = pl.DataFrame(
        [
            pl.Series("close", [None, _A - 1, 0, 8], dtype=pl.UInt64),
            pl.Series("open", [-1, _A - 2, 1, None], dtype=pl.Int64),
        ]
    )
    assert other.select(ti.psl("close", "open", 2)).to_series().to_list() == [None, None, 50.0, 0.0]


@pytest.mark.parametrize(
    "dtype,prices", [(pl.Int8, [127, -128, 127, None, -127]), (pl.Float32, [127, -128, 127, None, -127])]
)
def test_pvr_orders_each_operand_independently_and_treats_null_delta_as_flat(
    dtype: pl.DataType, prices: list[int | None]
) -> None:
    frame = pl.DataFrame(
        [pl.Series("close", prices, dtype=dtype), pl.Series("volume", [127, -128, 127, 126, 127], dtype=pl.Int8)]
    )
    result = frame.lazy().select(ti.pvr("close", "volume")).collect().to_series()
    assert result.name == "PVR" and result.dtype == pl.Int32
    assert result.to_list() == [1, 4, 1, 2, 1]


def test_run_indicators_inherit_exact_increasing_and_decreasing_directions() -> None:
    frame = pl.DataFrame(
        [
            pl.Series("fast", [127, -128, 127, 0], dtype=pl.Int8),
            pl.Series("slow", [_A + 1, _A, _A + 1, _A + 1], dtype=pl.UInt64),
        ]
    )
    result = frame.select(ti.long_run("fast", "slow", 1), ti.short_run("fast", "slow", 1))
    assert result.schema == pl.Schema({"LR_1": pl.Int64, "SR_1": pl.Int64})
    assert result.to_dict(as_series=False) == {"LR_1": [0, 0, 1, 0], "SR_1": [0, 1, 0, 0]}


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64, pl.Int128, pl.UInt128])
@pytest.mark.parametrize("rising", [False, True])
def test_direction_legacy_coercion_for_float_and_excluded_sources(dtype: pl.DataType, rising: bool) -> None:
    source = [0.0, float("nan"), float("inf"), 0.0, None, -1.0] if dtype.is_float() else [0, _A, 0, None, 1, 0]
    frame = pl.Series("close", source, dtype=dtype).to_frame()
    base = pl.col("close")
    adjusted = (1 + (-1 if not rising else 1) * 0.01 * 30) * base
    legacy_delta = adjusted.diff()
    expected = (
        (legacy_delta > 0 if rising else legacy_delta < 0) & legacy_delta.is_not_nan() & legacy_delta.is_not_null()
    )
    indicator = ti.increasing if rising else ti.decreasing
    got = frame.select(indicator("close", asint=False, percent=30.0)).to_series()
    assert got.equals(frame.select(expected).to_series(), check_names=False)


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Int64])
def test_nonfinite_percentage_retains_actual_historical_comparator(dtype: pl.DataType) -> None:
    frame = pl.Series("close", [0, 1, -1, 2, None], dtype=dtype).to_frame()
    close = pl.col("close")
    expected = frame.select((close > (close * math.inf).shift()).fill_null(False)).to_series()
    actual = frame.select(ti.increasing("close", strict=True, asint=False, percent=math.inf)).to_series()
    np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
