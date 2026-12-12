"""Nullable observation and alignment contracts for TTM and Squeeze."""

import math
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from statistics import fmean, pstdev

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.maps import Imports


@pytest.mark.parametrize("length", [1, 2])
def test_ttm_integer_ordering_and_current_inclusive_window(length: int) -> None:
    base = 2**63
    vectors = (
        (pl.Int8, [100, 100, 100], [100, 100, 100], [50, 100, 101]),
        (pl.UInt64, [base + 1, base + 1, base + 2], [base, base + 1, base + 2], [base + 1, base + 1, base]),
        (pl.Int64, [2**62 + 1, 2**62 + 1, 2**62 + 2], [2**62] * 3, [2**62 + 1, 2**62, 2**62 + 1]),
    )
    for dtype, high, low, close in vectors:
        frame = pl.DataFrame(
            {name: pl.Series(value, dtype=dtype) for name, value in zip(("high", "low", "close"), (high, low, close))}
        )
        expected = [None] * (length - 1)
        for index in range(length - 1, len(frame)):
            midpoint = sum((high[row] + low[row]) for row in range(index - length + 1, index + 1))
            expected.append(1 if close[index] > Fraction(midpoint, 2 * length) else -1)
        query = frame.lazy().select(ti.ttm_trend("high", "low", "close", length=length))
        assert query.collect_schema() == pl.Schema({f"TTM_TRND_{length}": pl.Int32})
        assert query.collect().to_series().to_list() == expected


@pytest.mark.parametrize("component", ["high", "low", "close"])
@pytest.mark.parametrize("missing", [None, float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("offset", [0, -1, 1, 20])
def test_ttm_missing_components_and_recovery(component: str, missing: float | None, offset: int) -> None:
    data = {"high": [14.0] * 6, "low": [10.0] * 6, "close": [13.0] * 6}
    data[component][2] = missing
    frame = pl.DataFrame(data)
    expected = [None, 1, None, 1 if component == "close" else None, 1, 1]
    expected = [expected[index - offset] if 0 <= index - offset < len(frame) else None for index in range(len(frame))]
    result = frame.select(ti.ttm_trend("high", "low", "close", length=2, offset=offset)).to_series()
    assert result.dtype == pl.Int32
    assert result.to_list() == expected


def test_ttm_gap_vector_and_nullable_integer() -> None:
    frame = pl.DataFrame(
        {
            "high": [10.0, 10, 14, 14, 14, math.nan, 14, 14],
            "low": [10.0] * 2 + [14.0] * 6,
            "close": [10.0, 10, 11, math.nan, None, 18, 18, 18],
        }
    )
    expected = [None, -1, -1, None, None, None, None, 1]
    for typed in (frame, frame.with_columns(pl.all().fill_nan(None)).cast(pl.Int8)):
        assert typed.select(ti.ttm_trend("high", "low", "close", length=2)).to_series().to_list() == expected


SQUEEZE_MASKS = [
    (False, (), (), "001111111111", "001111111111", "001111111111"),
    (True, (), (), "000111111111", "000111111111", "000111111111"),
    (False, (2,), (), "000001111111", "000001111111", "000000000000"),
    (True, (2,), (), "000001111111", "000001111111", "000000000000"),
    (False, (7,), (), "001111100011", "001111101111", "001111100000"),
    (True, (7,), (), "000111100011", "000111101111", "000111100000"),
    (False, (2, 7), (), "000001100011", "000001101111", "000000000000"),
    (True, (2, 7), (), "000001100011", "000001101111", "000000000000"),
    (True, (), (7,), "000111100001", "000111100011", "000111100000"),
]


@pytest.mark.parametrize("use_tr,high_gaps,close_gaps,sma,ema,accelerated", SQUEEZE_MASKS)
@pytest.mark.parametrize("mamode", ["sma", "ema"])
@pytest.mark.parametrize("missing", [None, math.nan])
@pytest.mark.parametrize("asint", [True, False])
def test_squeeze_literal_masks(
    use_tr: bool,
    high_gaps: tuple[int, ...],
    close_gaps: tuple[int, ...],
    sma: str,
    ema: str,
    accelerated: str,
    mamode: str,
    missing: float | None,
    asint: bool,
) -> None:
    frame = pl.DataFrame(
        {
            "high": [missing if index in high_gaps else 11.0 for index in range(12)],
            "low": [9.0] * 12,
            "close": [missing if index in close_gaps else 10.0 for index in range(12)],
        }
    )
    expected = accelerated if Imports["talib"] else sma if mamode == "sma" else ema
    props = "" if use_tr else "hlr"
    std_outer = f"SQZ{props}_3_2.0_3_1.5"
    pro_outer = f"SQZPRO{props}_3_2.0_3_2.0_1.5_1.0"
    params = dict(bb_length=3, kc_length=3, use_tr=use_tr, mamode=mamode, asint=asint)
    exprs = [ti.squeeze(**params), ti.squeeze(**params, lazybear=True), ti.squeeze_pro(**params)]
    query = frame.lazy().select(*exprs)
    assert query.collect_schema().names() == [std_outer, f"{std_outer}_LB", pro_outer]
    for index, outer in enumerate(query.collect()):
        fields = outer.struct.unnest()
        on_names = ["SQZ_ON"] if index < 2 else ["SQZPRO_ON_WIDE", "SQZPRO_ON_NORMAL", "SQZPRO_ON_NARROW"]
        final_names = ["SQZ_OFF", "SQZ_NO"] if index < 2 else ["SQZPRO_OFF", "SQZPRO_NO"]
        assert fields.columns == [outer.name, *on_names, *final_names]
        assert fields.dtypes == [pl.Float64, *([pl.Int64 if asint else pl.Boolean] * (len(fields.columns) - 1))]
        for field in fields.select(*on_names, *final_names):
            assert "".join("0" if unavailable else "1" for unavailable in field.is_null()) == expected
            observed = field.name in on_names
            assert field.to_list() == [
                (int(observed) if asint else observed) if bit == "1" else None for bit in expected
            ]


@pytest.mark.parametrize("column", ["high", "low", "close"])
@pytest.mark.parametrize("missing", [math.inf, -math.inf])
def test_squeeze_unavailable_current_range_and_previous_close(column: str, missing: float) -> None:
    values = {name: [value] * 9 for name, value in (("high", 11.0), ("low", 9.0), ("close", 10.0))}
    values[column][0] = values[column][5] = missing
    result = pl.DataFrame(values).select(
        ti.squeeze(bb_length=2, kc_length=2, mom_length=1, mom_smooth=1, mamode="ema"),
        ti.squeeze_pro(bb_length=2, kc_length=2, mom_length=1, mom_smooth=1, mamode="ema"),
    )
    for flags in result:
        for name in flags.struct.fields[1:]:
            assert flags.struct.field(name)[0] is None
            assert flags.struct.field(name)[5] is None
            if column == "close":
                assert flags.struct.field(name)[6] is None


@pytest.mark.parametrize("offset", [-12, -2, 0, 2, 12])
@pytest.mark.parametrize("asint", [True, False])
def test_squeeze_strict_comparison_and_offset_oracle(offset: int, asint: bool) -> None:
    close = [0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 22.0, 5.0, 5.0, 5.0]
    widths = [0, 0, 0, 2, 10, 20, 1, 1, 0, 0]
    frame = pl.DataFrame(
        {
            "close": close,
            "high": [price + width for price, width in zip(close, widths, strict=True)],
            "low": [price - width for price, width in zip(close, widths, strict=True)],
        }
    )
    bb_length, kc_length, bb_std = 3, 2, 1.0

    def classify(row: int, kc_scalar: float) -> tuple[bool, bool]:
        bb_window = close[row - bb_length + 1 : row + 1]
        kc_window = close[row - kc_length + 1 : row + 1]
        bb_center, bb_radius = fmean(bb_window), bb_std * pstdev(bb_window)
        kc_center = fmean(kc_window)
        kc_radius = kc_scalar * fmean(2 * width for width in widths[row - kc_length + 1 : row + 1])
        bb_l, bb_u = bb_center - bb_radius, bb_center + bb_radius
        kc_l, kc_u = kc_center - kc_radius, kc_center + kc_radius
        return bb_l > kc_l and bb_u < kc_u, bb_l < kc_l and bb_u > kc_u

    params = dict(bb_length=bb_length, bb_std=bb_std, kc_length=kc_length, use_tr=False, asint=asint)
    expressions = (
        ti.squeeze(**params, kc_scalar=2.0, offset=offset),
        ti.squeeze(**params, kc_scalar=2.0, offset=offset, lazybear=True),
        ti.squeeze_pro(**params, offset=offset),
    )
    result = frame.select(*expressions)
    unshifted_momentum = frame.select(
        ti.squeeze(**params, kc_scalar=2.0),
        ti.squeeze(**params, kc_scalar=2.0, lazybear=True),
        ti.squeeze_pro(**params),
    )
    for index, outer in enumerate(result):
        expected = []
        for row in range(-offset, len(frame) - offset):
            if not max(bb_length, kc_length) - 1 <= row < len(frame):
                expected.append((None,) * (3 if index < 2 else 5))
                continue
            on, off = classify(row, 2)
            expected.append(
                (on, off, not (on or off))
                if index < 2
                else (on, classify(row, 1.5)[0], classify(row, 1)[0], off, not (on or off))
            )
        assert outer.struct.unnest().select(outer.struct.fields[1:]).rows() == expected
        assert outer.struct[0].null_count() == 0
        assert outer.struct[0].equals(unshifted_momentum[outer.name].struct[0].shift(offset, fill_value=math.nan))
    observed = {classify(row, 2) for row in range(bb_length - 1, len(frame))}
    assert observed == {(True, False), (False, True), (False, False)}


def test_squeeze_pro_checks_each_channel_and_preserves_masks_through_public_paths() -> None:
    frame = pl.DataFrame({"high": [11.0] * 5, "low": [9.0] * 5, "close": [10.0] * 5})
    options = dict(bb_length=3, kc_length=3, kc_scalar_wide=1e308, asint=False)
    direct = frame.select(ti.squeeze_pro(**options)).to_series()
    accessor = frame.ti.squeeze_pro(**options).to_series()
    study = frame.ti.study(ti.Study("nullable", ti=[{"kind": "squeeze_pro", **options}]), errors="raise")[direct.name]
    for result in (direct, accessor, study):
        assert result.struct.unnest().select(result.struct.fields[1:]).rows() == [
            (None, None, None, None, None),
            (None, None, None, None, None),
            (None, None, None, None, None),
            (None, True, True, None, None),
            (None, True, True, None, None),
        ]
        assert result.struct[0].is_nan().to_list() == [True] * 5


@pytest.mark.parametrize("use_tr,expected", [(False, [1, 1]), (True, [None, 1])])
def test_squeeze_length_one_and_short_history(use_tr: bool, expected: list[int | None]) -> None:
    frame = pl.DataFrame({"high": [11.0] * 2, "low": [9.0] * 2, "close": [10.0] * 2})

    def run(bb_length: int, kc_length: int) -> list[int | None]:
        return (
            frame.select(ti.squeeze(bb_length=bb_length, kc_length=kc_length, use_tr=use_tr))
            .to_series()
            .struct[1]
            .to_list()
        )

    assert run(1, 1) == expected
    assert run(1, 3) == [None, None]


def test_standard_squeeze_and_ttm_use_null_flags_through_accessor_and_study() -> None:
    frame = pl.DataFrame({"high": [11.0] * 5, "low": [9.0] * 5, "close": [10.0, 10.0, 10.0, None, 10.0]})
    squeeze_options = dict(bb_length=3, kc_length=3, use_tr=False, asint=False)
    trend_options = dict(length=2)
    direct = frame.select(ti.squeeze(**squeeze_options), ti.ttm_trend("high", "low", "close", **trend_options))
    accessor = frame.ti.squeeze(**squeeze_options).hstack(frame.ti.ttm_trend(**trend_options))
    study = ti.Study(
        name="nullable flags",
        ti=[{"kind": "squeeze", **squeeze_options}, {"kind": "ttm_trend", **trend_options}],
    )
    studied = frame.ti.study(study, errors="raise").select(direct.columns)
    for result in (direct, accessor, studied):
        assert result["SQZhlr_3_2.0_3_1.5"].struct.field("SQZ_ON").to_list() == [None, None, True, None, None]
        assert result["TTM_TRND_2"].to_list() == [None, -1, -1, None, -1]


def test_review_decimal_ttm_handles_finite_prices_and_nullable_flags() -> None:
    frame = pl.DataFrame(
        {
            name: pl.Series(
                [Decimal(value) if value is not None else None for value in values], dtype=pl.Decimal(20, 2)
            )
            for name, values in {
                "high": ("1.01", "1.02", "1.02", "1.02"),
                "low": ("0",) * 4,
                "close": ("1.01", "1.01", None, "1.01"),
            }.items()
        }
    )
    expr = ti.ttm_trend("high", "low", "close", length=1)
    assert frame.lazy().select(expr).collect_schema() == pl.Schema({"TTM_TRND_1": pl.Int32})
    assert frame.select(expr).to_series().to_list() == [1, 1, None, 1]


@pytest.mark.parametrize("use_tr", [False, True])
def test_review_decimal_squeeze_retains_supported_ranges(use_tr: bool) -> None:
    if use_tr and not Imports["talib"]:
        pytest.skip("the existing native TR expression does not accept Decimal")
    frame = pl.DataFrame(
        {
            name: pl.Series([Decimal(value) for value in values], dtype=pl.Decimal(20, 2))
            for name, values in {"high": ("1.01", "1.02"), "low": ("0", "0"), "close": ("1.01", "1.01")}.items()
        }
    )
    params = dict(bb_length=1, kc_length=1, mom_length=1, mom_smooth=1, use_tr=use_tr)
    for outer in frame.lazy().select(ti.squeeze(**params), ti.squeeze_pro(**params)).collect():
        fields = outer.struct.unnest()
        on = (1,) if len(fields.columns) == 4 else (1, 1, 1)
        known = (*on, 0, 0)
        assert fields.dtypes == [pl.Float64, *([pl.Int64] * (len(known)))]
        assert fields.select(fields.columns[1:]).rows() == [(None,) * len(known) if use_tr else known, known]
        assert fields.to_series().is_nan().to_list() == [True, False]
        assert fields.to_series()[1] == 0.0


@pytest.mark.skipif(not Imports["talib"], reason="requires a real TA-Lib installation")
@pytest.mark.parametrize("indicator,sma_cap,tr_cap", [("squeeze", 34, 5), ("squeeze_pro", 54, 13)])
def test_review_squeeze_reuses_full_series_bounds(
    indicator: str, sma_cap: int, tr_cap: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import talib

    calls: dict[str, list[int]] = {"SMA": [], "TRANGE": []}

    def spy(name: str, original: Callable[..., NDArray[np.float64]]) -> Callable[..., NDArray[np.float64]]:
        def wrapped(*values: NDArray[np.float64], **kwargs: int) -> NDArray[np.float64]:
            calls[name].append(len(values[0]))
            return original(*values, **kwargs)

        return wrapped

    for name in calls:
        monkeypatch.setattr(talib, name, spy(name, getattr(talib, name)))
    chunk = pl.DataFrame({"high": [11.0] * 50, "low": [9.0] * 50, "close": [10.0] * 50})
    frame = pl.concat([chunk, chunk], rechunk=False)
    assert frame.n_chunks() == 2
    expr = getattr(ti, indicator)()
    expected = frame.rechunk().select(expr)
    for evaluate in (
        lambda: frame.select(expr),
        lambda: frame.lazy().select(expr).collect(),
        lambda: getattr(frame.ti, indicator)(),
        lambda: frame.ti.study(ti.Study("reuse", ti=[{"kind": indicator}]), talib=True, errors="raise").select(
            expected.columns
        ),
    ):
        for lengths in calls.values():
            lengths.clear()
        assert evaluate().equals(expected)
        assert 0 < len(calls["SMA"]) <= sma_cap and set(calls["SMA"]) == {100}
        assert 0 < len(calls["TRANGE"]) <= tr_cap and set(calls["TRANGE"]) == {100}


@pytest.mark.parametrize("function", [ti.squeeze, ti.squeeze_pro])
def test_review_squeeze_classifies_each_existing_group(
    function: Callable[..., pl.Expr],
) -> None:
    frame = pl.DataFrame(
        {"group": [0, 1] * 6, "high": [11.0, 21.0] * 6, "low": [9.0, 19.0] * 6, "close": [10.0, 20.0] * 6}
    ).with_row_index()
    expr = function(bb_length=2, kc_length=2, mom_length=1, mom_smooth=2, offset=1, asint=False)
    individual = pl.concat(
        [group.select(pl.col("index"), expr) for group in frame.partition_by("group")],
        rechunk=False,
    ).sort("index")
    assert frame.lazy().select(pl.col("index"), expr.over("group")).collect().equals(individual)
