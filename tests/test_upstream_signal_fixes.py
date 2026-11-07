"""Finite-observation signal contracts, retaining consecutive-row semantics."""

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.utils._signals import above, below, cross, cross_value


@pytest.mark.parametrize("missing", [float("nan"), float("inf"), float("-inf"), None])
@pytest.mark.parametrize("bullish", [False, True])
@pytest.mark.parametrize("equal", [False, True])
@pytest.mark.parametrize("position", [0, 1])
def test_cross_requires_finite_pair(missing: float | None, bullish: bool, equal: bool, position: int) -> None:
    first = [0.0, 2.0] if bullish else [2.0, 0.0]
    first[position] = missing
    actual = cross(pl.Series("a", first), pl.Series("b", [1.0, 1.0]), above=bullish, equal=equal)
    assert actual.fill_null(0).to_list() == [0, 0]
    scalar = cross_value(pl.Series("a", first), 1.0, above=bullish, equal=equal)
    assert scalar.fill_null(0).to_list() == [0, 0]


def test_state_comparisons_normalize_nonfinite_to_null() -> None:
    first = pl.Series("a", [0.0, float("nan"), float("inf"), float("-inf"), None])
    second = pl.Series("b", [1.0] * 5)
    assert above(first, second).to_list() == [0, None, None, None, None]
    assert below(first, second).to_list() == [1, None, None, None, None]


def test_empty_cross_and_finite_touch_semantics() -> None:
    assert cross(pl.Series("a", [], dtype=pl.Float64), pl.Series("b", [], dtype=pl.Float64)).to_list() == []
    assert cross(pl.Series("a", [0.0, 1.0, 2.0]), pl.Series("b", [1.0, 1.0, 1.0])).to_list() == [0, 1, 0]
    assert cross(pl.Series("a", [0.0, 1.0, 2.0]), pl.Series("b", [1.0, 1.0, 1.0]), equal=False).to_list() == [0, 0, 0]


def test_tsignals_nan_matches_null_without_position_carry() -> None:
    expected = (
        pl.DataFrame({"trend": [0.0, 1.0, None, 0.0, 0.0]}).select(ti.tsignals("trend")).to_series().struct.unnest()
    )
    actual = (
        pl.DataFrame({"trend": [0.0, 1.0, float("nan"), 0.0, 0.0]})
        .select(ti.tsignals("trend"))
        .to_series()
        .struct.unnest()
    )
    assert actual.equals(expected)
    assert actual["TS_Trends"].to_list() == [0, 1, None, 0, 0]


def test_xsignals_does_not_invent_nan_entry_or_bridge_gap() -> None:
    source = pl.DataFrame({"signal": [0.0, float("nan"), 2.0, 0.0, 2.0]})
    actual = source.select(ti.xsignals("signal", xa=1.0, xb=-1.0)).to_series().struct.unnest()
    assert actual["TS_Entries"].to_list() == [0, 0, 0, 0, 1]
