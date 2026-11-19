"""Z-score and DPO identities across scalar and composed public calls."""

from collections.abc import Callable
from math import inf, nan, nextafter
from statistics import fmean, pstdev

import numpy as np
import polars as pl
import pytest

import polars_ti as ti

CLOSE = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def _zscore(multiplier: float = 1.0) -> list[float]:
    return [nan, nan] + [
        (window[-1] - fmean(window)) / (multiplier * pstdev(window))
        for end in range(3, len(CLOSE) + 1)
        for window in (CLOSE[end - 3 : end],)
    ]


def _dpo(centered: bool) -> list[float | None]:
    causal = [None, None] + [CLOSE[row - 2] - fmean(CLOSE[row - 2 : row + 1]) for row in range(2, len(CLOSE))]
    return causal[2:] + [None, None] if centered else causal


def _variants(kind: str) -> list[tuple[dict[str, float | bool], str, list[float | None]]]:
    if kind == "zscore":
        return [({"std": 1.0}, "ZS_3", _zscore()), ({"std": 2.0}, "ZS_3_std2", _zscore(2))]
    return [({"centered": True}, "DPO_3", _dpo(True)), ({"lookahead": False}, "DPO_3_centered0", _dpo(False))]


def _assert_variants(
    result: pl.DataFrame, variants: list[tuple[dict[str, float | bool], str, list[float | None]]]
) -> None:
    for _, name, expected in variants:
        assert result[name].dtype == pl.Float64
        assert result[name].is_null().to_list() == [value is None for value in expected]
        np.testing.assert_allclose(result[name].to_numpy(), [nan if value is None else value for value in expected])


@pytest.mark.parametrize("kind,function", [("zscore", ti.zscore), ("dpo", ti.dpo)])
@pytest.mark.parametrize("reverse", [False, True])
def test_variant_names_allow_select_struct_and_append(
    kind: str, function: Callable[..., pl.Expr], reverse: bool
) -> None:
    frame = pl.DataFrame({"close": CLOSE})
    variants = _variants(kind)
    if reverse:
        variants.reverse()
    names = [name for _, name, _ in variants]
    expressions = [function("close", length=3, **options) for options, _, _ in variants]
    query = frame.lazy().select(*expressions)
    assert query.collect_schema() == pl.Schema(dict.fromkeys(names, pl.Float64))
    _assert_variants(query.collect(), variants)
    _assert_variants(frame.select(*expressions), variants)
    nested = frame.lazy().select(pl.struct(*expressions).alias("variants")).unnest("variants").collect()
    assert nested.columns == names
    _assert_variants(nested, variants)
    assert frame.select(expressions[1].alias("custom")).columns == ["custom"]

    appended = frame
    for options, name, _ in variants:
        accessor = getattr(appended.ti, kind)
        assert accessor(length=3, **options).columns == [name]
        appended = accessor(length=3, append=True, **options)
    assert appended.columns == ["close", *names]
    _assert_variants(appended, variants)

    study = ti.Study(
        name="two configurations",
        ti=[{"kind": kind, "length": 3, **options} for options, _, _ in variants]
        + [{"kind": "sma", "close": names[1], "length": 1, "col_names": "derived"}],
    )
    studied = frame.ti.study(study, errors="raise")
    _assert_variants(studied, variants)
    assert studied["derived"].equals(studied[names[1]], check_names=False)


@pytest.mark.parametrize(
    "std,token", [(1, ""), (1.0, ""), (2, "_std2"), (2.0, "_std2"), (-2, "_std-2"), (inf, "_stdinf"), (nan, "_stdnan")]
)
def test_zscore_parameter_token_and_positional_offset(std: float, token: str) -> None:
    frame = pl.DataFrame({"close": CLOSE})
    expr = ti.zscore("close", 3, std, 1)
    assert expr.meta.output_name() == f"ZS_3{token}"
    if std == std and std != inf:
        actual = frame.select(expr).to_series()
        assert actual[0] is None
        np.testing.assert_allclose(actual[1:].to_numpy(), _zscore(std)[:-1])


def test_distinct_adjacent_round_trip_tokens() -> None:
    frame = pl.DataFrame({"close": CLOSE})
    std = 2.0000001
    multipliers = (std, nextafter(std, inf), 2.0000002)
    expressions = [ti.zscore("close", 3, value) for value in multipliers]
    projected = frame.select(*expressions)
    assert projected.columns == ["ZS_3_std2.0000001", "ZS_3_std2.0000001000000003", "ZS_3_std2.0000002"]
    for result, value in zip(projected, multipliers, strict=True):
        np.testing.assert_allclose(result.to_numpy(), _zscore(value))


@pytest.mark.parametrize("centered,lookahead", [(False, True), (True, False), (False, False)])
def test_dpo_causal_precedence_and_legacy_aliases(centered: bool, lookahead: bool) -> None:
    frame = pl.DataFrame({"close": CLOSE})
    options = dict(centered=centered, lookahead=lookahead)
    expr = ti.dpo("close", length=3, **options)
    assert expr.meta.output_name() == "DPO_3_centered0"
    selected = frame.select(expr.alias("DPO_3"))["DPO_3"]
    accessor = frame.ti.dpo(length=3, col_names="DPO_3", **options)["DPO_3"]
    study = ti.Study(name="legacy alias", ti=[{"kind": "dpo", "length": 3, "col_names": "DPO_3", **options}])
    assert accessor.equals(selected)
    assert frame.ti.study(study, errors="raise")["DPO_3"].equals(selected)
    offset = frame.select(ti.dpo("close", length=3, offset=-1, **options)).to_series()
    assert offset.equals(selected.shift(-1), check_names=False)


@pytest.mark.parametrize(
    "kind,first,second,name",
    [
        ("dpo", {"centered": False}, {"lookahead": False}, "DPO_3_centered0"),
        ("zscore", {"std": 2}, {"std": 2.0}, "ZS_3_std2"),
    ],
)
def test_equal_effective_configuration_replaces_the_same_column(
    kind: str, first: dict[str, bool | int], second: dict[str, bool | float], name: str
) -> None:
    frame = pl.DataFrame({"close": CLOSE})
    appended = getattr(frame.ti, kind)(length=3, append=True, **first)
    replaced = getattr(appended.ti, kind)(length=3, append=True, offset=1, **second)
    study = ti.Study(
        name="replacement",
        ti=[{"kind": kind, "length": 3, **first}, {"kind": kind, "length": 3, "offset": 1, **second}],
    )
    assert replaced.columns == ["close", name]
    assert replaced[name].equals(appended[name].shift(1))
    assert frame.ti.study(study, errors="raise").equals(replaced)
