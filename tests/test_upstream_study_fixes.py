"""Study's existing error policies apply to invalid specifications and shared keys."""

import warnings

import polars as pl
import pytest

import polars_ti as ti


@pytest.mark.parametrize(
    "entry,expected_type,message",
    [
        ({"length": 2}, ValueError, "kind"),
        (42, TypeError, "entry"),
        ({"kind": 1}, TypeError, "kind"),
        ({"kind": "misspelt"}, AttributeError, "Unknown indicator"),
    ],
)
def test_study_spec_errors_are_named_and_do_not_mutate(entry, expected_type: type[Exception], message: str) -> None:
    frame = pl.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]})
    spec = [{"kind": "sma", "length": 2}, entry]
    study = ti.Study(name="mixed", ti=spec.copy())
    accessor = frame.ti
    with pytest.raises(expected_type, match=message):
        accessor.study(study, errors="raise")
    with pytest.warns(RuntimeWarning, match=message):
        assert "SMA_2" in accessor.study(study, errors="warn").columns
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "SMA_2" in accessor.study(study, errors="ignore").columns
    assert study.ti == spec
    assert accessor._df.equals(frame)


def test_unused_studywide_keys_and_sequential_dependency() -> None:
    frame = pl.DataFrame({"close": [1.0, 2.0, 3.0, 4.0, 5.0]})
    study = ti.Study(
        name="dependent", ti=[{"kind": "sma", "length": 2}, {"kind": "dpo", "close": "SMA_2", "lookahead": False}]
    )
    with pytest.raises(TypeError, match="lenght"):
        frame.ti.study(study, errors="raise", lenght=11)
    with pytest.warns(RuntimeWarning, match="lenght"):
        result = frame.ti.study(study, errors="warn", lenght=11, length=2)
    assert result.columns == ["close", "SMA_2", "DPO_2_centered0"]
    assert result["DPO_2_centered0"].to_list() == [None, None, None, -1.5, -1.5]
