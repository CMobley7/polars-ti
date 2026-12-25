# -*- coding: utf-8 -*-
"""Unit tests for polars_ti/overlap/linreg.py Polars implementation."""

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.maps import Imports

from polars_ti.overlap.linreg import linreg


class TestPlLinreg:
    """Tests for pl_linreg - Linear Regression Moving Average."""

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
        result = linreg("close", length=14)
        assert isinstance(result, pl.Expr)

    def test_output_has_correct_alias(self, sample_data):
        """Output column has correct alias."""
        result = sample_data["pl_df"].select(linreg("close", length=14))
        assert result.columns[0] == "LINREG_14"

    def test_slope_mode(self, sample_data):
        """Slope mode works correctly."""
        result = sample_data["pl_df"].select(linreg("close", length=14, slope=True))
        assert "LINREGm_14" in result.columns[0]

    def test_intercept_mode(self, sample_data):
        """Intercept mode works correctly."""
        result = sample_data["pl_df"].select(linreg("close", length=14, intercept=True))
        assert "LINREGb_14" in result.columns[0]

    def test_with_null_values(self):
        """Handles null values gracefully."""
        df = pl.DataFrame({"close": [None] + [100.0] * 29})
        result = df.select(linreg("close", length=14))
        assert result.height == 30

    def test_with_zeros(self):
        """Handles zero values."""
        df = pl.DataFrame({"close": [0.0] * 5 + [100.0] * 25})
        result = df.select(linreg("close", length=14))
        assert result.height == 30

    def test_lazy_execution(self, sample_data):
        """Works with LazyFrame."""
        lazy_df = sample_data["pl_df"].lazy()
        result = lazy_df.select(linreg("close", length=14)).collect()
        assert "LINREG_14" in result.columns


@pytest.mark.parametrize(
    "mode",
    [
        {},
        {"slope": True},
        {"intercept": True},
        {"angle": True},
        {"degrees": True},
        {"angle": True, "degrees": True},
        {"r": True},
        {"tsf": True},
    ],
    ids=["endpoint", "slope", "intercept", "angle", "degrees", "angle-in-degrees", "correlation", "tsf"],
)
@pytest.mark.parametrize("requested", [False, True])
def test_one_bar_linreg_rejected_at_construction(mode, requested):
    """Every fit with one observation fails before collection."""
    with pytest.raises(ValueError, match=r"^length .*>= 2"):
        ti.linreg("close", length=1, talib=requested, **mode)


@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize(
    "period",
    [2, np.int32(2), np.uint64(2), np.timedelta64(2, "ns")],
    ids=["python", "signed", "unsigned", "duration"],
)
@pytest.mark.parametrize("slope", [False, True])
def test_two_point_fit_preserves_counts_and_parent_duration_route(requested, period, slope):
    """The shortest defined fit keeps endpoint, slope, alias and warmup."""
    frame = pl.DataFrame({"close": [10.0, 12.0, 15.0]})
    name = f"LINREG{'m' if slope else ''}_{period}"
    direct = frame.select(ti.linreg("close", length=period, slope=slope, talib=requested))
    query = frame.lazy().select(
        ti.linreg((pl.col("close") + 0).alias("price"), length=period, slope=slope, talib=requested)
    )
    assert query.collect_schema() == direct.schema == {name: pl.Float64}
    assert query.collect().equals(direct)
    output = direct[name]
    assert output.null_count() == 0
    assert output.is_nan().to_list() == [True, False, False]
    np.testing.assert_allclose(output[1:].to_numpy(), [2, 3] if slope else [12, 15])


@pytest.mark.parametrize("period, raw_type", [(None, "NoneType"), ("1", "str")])
@pytest.mark.parametrize("requested", [False, True])
def test_linreg_invalid_counts_preserve_raw_backend_check(period, raw_type, requested):
    """The compiled eligibility check keeps its existing error class and owner."""
    if requested and Imports["talib"]:
        with pytest.raises(TypeError, match=rf"'>' not supported between instances of '{raw_type}' and 'int'"):
            ti.linreg("close", length=period, talib=requested)
    else:
        with pytest.raises(ValueError, match=rf"^length must be an integer >= [12], got {period!r}"):
            ti.linreg("close", length=period, talib=requested)


@pytest.mark.parametrize("requested", [False, True])
def test_ma_tsf_and_dataframe_linreg_routes(requested):
    """The public delegates and Study propagate the regression minimum."""
    frame = pl.DataFrame({"close": [10.0, 12.0, 15.0]})
    study = ti.Study(name="one bar linreg", ti=[dict(kind="linreg", length=1)])
    with pytest.raises(ValueError, match=r"^length .*>= 2"):
        ti.ma("linreg", "close", length=1, talib=requested)
    with pytest.raises(ValueError, match=r"^length .*>= 2"):
        ti.tsf("close", length=1, talib=requested)
    with pytest.raises(ValueError, match=r"^length .*>= 2"):
        frame.ti.linreg(length=1, talib=requested)
    with pytest.raises(ValueError, match=r"length .*>= 2"):
        frame.ti.study(study, talib=requested, errors="raise")
    values = frame.select(ti.tsf("close", length=2, talib=requested))["TSF_2"]
    np.testing.assert_allclose(values.to_numpy(), [np.nan, 14, 18])


@pytest.mark.parametrize("scale", [1.0, 1e100], ids=["usual scale", "extreme scale"])
@pytest.mark.parametrize("missing", [None, np.nan, np.inf, -np.inf])
def test_correlation_over_a_missing_price_is_missing(missing, scale):
    """A window without all its prices has no correlation; a flat window has none to show."""
    prices = [scale * value for value in (1, 2, 4, 3, 5, 6, 8, 7, 7, 7, 7)]
    expected = pl.DataFrame({"close": prices}).select(ti.linreg("close", length=3, r=True)).to_series().to_numpy()
    assert expected[-2:].tolist() == [0.0, 0.0]
    prices[4] = missing
    result = pl.DataFrame({"close": prices}).select(ti.linreg("close", length=3, r=True)).to_series().to_numpy()
    affected = [0, 1, 4, 5, 6]
    assert np.flatnonzero(np.isnan(result)).tolist() == affected
    kept = np.setdiff1d(np.arange(len(prices)), affected)
    np.testing.assert_allclose(result[kept], expected[kept], rtol=1e-12)


@pytest.mark.parametrize("indicator", [ti.cti, ti.cfo, ti.fosc, ti.po], ids=["cti", "cfo", "fosc", "po"])
def test_direct_linreg_dependents_reject_one_at_construction(indicator):
    """Single-bar periods reach LINREG in the direct regression callers."""
    with pytest.raises(ValueError, match=r"^length .*>= 2"):
        indicator("close", length=1)


@pytest.mark.parametrize("requested", [False, True])
def test_one_bar_bbands_linreg_inherits_construction_minimum(requested):
    """The native regression center owns its minimum on either request."""
    with pytest.raises(ValueError, match=r"^length .*>= 2"):
        ti.bbands("close", length=1, mamode="linreg", talib=requested)


@pytest.mark.skipif(not Imports["talib"], reason="requires actual TA-Lib")
def test_one_bar_bbands_ema_compiled_error_is_at_collection():
    """A direct C center still constructs before the binding rejects its fit."""
    expression = ti.bbands("close", length=1, mamode="ema", talib=True)
    assert isinstance(expression, pl.Expr)
    with pytest.raises(Exception, match=r"TA_BBANDS .*TA_BAD_PARAM") as failure:
        pl.DataFrame({"close": [10.0]}).select(expression)
    assert type(failure.value) is Exception
