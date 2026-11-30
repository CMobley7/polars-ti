# -*- coding: utf-8 -*-
"""Tests for pl_squeeze (TTM Squeeze) Polars implementation."""

import numpy as np
import polars as pl
import pytest

import polars_ti as ti

from polars_ti.momentum.squeeze import squeeze


@pytest.fixture
def ohlc_data():
    """Create sample OHLC data for testing."""
    np.random.seed(42)
    n = 200
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    return {
        "pd_df": pl.DataFrame({"high": high, "low": low, "close": close}),
        "pl_df": pl.DataFrame({"high": high, "low": low, "close": close}),
    }


class TestPlSqueezeBasic:
    """Basic functionality tests for pl_squeeze."""

    def test_returns_expr(self, ohlc_data):
        """Test that pl_squeeze returns a Polars expression."""
        expr = squeeze()
        assert isinstance(expr, pl.Expr)

    def test_default_parameters(self, ohlc_data):
        """Test pl_squeeze with default parameters."""
        pl_df = ohlc_data["pl_df"]
        result = pl_df.select(squeeze()).unnest("SQZ_20_2.0_20_1.5")

        assert len(result.columns) == 4
        assert "SQZ_20_2.0_20_1.5" in result.columns
        assert "SQZ_ON" in result.columns
        assert "SQZ_OFF" in result.columns
        assert "SQZ_NO" in result.columns

    def test_custom_parameters(self, ohlc_data):
        """Test pl_squeeze with custom parameters."""
        pl_df = ohlc_data["pl_df"]
        result = pl_df.select(squeeze(bb_length=10, bb_std=1.5, kc_length=15, kc_scalar=2.0)).unnest(
            "SQZ_10_1.5_15_2.0"
        )

        assert "SQZ_10_1.5_15_2.0" in result.columns
        assert len(result) == len(pl_df)


class TestPlSqueezeNumericalParity:
    """Numerical parity tests comparing Polars to Pandas implementation."""


class TestPlSqueezeEdgeCases:
    """Edge case tests for pl_squeeze."""

    def test_nulls_handling(self, ohlc_data):
        """Test that pl_squeeze handles null values gracefully."""
        pl_df = ohlc_data["pl_df"]

        pl_df_with_nulls = pl_df.with_columns(
            [pl.when(pl.col("close").is_first_distinct()).then(None).otherwise(pl.col("close")).alias("close")]
        )

        result = pl_df_with_nulls.select(squeeze()).unnest("SQZ_20_2.0_20_1.5")
        assert len(result) == len(pl_df)

    def test_lazy_evaluation(self, ohlc_data):
        """Test that pl_squeeze works in lazy context."""
        pl_df = ohlc_data["pl_df"]

        lazy_result = pl_df.lazy().select(squeeze()).unnest("SQZ_20_2.0_20_1.5").collect()

        eager_result = pl_df.select(squeeze()).unnest("SQZ_20_2.0_20_1.5")

        for col in ["SQZ_ON", "SQZ_OFF", "SQZ_NO"]:
            assert lazy_result[col].to_list() == eager_result[col].to_list()


class TestPlSqueezeFeatureParity:
    """Feature parity tests ensuring all parameters work correctly."""

    def test_mamode_ema(self, ohlc_data):
        """Test with EMA mode."""
        pl_df = ohlc_data["pl_df"]

        result = pl_df.select(squeeze(mamode="ema")).unnest("SQZ_20_2.0_20_1.5")

        assert len(result) == len(pl_df)

    def test_use_tr_false(self, ohlc_data):
        """Test with use_tr=False."""
        pl_df = ohlc_data["pl_df"]

        result = pl_df.select(squeeze(use_tr=False)).unnest("SQZhlr_20_2.0_20_1.5")

        assert "SQZhlr_20_2.0_20_1.5" in result.columns

    def test_asint_false(self, ohlc_data):
        """Test asint=False returns boolean types."""
        pl_df = ohlc_data["pl_df"]

        result = pl_df.select(squeeze(asint=False)).unnest("SQZ_20_2.0_20_1.5")

        assert result["SQZ_ON"].dtype == pl.Boolean
        assert result["SQZ_OFF"].dtype == pl.Boolean
        assert result["SQZ_NO"].dtype == pl.Boolean


class TestPlSqueezeIntegration:
    """Integration tests for pl_squeeze."""

    def test_chaining_with_other_operations(self, ohlc_data):
        """Test pl_squeeze can be chained with other Polars operations."""
        pl_df = ohlc_data["pl_df"]

        result = (
            pl_df.select(squeeze())
            .unnest("SQZ_20_2.0_20_1.5")
            .select(
                [
                    pl.col("SQZ_ON").sum().alias("total_on"),
                    pl.col("SQZ_OFF").sum().alias("total_off"),
                ]
            )
        )

        assert result.shape[0] == 1
        assert "total_on" in result.columns


class TestPlSqueezeLazyBearRegression:
    """Regression: LazyBear momentum uses the KC-middle basis, not the old stub."""

    def _frame(self):
        np.random.seed(42)
        n = 200
        close = 100 + np.cumsum(np.random.randn(n) * 0.5)
        high = close + np.abs(np.random.randn(n) * 0.3)
        low = close - np.abs(np.random.randn(n) * 0.3)
        return pl.DataFrame({"high": high, "low": low, "close": close})

    def test_lazybear_matches_baseline_and_differs_from_stub(self):
        from polars_ti.overlap.linreg import linreg

        df = self._frame()
        col = "SQZ_20_2.0_20_1.5_LB"
        lb = df.select(squeeze(lazybear=True)).unnest(col)[col].to_numpy()

        # Values must be finite after warmup and match the f158f3e baseline
        # (avg_ = 0.5 * (0.5*(HH+LL) + KC_middle); linreg with tsf default False).
        assert not np.all(np.isnan(lb))
        assert lb[-1] == pytest.approx(-1.2105602438926475, abs=1e-6)

        # Must differ materially from the old simplified (HH+LL)/2 tsf=True stub.
        avg_hl = (pl.col("high").rolling_max(20) + pl.col("low").rolling_min(20)) / 2
        old_stub = df.select(linreg(pl.col("close") - avg_hl, length=20, tsf=True)).to_series().to_numpy()
        assert np.nanmax(np.abs(lb - old_stub)) > 1e-3


def _short_squeeze_frame() -> pl.DataFrame:
    return pl.DataFrame({"close": [10.0, 11.0, 13.0, 16.0, 21.0, 23.0]}).with_columns(
        high=pl.col("close") + 1, low=pl.col("close") - 1
    )


def test_lazybear_one_bar_rejects_kc_length_at_construction():
    """The caller identifies its own Keltner period before building expressions."""
    with pytest.raises(ValueError, match=r"^kc_length .*>= 2"):
        ti.squeeze(lazybear=True, kc_length=1)


def test_lazybear_duration_keeps_rolling_window_construction_error():
    """A NumPy duration cannot become a positional Keltner period."""
    with pytest.raises(TypeError, match=r"^'numpy.timedelta64' object cannot be interpreted as an integer"):
        ti.squeeze(lazybear=True, bb_length=2, kc_length=np.timedelta64(2, "ns"), use_tr=False)


@pytest.mark.parametrize("period", [2, np.int32(2), np.uint64(2)], ids=["python", "signed", "unsigned"])
def test_two_bar_lazybear_keeps_integer_counts_and_field_masks(period):
    """Two-bar regression and classification keep distinct warmup masks."""
    frame = _short_squeeze_frame()
    name = "SQZhlr_2_2.0_2_1.5_LB"
    options = {"lazybear": True, "bb_length": 2, "kc_length": period, "use_tr": False}
    direct = frame.select(ti.squeeze("high", "low", "close", **options))
    query = frame.lazy().select(ti.squeeze(pl.col("high") + 0, "low", "close", **options))
    assert query.collect_schema() == direct.schema
    assert query.collect().equals(direct)
    leaves = direct.unnest(name)
    assert leaves.schema == {name: pl.Float64, "SQZ_ON": pl.Int64, "SQZ_OFF": pl.Int64, "SQZ_NO": pl.Int64}
    assert leaves[name].null_count() == 0
    assert leaves[name].is_nan().to_list() == [True, True, False, False, False, False]
    np.testing.assert_allclose(leaves[name][2:].to_numpy(), [1.0, 1.5, 2.5, 1.0])
    assert leaves.drop(name).rows() == [(None, None, None), (1, 0, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)]


def test_standard_sma_squeeze_supports_one_bar_kc():
    """Standard smoothed MOM does not need a two-point regression."""
    frame = _short_squeeze_frame()
    name = "SQZ_2_2.0_1_1.5"
    result = frame.select(ti.squeeze(bb_length=2, kc_length=1, mom_length=1, mom_smooth=1, asint=False)).unnest(name)
    assert result.schema == {name: pl.Float64, "SQZ_ON": pl.Boolean, "SQZ_OFF": pl.Boolean, "SQZ_NO": pl.Boolean}
    assert result[name].null_count() == 0
    assert result[name].is_nan().to_list() == [True, False, False, False, False, False]
    np.testing.assert_allclose(result[name][1:].to_numpy(), [1, 2, 3, 5, 2])
    assert result.drop(name).rows() == [(None, None, None)] + [(True, False, False)] * 5


def test_standard_squeeze_explicit_linreg_center_owns_minimum():
    """The standard one-bar KC still honors the selected MA's own bound."""
    with pytest.raises(ValueError, match=r"^length .*>= 2"):
        ti.squeeze(bb_length=2, kc_length=1, mamode="linreg")
