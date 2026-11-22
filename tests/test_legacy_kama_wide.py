"""Public KAMA legacy conversions through the actual selected kernel."""

from importlib.util import find_spec

import numpy as np
import polars as pl
import pytest

import polars_ti as ti
from polars_ti.overlap.kama import _kama_numba

_ENGINES = ("eager", "auto", "in-memory", "streaming")


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
@pytest.mark.parametrize("shape", ["gapped", "empty", "all-null"])
@pytest.mark.parametrize("route", ["implicit-native", "implicit-binding", "custom-legacy"])
def test_legacy_kama_wide_conversion(dtype: pl.DataType, shape: str, route: str) -> None:
    values: list[int | None]
    if shape == "gapped":
        values = [None if index in (0, 79, 207) else 90 + index % 17 + index % 3 for index in range(208)]
    elif shape == "empty":
        values = []
    else:
        values = [None] * 18

    requested = route != "implicit-native"
    fast, slow, offset = (3, 20, -1) if route == "custom-legacy" else (2, 30, 0)
    if route == "custom-legacy":
        expr = ti.kama("close", 10, fast, slow, requested, offset, gap_policy="legacy")
    else:
        expr = ti.kama("close", talib=requested)
    doubles = np.array([np.nan if value is None else float(value) for value in values], dtype=np.float64)
    if find_spec("talib") is not None and requested and (fast, slow) == (2, 30):
        import talib

        assert talib.__version__ == "0.8.0"
        assert talib.__ta_version__.split()[0] == b"0.8.1"
        expected = talib.KAMA(doubles, timeperiod=10)
    else:
        observed = np.flatnonzero(np.isfinite(doubles))
        expected = np.full(len(doubles), np.nan)
        if observed.size:
            start = observed[0]
            expected[start:] = _kama_numba(doubles[start:], 10, fast, slow)
    if offset == -1:
        expected[:-1] = expected[1:]
        expected[-1:] = np.nan
    if shape == "gapped":
        assert np.isfinite(expected).any()

    name = f"KAMA_10_{fast}_{slow}"
    for frame in (
        pl.Series("close", values, dtype=dtype).to_frame(),
        pl.Series("close", [None if value is None else float(value) for value in values], dtype=pl.Float64).to_frame(),
    ):
        query = frame.lazy().select(expr)
        assert query.collect_schema() == {name: pl.Float64}
        for engine in _ENGINES:
            result = frame.select(expr) if engine == "eager" else query.collect(engine=engine)
            assert result.schema == {name: pl.Float64}
            assert result.height == len(values)
            actual = result[name]
            assert actual.null_count() == 0
            observed_values = actual.to_numpy()
            np.testing.assert_array_equal(np.isnan(observed_values), np.isnan(expected))
            valid = ~np.isnan(expected)
            np.testing.assert_array_equal(observed_values[valid].view(np.uint64), expected[valid].view(np.uint64))


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
@pytest.mark.parametrize("requested", [False, True])
def test_legacy_kama_fully_observed_direct_conversion_remains_invalid(dtype: pl.DataType, requested: bool) -> None:
    frame = pl.Series("close", list(range(25)), dtype=dtype).to_frame()
    if pl.__version__.startswith("1."):
        diagnostic = pytest.raises(pl.exceptions.PanicException, match=f"not implemented for dtype {dtype}")
    else:
        diagnostic = pytest.raises(pl.exceptions.InvalidOperationError, match="cannot convert .*128 to NumPy")
    with diagnostic:
        frame.select(ti.kama("close", talib=requested))


def test_kama_gap_policy_validation_precedes_wide_legacy_conversion() -> None:
    source = pl.Series("close", [2**80] * 12, dtype=pl.UInt128).to_frame()
    with pytest.raises(ValueError, match="gap_policy"):
        source.select(ti.kama("close", gap_policy="invalid"))  # type: ignore[arg-type]
