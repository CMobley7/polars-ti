"""Public checks for EFI's historical non-exact force input."""

from typing import Literal

import polars as pl
import pytest
from polars.testing import assert_series_equal

import polars_ti as ti
from polars_ti.utils._polars import POLARS_21

MODES = ("dema", "fwma", "hma", "linreg", "pwma", "rma", "sinwma", "ssf", "t3", "tema", "vidya")
SIGNED_LIMIT = 2**63 - 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("drift", [0, 1, 2, -1])
@pytest.mark.parametrize("volume_dtype", [pl.UInt64, pl.Int16])
def test_efi_preserves_historical_uint64_non_exact_force(
    mode: str, requested: bool, drift: int, volume_dtype: pl.DataType
) -> None:
    prices = [2, 3, 4, SIGNED_LIMIT + 3, 7, 9, 2, 3, None, 4, SIGNED_LIMIT + 1, 6, 10, 3] * 2
    volumes = [1, 2, 4, 6, 1, 3, 2, 5, 1, None, 4, 3, 2, 1] * 2
    data = pl.DataFrame([pl.Series("c", prices, dtype=pl.UInt64), pl.Series("v", volumes, dtype=volume_dtype)])
    data = pl.concat([data[:11], data[11:]], rechunk=False)
    signed = [price if price is not None and price <= SIGNED_LIMIT else None for price in prices]
    force: list[int | float | None] = []
    for row, (current, volume) in enumerate(zip(signed, volumes, strict=True)):
        prior = signed[row - drift] if 0 <= row - drift < len(signed) else None
        if current is None or prior is None or volume is None:
            force.append(None)
        else:
            force.append((current - prior) * (float(volume) if volume_dtype == pl.UInt64 else volume))
    carrier = pl.Float64 if volume_dtype == pl.UInt64 else pl.Int64
    expected = (
        pl.Series("force", force, dtype=carrier)
        .to_frame()
        .select(ti.ma(mode, "force", length=3, talib=requested).alias("EFI_3"))
        .to_series()
    )
    price = (pl.col("c") + pl.lit(0, dtype=pl.UInt64)).alias("price")
    query = data.lazy().select(ti.efi(price, "v", 3, mamode=mode, drift=drift, talib=requested))
    engines: tuple[Literal["auto", "in-memory", "streaming"], ...] = (
        ("auto", "in-memory", "streaming") if POLARS_21 else ("auto", "in-memory")
    )
    for engine in engines:
        observed = query.collect(engine=engine).to_series()
        assert_series_equal(observed, expected, check_exact=True)
