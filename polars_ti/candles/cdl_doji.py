# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_DOJI Implementation
# =============================================================================
import numpy as np
import polars as pl
from numba import njit
from numpy.typing import NDArray

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils import v_talib
from polars_ti.utils._candles import high_low_range, real_body
from polars_ti.utils._prefix import first_finite_index
from polars_ti.utils._validate import v_expr, v_pos_int


@njit(cache=True)
def _doji_native(
    opening: NDArray[np.float64],
    highs: NDArray[np.float64],
    lows: NDArray[np.float64],
    closing: NDArray[np.float64],
    start: int,
    length: int,
    factor: float,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Classify using C's sequential seed and exact signed-range thresholds."""
    size = len(closing)
    hits = np.zeros(size, dtype=np.bool_)
    known = np.zeros(size, dtype=np.bool_)
    ranges = highs - lows
    finite = np.isfinite(ranges)
    clean = np.where(finite, ranges, 0.0)
    total = 0.0
    invalid = 0
    for index in range(start, min(start + length, size)):
        total += clean[index]
        invalid += int(not finite[index])
    for index in range(start + length, size):
        valid = (
            np.isfinite(opening[index])
            and np.isfinite(highs[index])
            and np.isfinite(lows[index])
            and np.isfinite(closing[index])
        )
        known[index] = invalid == 0
        threshold = factor * (total / length)
        hits[index] = valid and known[index] and abs(closing[index] - opening[index]) <= threshold
        total += clean[index] - clean[index - length]
        invalid += int(not finite[index]) - int(not finite[index - length])
    return hits, known


def cdl_doji(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    length: int = 10,
    factor: float = 10.0,
    scalar: float = 100.0,
    asint: bool = True,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Candle Type - Doji

    A candle body is Doji when it's shorter than a percentage of
    the average of the previous candles' high-low range.

    Sources:
        TA-Lib: 96.56% Correlation

    Args:
        open_: Column name or pl.Expr for 'open' prices
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        length: The averaging period. Default: 10
        factor: Doji threshold percentage. Default: 10.0 (means 10%)
        scalar: Result multiplier. Default: 100.0
        asint: Return integer (scaled) instead of boolean. Default: True
        talib: If True and TA-Lib is installed, route via talib.CDLDOJI.
            Default: True. NOTE (downgrade): talib.CDLDOJI exposes no
            ``length``/``factor`` knobs — it uses TA-Lib's built-in candle
            settings — so on the TA-Lib path ``length`` and ``factor`` are
            ignored (they still name the output column for consistency). The
            native default is pinned to equal ``talib.CDLDOJI`` on the shared
            (post-warmup) region, so the default output is unchanged apart from
            a nullable native warmup when asint=False.
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: CDL_DOJI expression (scalar for doji, 0 otherwise)
    """
    open_expr = v_expr(open_)
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    # Consistency with hl2: a None input expr yields None rather than raising.
    if any(e is None for e in [open_expr, high_expr, low_expr, close_expr]):
        return None

    _alias = f"CDL_DOJI_{length}_{0.01 * factor}"

    if Imports["talib"] and v_talib(talib):
        _scalar = scalar
        _asint = asint

        def _compute(s: pl.Series) -> pl.Series:
            from talib import CDLDOJI

            data = s.struct.unnest()
            raw = CDLDOJI(
                data["_o"].to_numpy().astype(np.float64),
                data["_h"].to_numpy().astype(np.float64),
                data["_l"].to_numpy().astype(np.float64),
                data["_c"].to_numpy().astype(np.float64),
            )
            hit = raw != 0
            if _asint:
                return pl.Series(np.where(hit, _scalar, 0.0).astype(np.int64))
            return pl.Series(hit)

        doji = pl.struct(
            open_expr.alias("_o"),
            high_expr.alias("_h"),
            low_expr.alias("_l"),
            close_expr.alias("_c"),
        ).map_batches(_compute, return_dtype=pl.Int64 if asint else pl.Boolean)

        if offset != 0:
            doji = doji.shift(offset)

        return doji.alias(_alias)

    length = v_pos_int(length, "length")

    def compute_native(struct: pl.Series) -> pl.Series:
        data = struct.struct.unnest()
        opening, highs, lows, closing = (data[name].to_numpy().astype(np.float64) for name in ("_o", "_h", "_l", "_c"))
        start = first_finite_index((opening, highs, lows, closing))
        hits, known = _doji_native(opening, highs, lows, closing, start, length, 0.01 * factor)
        if asint:
            return pl.Series(np.where(hits, scalar, 0.0).astype(np.int64))
        return pl.Series(hits).set(pl.Series(~known), None)

    doji = pl.struct(
        open_expr.alias("_o"), high_expr.alias("_h"), low_expr.alias("_l"), close_expr.alias("_c")
    ).map_batches(compute_native, return_dtype=pl.Int64 if asint else pl.Boolean)

    # Apply offset
    if offset != 0:
        doji = doji.shift(offset)

    return doji.alias(_alias)
