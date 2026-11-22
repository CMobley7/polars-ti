# -*- coding: utf-8 -*-
# =============================================================================
# Polars PSAR Implementation (Numba kernel)
# =============================================================================
import numpy as np
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._prefix import FloatArray, run_after_prefix
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr


@njit(cache=True, fastmath={"contract"})
def _nb_psar(
    high: FloatArray,
    low: FloatArray,
    sar0: float,
    has_close: bool,
    af0: float,
    step: float,
    max_af: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Compute SAR stops and metadata using the same reversal recurrence."""
    size = len(high)
    long_arr = np.full(size, np.nan)
    short_arr = np.full(size, np.nan)
    acceleration = np.full(size, min(af0, max_af))
    reversal = np.zeros(size, dtype=np.float64)
    if size < 2:
        return long_arr, short_arr, acceleration, reversal
    falling = (low[0] - low[1]) > (high[1] - high[0]) and (low[0] - low[1]) > 0
    extreme = low[1] if falling else high[1]
    stop = sar0 if has_close else high[0] if falling else low[0]
    factor = min(af0, max_af)
    for index in range(1, size):
        # The first published stop is the seed; project only after publication.
        previous = max(1, index - 1)
        reverse = high[index] >= stop if falling else low[index] <= stop
        if reverse:
            stop = min(extreme, low[previous], low[index]) if falling else max(extreme, high[previous], high[index])
            falling = not falling
            factor = min(af0, max_af)
            extreme = low[index] if falling else high[index]
        elif falling and low[index] < extreme:
            extreme = low[index]
            factor = min(factor + step, max_af)
        elif not falling and high[index] > extreme:
            extreme = high[index]
            factor = min(factor + step, max_af)
        if falling:
            short_arr[index] = stop
        else:
            long_arr[index] = stop
        acceleration[index] = factor
        reversal[index] = 1.0 if reverse else 0.0
        stop += factor * (extreme - stop)
        if falling:
            stop = max(stop, high[previous], high[index])
        else:
            stop = min(stop, low[previous], low[index])
    return long_arr, short_arr, acceleration, reversal


def psar(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr | None = None,
    af0: float | None = None,
    af: float = 0.02,
    max_af: float = 0.2,
    talib: bool = False,
    offset: int = 0,
) -> PlExpr:
    """Polars: Parabolic Stop and Reverse (PSAR)

    Determines trend direction and potential reversals using a trailing
    stop and reverse method.

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Optional close prices used to seed the stop and split long/short.
        af0: Initial acceleration factor. Defaults to the selected step.
        af: Acceleration factor step. Default: 0.02
        max_af: Maximum acceleration factor. Default: 0.2
        talib: Use TA-Lib SAR for stops when it can represent the seed and step.
            Default: False
        offset: Shift result. Default: 0

    Returns:
        pl.Expr: Struct with PSARl, PSARs, PSARaf, PSARr columns
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    # Consistency with hl2: a None input expr yields None rather than raising.
    if high_expr is None or low_expr is None:
        return None
    _has_close = close is not None
    close_expr = v_expr(close) if _has_close else low_expr
    # Precedence (matches baseline v_pos_default chain): explicit af0 wins, else
    # the af step, else 0.02. With af0 defaulting to None, `psar(af=X)` is now
    # honored instead of being masked by a truthy af0 default.
    _paf = af if af and af > 0 else 0.02
    _af0 = af0 if af0 and af0 > 0 else _paf
    _use_talib = Imports["talib"] and v_talib(talib) and not _has_close and _af0 == _paf

    def _compute(s: pl.Series) -> pl.Series:
        data = s.struct.unnest()
        h = legacy_float_array(data["_h"])
        l_ = legacy_float_array(data["_l"])
        c_arr = legacy_float_array(data["_c"])

        def compute(arrays: tuple[FloatArray, ...]) -> tuple[FloatArray, ...]:
            h_valid, l_valid, c_valid = arrays
            sar0 = float(c_valid[0]) if _has_close else 0.0
            long, short, acceleration, reversal = _nb_psar(h_valid, l_valid, sar0, _has_close, _af0, _paf, max_af)
            if _use_talib and len(h_valid) > 1 and np.isfinite(h_valid).all() and np.isfinite(l_valid).all():
                from talib import SAR

                combined = SAR(h_valid, l_valid, acceleration=_af0, maximum=max_af)
                # At a one-ULP touch, fused/unfused builds can select different
                # reversals. Only publish C stops if they describe this state.
                native = np.where(np.isnan(long), short, long)
                valid = np.isfinite(combined)
                coherent = np.where(np.isnan(long), combined >= h_valid, combined <= l_valid)
                unambiguous = (combined < h_valid) | (combined > l_valid)
                if np.array_equal(combined, native, equal_nan=True) or (
                    np.allclose(combined, native, rtol=1e-14, atol=0.0, equal_nan=True)
                    and np.all((coherent & unambiguous)[valid])
                ):
                    long = np.where(np.isnan(long), np.nan, combined)
                    short = np.where(np.isnan(short), np.nan, combined)
            return long, short, acceleration, reversal

        long_a, short_a, af_a, rev_a = run_after_prefix((h, l_, c_arr), compute, outputs=4)
        rev_a = np.nan_to_num(rev_a, nan=0.0).astype(np.int64)
        if _has_close:
            # The close-seeded API classifies a stop by its side of the close.
            combined = np.where(np.isnan(long_a), short_a, long_a)
            is_long = combined < c_arr
            long_a = np.where(is_long, combined, np.nan)
            short_a = np.where(~is_long, combined, np.nan)

        if offset != 0:
            for a in [long_a, short_a, af_a]:
                a[:] = np.roll(a, offset)
                if offset > 0:
                    a[:offset] = np.nan
                else:
                    a[offset:] = np.nan
            rev_a = np.roll(rev_a, offset)
            if offset > 0:
                rev_a[:offset] = 0
            else:
                rev_a[offset:] = 0

        return pl.DataFrame(
            {
                f"PSARl{_props}": long_a,
                f"PSARs{_props}": short_a,
                f"PSARaf{_props}": af_a,
                f"PSARr{_props}": rev_a,
            }
        ).to_struct(f"PSAR{_props}")

    _props = f"_{_af0}_{max_af}"
    fields = [
        pl.Field(f"PSARl{_props}", pl.Float64),
        pl.Field(f"PSARs{_props}", pl.Float64),
        pl.Field(f"PSARaf{_props}", pl.Float64),
        pl.Field(f"PSARr{_props}", pl.Int64),
    ]
    return (
        pl.struct(
            high_expr.alias("_h"),
            low_expr.alias("_l"),
            close_expr.alias("_c"),
        )
        .map_batches(_compute, return_dtype=pl.Struct(fields))
        .alias(f"PSAR{_props}")
    )
