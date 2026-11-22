# -*- coding: utf-8 -*-
from numba import njit


@njit(cache=True)
def nb_hwc(close, na, nb, nc, nd, scalar):
    m = close.size
    result = np.zeros(m)
    upper = np.zeros(m)
    lower = np.zeros(m)

    last_a = last_v = last_var = 0.0
    last_f = last_price = last_result = float(close[0])

    for i in range(m):
        F = (1.0 - na) * (last_f + last_v + 0.5 * last_a) + na * close[i]
        V = (1.0 - nb) * (last_v + last_a) + nb * (F - last_f)
        A = (1.0 - nc) * last_a + nc * (V - last_v)

        # Current result
        curr_res = F + V + 0.5 * A
        result[i] = curr_res

        var = (1.0 - nd) * last_var + nd * (last_price - last_result) * (last_price - last_result)
        stddev = np.sqrt(last_var)

        upper[i] = curr_res + scalar * stddev
        lower[i] = curr_res - scalar * stddev

        # update values
        last_price = close[i]
        last_a = A
        last_f = F
        last_v = V
        last_var = var
        last_result = curr_res

    return result, upper, lower


# =============================================================================
# Polars HWC Implementation (Numba @njit via map_batches)
# =============================================================================
import numpy as np
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.utils._prefix import run_after_prefix
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr


def hwc(
    close: IntoExpr,
    scalar: float = 1.0,
    channels: bool = False,
    na: float = 0.2,
    nb: float = 0.1,
    nc: float = 0.1,
    nd: float = 0.1,
    offset: int = 0,
) -> pl.Expr:
    """Polars: HWC (Holt-Winter Channel)

    Uses Numba @njit kernel via map_batches.

    Channel indicator based on HWMA - three-parameter moving average
    calculated by the method of Holt-Winters.

    Sources:
        https://www.mql5.com/en/code/20857

    Args:
        close: Column name or pl.Expr for 'close'
        scalar: Width multiplier of the channel. Default: 1
        channels: Also return channel width (HWW) and the close's percentage
            position within the channel (HWPCT). Default: False
        na: Smoothed series (from 0 to 1). Default: 0.2
        nb: Trend value (from 0 to 1). Default: 0.1
        nc: Seasonality value (from 0 to 1). Default: 0.1
        nd: Channel value (from 0 to 1). Default: 0.1
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: Struct with HWM (Mid), HWU (Upper), HWL (Lower) columns; when
            ``channels`` is True, also HWW (width) and HWPCT (position) columns
    """
    from sys import float_info as sflt

    close_expr = v_expr(close)

    if close_expr is None:
        return None

    _na = na
    _nb = nb
    _nc = nc
    _nd = nd
    _scalar = scalar
    _channels = channels
    _offset = offset

    def compute_hwc(s: pl.Series) -> pl.Series:
        np_close = legacy_float_array(s)
        result, upper, lower = run_after_prefix(
            (np_close,), lambda arrays: nb_hwc(arrays[0], _na, _nb, _nc, _nd, _scalar), outputs=3
        )

        width = pct = None
        if _channels:
            width = upper - lower
            pct = (np_close - lower) / (width + sflt.epsilon)

        if _offset != 0:
            result = np.roll(result, _offset)
            upper = np.roll(upper, _offset)
            lower = np.roll(lower, _offset)
            if _channels:
                width = np.roll(width, _offset)
                pct = np.roll(pct, _offset)
            if _offset > 0:
                result[:_offset] = np.nan
                upper[:_offset] = np.nan
                lower[:_offset] = np.nan
                if _channels:
                    width[:_offset] = np.nan
                    pct[:_offset] = np.nan
            else:
                result[_offset:] = np.nan
                upper[_offset:] = np.nan
                lower[_offset:] = np.nan
                if _channels:
                    width[_offset:] = np.nan
                    pct[_offset:] = np.nan

        data = {"hwm": result, "hwu": upper, "hwl": lower}
        if _channels:
            data["hww"] = width
            data["hwpct"] = pct
        return pl.DataFrame(data).to_struct("hwc")

    _props = f"_{int(scalar)}"

    fields = {"hwm": pl.Float64, "hwu": pl.Float64, "hwl": pl.Float64}
    if channels:
        fields["hww"] = pl.Float64
        fields["hwpct"] = pl.Float64

    return close_expr.map_batches(
        compute_hwc,
        return_dtype=pl.Struct(fields),
    ).alias(f"HWC{_props}")
