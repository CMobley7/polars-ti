# -*- coding: utf-8 -*-
from numba import njit
from numpy import arctan, degrees, nan, zeros_like


@njit(cache=True)
def nb_mama(x, fastlimit, slowlimit, prenan):
    """Calculate MAMA and FAMA as in Ehlers' listing, which measures angles in degrees."""
    a, b, m = 0.0962, 0.5769, x.size
    p_w, smp_w, smp_w_c = 0.2, 0.33, 0.67

    wma4 = zeros_like(x, dtype=x.dtype)
    dt, smp = zeros_like(x, dtype=x.dtype), zeros_like(x, dtype=x.dtype)
    i1, i2 = zeros_like(x, dtype=x.dtype), zeros_like(x, dtype=x.dtype)
    ji, jq = zeros_like(x, dtype=x.dtype), zeros_like(x, dtype=x.dtype)
    q1, q2 = zeros_like(x, dtype=x.dtype), zeros_like(x, dtype=x.dtype)
    re, im, alpha = (
        zeros_like(x, dtype=x.dtype),
        zeros_like(x, dtype=x.dtype),
        zeros_like(x, dtype=x.dtype),
    )
    period, phase = zeros_like(x, dtype=x.dtype), zeros_like(x, dtype=x.dtype)
    mama, fama = zeros_like(x, dtype=x.dtype), zeros_like(x, dtype=x.dtype)

    # Ehler's starts from 6, TV-LB from 3, TALib from 32
    for i in range(3, m):
        adj_prev_period = 0.075 * period[i - 1] + 0.54

        # Equal prices have to cancel exactly, so differences are taken first. A
        # rounding residue would choose the phase, and with it the speed.
        # WMA(x,4) & Detrended WMA(x,4)
        wma4[i] = 0.4 * x[i] + 0.3 * x[i - 1] + 0.2 * x[i - 2] + 0.1 * x[i - 3]
        dt[i] = adj_prev_period * (a * (wma4[i] - wma4[i - 6]) + b * (wma4[i - 2] - wma4[i - 4]))

        # Quadrature(Detrender) and In Phase Component
        q1[i] = adj_prev_period * (a * (dt[i] - dt[i - 6]) + b * (dt[i - 2] - dt[i - 4]))
        i1[i] = dt[i - 3]

        # Phase Q1 and I1 by 90 degrees
        ji[i] = adj_prev_period * (a * (i1[i] - i1[i - 6]) + b * (i1[i - 2] - i1[i - 4]))
        jq[i] = adj_prev_period * (a * (q1[i] - q1[i - 6]) + b * (q1[i - 2] - q1[i - 4]))

        # Phasor Addition for 3 Bar Averaging
        i2[i] = i1[i] - jq[i]
        q2[i] = q1[i] + ji[i]

        # Smooth I2 & Q2
        i2[i] = p_w * i2[i] + (1 - p_w) * i2[i - 1]
        q2[i] = p_w * q2[i] + (1 - p_w) * q2[i - 1]

        # Homodyne Discriminator
        re[i] = i2[i] * i2[i - 1] + q2[i] * q2[i - 1]
        im[i] = i2[i] * q2[i - 1] - q2[i] * i2[i - 1]

        # Smooth Re & Im
        re[i] = p_w * re[i] + (1 - p_w) * re[i - 1]
        im[i] = p_w * im[i] + (1 - p_w) * im[i - 1]

        if im[i] != 0.0 and re[i] != 0.0:
            period[i] = 360 / degrees(arctan(im[i] / re[i]))
        else:
            period[i] = period[i - 1]

        if period[i] > 1.5 * period[i - 1]:
            period[i] = 1.5 * period[i - 1]
        if period[i] < 0.67 * period[i - 1]:
            period[i] = 0.67 * period[i - 1]
        if period[i] < 6:
            period[i] = 6
        if period[i] > 50:
            period[i] = 50

        period[i] = p_w * period[i] + (1 - p_w) * period[i - 1]
        smp[i] = smp_w * period[i] + smp_w_c * smp[i - 1]

        if i1[i] != 0.0:
            phase[i] = degrees(arctan(q1[i] / i1[i]))

        dphase = phase[i - 1] - phase[i]
        if dphase < 1:
            dphase = 1

        alpha[i] = fastlimit / dphase
        if alpha[i] > fastlimit:
            alpha[i] = fastlimit
        if alpha[i] < slowlimit:
            alpha[i] = slowlimit

        mama[i] = alpha[i] * x[i] + (1 - alpha[i]) * mama[i - 1]
        fama[i] = 0.5 * alpha[i] * mama[i] + (1 - 0.5 * alpha[i]) * fama[i - 1]

    mama[:prenan], fama[:prenan] = nan, nan
    return mama, fama


# =============================================================================
# Polars MAMA Implementation
# =============================================================================
import numpy as np
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.maps import Imports
from polars_ti.utils._prefix import run_after_prefix
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr


def mama(
    close: IntoExpr,
    fastlimit: float = 0.5,
    slowlimit: float = 0.05,
    prenan: int = 3,
    talib: bool = True,
    offset: int = 0,
) -> pl.Expr:
    """Polars: Ehler's MESA Adaptive Moving Average (MAMA)

    Args:
        close: Column name or pl.Expr for 'close' prices
        fastlimit: Fast limit. Default: 0.5
        slowlimit: Slow limit. Default: 0.05
        prenan: Prenans to apply. TV-LB 3, Ehler's 6, TALib 32. Default: 3
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: Struct expression with MAMA and FAMA columns
    """
    close_expr = v_expr(close)
    _props = f"_{fastlimit}_{slowlimit}"
    _fastlimit, _slowlimit, _prenan, _talib, _offset = (
        fastlimit,
        slowlimit,
        prenan,
        talib,
        offset,
    )
    mama_name, fama_name = f"MAMA{_props}", f"FAMA{_props}"

    def compute_mama(s: pl.Series) -> pl.Series:
        np_close = legacy_float_array(s)

        if Imports["talib"] and _talib:
            from talib import MAMA as talib_mama

            def calculate(arrays):
                mama_values, fama_values = talib_mama(arrays[0], _fastlimit, _slowlimit)
                mama_values[:_prenan] = np.nan
                fama_values[:_prenan] = np.nan
                return mama_values, fama_values

            mama_arr, fama_arr = run_after_prefix((np_close,), calculate, outputs=2)
        else:
            mama_arr, fama_arr = run_after_prefix(
                (np_close,), lambda arrays: nb_mama(arrays[0], _fastlimit, _slowlimit, _prenan), outputs=2
            )

        # Honor prenan on both paths: it is a leading-NaN mask, so applying it to
        # the TA-Lib output only ever adds NaNs (TA-Lib's own ~32-bar warmup is
        # already NaN, so the default prenan=3 is a no-op). This never swaps a
        # computed value the way a native-fallback would. Idempotent on the native
        # path (nb_mama already masks [:prenan]).
        mama_arr[:_prenan] = np.nan
        fama_arr[:_prenan] = np.nan

        if _offset != 0:
            mama_arr = np.roll(mama_arr, _offset)
            fama_arr = np.roll(fama_arr, _offset)
            if _offset > 0:
                mama_arr[:_offset] = np.nan
                fama_arr[:_offset] = np.nan
            else:
                mama_arr[_offset:] = np.nan
                fama_arr[_offset:] = np.nan

        n = len(np_close)
        return pl.Series([{mama_name: mama_arr[i], fama_name: fama_arr[i]} for i in range(n)])

    fields = [pl.Field(mama_name, pl.Float64), pl.Field(fama_name, pl.Float64)]

    return close_expr.map_batches(compute_mama, return_dtype=pl.Struct(fields)).alias("MAMA")
