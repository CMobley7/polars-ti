# -*- coding: utf-8 -*-
# =============================================================================
# Polars MSW (Mesa Sine Wave) Implementation
# =============================================================================
import numpy as np
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._rolling import rolling_extreme, rolling_sum
from polars_ti.utils._validate import v_expr, v_pos_int


@njit(cache=True)
def nb_msw(arr: np.ndarray, period: int):
    """Compute rolling-DFT Mesa Sine Wave with continuous nonzero-vector phase."""
    pi = np.pi
    tpi = 2.0 * pi
    size = len(arr)
    sine = np.full(size, np.nan)
    lead = np.full(size, np.nan)

    if period > size:
        # Window larger than the data -> no full cycle exists, so the output is
        # all NaN. Return before allocating the O(period) basis vectors, which on
        # an absurd period (e.g. 1e9) would exhaust memory / hang.
        return sine, lead

    # Precompute cos/sin basis vectors
    cos_arr = np.empty(period)
    sin_arr = np.empty(period)
    for j in range(period):
        cos_arr[j] = np.cos(tpi * j / period)
        sin_arr[j] = np.sin(tpi * j / period)

    real = imaginary = 0.0
    rotation_real = np.cos(tpi / period)
    rotation_imaginary = np.sin(tpi / period)
    finite = np.isfinite(arr)
    clean = np.where(finite, arr, 0.0)
    invalid = rolling_sum((~finite).astype(np.float64), period)
    spread = rolling_extreme(clean, period, True)[0] - rolling_extreme(clean, period, False)[0]
    state_magnitude = 0.0
    flat_run = 0
    for i in range(size):
        flat_run = flat_run + 1 if i and clean[i] == clean[i - 1] else 1
        if i < period:
            continue
        if i % period == 0 or state_magnitude > 256 * spread[i]:
            real = imaginary = 0.0
            state_magnitude = spread[i]
            for j in range(period):
                centered = clean[i - j] - clean[i]
                real += centered * cos_arr[j]
                imaginary += centered * sin_arr[j]
        else:
            previous_real = real
            change = clean[i] - clean[i - period]
            real = change + rotation_real * real - rotation_imaginary * imaginary
            imaginary = rotation_imaginary * previous_real + rotation_real * imaginary
            state_magnitude = max(state_magnitude, abs(change), spread[i])
        if invalid[i]:
            continue
        rp = real
        ip = imaginary
        # Center nonflat windows before a direct rebuild: the DC term is zero
        # mathematically but its rounded residual can dominate a small cycle.
        uncertainty = 64 * np.finfo(np.float64).eps * period * period * state_magnitude
        flat = flat_run >= period
        if flat or np.hypot(rp, ip) <= uncertainty:
            rp = ip = 0.0
            baseline = 0.0 if flat else arr[i]
            for j in range(period):
                centered = arr[i - j] - baseline
                rp += centered * cos_arr[j]
                ip += centered * sin_arr[j]
        if not np.isfinite(rp) or not np.isfinite(ip):
            continue

        if flat:
            # Preserve Tulip's historical phase only for exactly constant windows.
            phase = np.arctan(ip / rp) if abs(rp) > 0.001 else -pi if ip < 0 else pi
            if rp < 0.0:
                phase += pi
        elif rp == 0.0 and ip == 0.0:
            phase = pi
        else:
            phase = np.arctan2(ip, rp)
        phase += pi / 2.0
        if phase < 0.0:
            phase += tpi
        if phase > tpi:
            phase -= tpi

        sine[i] = np.sin(phase)
        lead[i] = np.sin(phase + pi / 4.0)

    return sine, lead


def msw(
    close: IntoExpr,
    period: int = 5,
    offset: int = 0,
) -> PlExpr:
    """Polars: Mesa Sine Wave (MSW)

    Identifies cycles using a DFT-based approach from Ehlers (2001).
    Returns two oscillator series: sine and lead (sine + 45 degrees).

    Sources:
        Tulip Indicators: https://tulipindicators.org/msw
        Ehlers, John F. (2001) Rocket Science For Traders

    Args:
        close: Column name or pl.Expr for 'close' prices.
        period: Lookback period. Default: 5
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: Struct expression with fields:
            - sine:     sin(phase)
            - lead:     sin(phase + 45 degrees)
    """
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    _period = v_pos_int(period, "period")
    _offset = offset

    def _compute(s: pl.Series) -> pl.Series:
        arr = legacy_float_array(s)
        sine_arr, lead_arr = nb_msw(arr, _period)
        return pl.DataFrame(
            {
                "sine": sine_arr,
                "lead": lead_arr,
            }
        ).to_struct(f"MSW_{_period}")

    result_expr = close_expr.map_batches(
        _compute,
        return_dtype=pl.Struct(
            [
                pl.Field("sine", pl.Float64),
                pl.Field("lead", pl.Float64),
            ]
        ),
    )

    if _offset != 0:
        result_expr = result_expr.shift(_offset)

    return result_expr.alias(f"MSW_{period}")
