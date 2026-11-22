# -*- coding: utf-8 -*-
import numpy as np
from numba import njit


@njit(cache=True)
def nb_vidya(close, abs_cmo, alpha, length):
    """Numba-optimized VIDYA calculation.

    State-dependent loop: each VIDYA value depends on previous VIDYA value.
    The recurrence is seeded at index ``length-1`` with the SMA of the first
    ``length`` closes (classic fork commit 1474768) instead of being left at 0;
    seeding from 0 produced a long, materially-wrong transient. Indices before
    ``length-1`` stay NaN.
    """
    m = close.size
    vidya = np.full(m, np.nan)
    if length - 1 < m:
        # SMA seed over the first `length` closes.
        vidya[length - 1] = close[:length].mean()

    for i in range(length, m):
        vidya[i] = alpha * abs_cmo[i] * close[i] + vidya[i - 1] * (1 - alpha * abs_cmo[i])
    return vidya


# =============================================================================
# Polars VIDYA Implementation
# =============================================================================
import numpy as np
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._prefix import run_after_prefix
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr


def vidya(
    close: IntoExpr,
    length: int = 14,
    drift: int = 1,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Variable Index Dynamic Average (VIDYA)

    Variable Index Dynamic Average (VIDYA) was developed by Tushar Chande.
    It is similar to an EMA but it has a dynamically adjusted lookback
    period dependent on relative price volatility as measured by CMO.

    Sources:
        https://www.tradingview.com/script/hdrf0fXV-Variable-Index-Dynamic-Average-VIDYA/

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: CMO period. Default: 14
        drift: Difference period for CMO. Default: 1
        talib: If True and TA-Lib available, uses TA-Lib for CMO. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: VIDYA expression for lazy evaluation
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    close_expr = v_expr(close)
    if close_expr is None:
        return None

    _length = length
    _drift = drift
    # TA-Lib CMO hardcodes drift=1; the native path computes the CMO momentum with
    # `.diff(_drift)`, so honor a non-default drift by falling through to native.
    _use_talib = Imports["talib"] and v_talib(talib) and drift == 1

    def compute_vidya(s: pl.Series) -> pl.Series:
        arr = legacy_float_array(s)
        n = len(arr)

        # Calculate alpha
        alpha = 2.0 / (_length + 1)

        # Calculate CMO
        if _use_talib:
            from talib import CMO

            cmo_vals = CMO(arr, _length) / 100.0  # Scale to 0-1
        else:
            # Classic fork (commit 1474768) inlines a rolling-sum CMO here — the
            # flat pos/neg window sums, NOT the standalone (Wilder-smoothed) CMO
            # indicator. Keep it inlined so VIDYA tracks the classic reference
            # regardless of the standalone cmo()'s smoothing convention.
            mom = pl.Series(arr).diff(_drift)
            pos = mom.clip(lower_bound=0)
            neg = mom.clip(upper_bound=0).abs()
            pos_sum = pos.rolling_sum(window_size=_length)
            neg_sum = neg.rolling_sum(window_size=_length)
            total = pos_sum + neg_sum
            cmo_col = pl.when(total != 0).then((pos_sum - neg_sum) / total).otherwise(None)
            cmo_vals = pl.select(cmo_col).to_series().to_numpy()  # already in [-1, 1]

        # Clamp |CMO| to [0, 1] and treat NaN as 0 so that ``alpha * abs_cmo``
        # stays in [0, alpha] and the recurrence is a stable convex combination
        # (a degenerate native CMO must not diverge VIDYA to +/-inf).
        abs_cmo = np.nan_to_num(np.clip(np.abs(cmo_vals), 0.0, 1.0)).astype(np.float64)

        # Use the shared Numba kernel (SMA-seeded; warmup stays NaN).
        result = run_after_prefix((arr, abs_cmo), lambda arrays: (nb_vidya(*arrays, alpha, _length),), valid_inputs=1)[
            0
        ]

        return pl.Series(result)

    result = close_expr.map_batches(compute_vidya, return_dtype=pl.Float64)

    # Apply offset
    if offset != 0:
        result = result.shift(offset)

    return result.alias(f"VIDYA_{length}")
