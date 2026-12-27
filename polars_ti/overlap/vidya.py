# -*- coding: utf-8 -*-
import numpy as np
import polars as pl
from numba import njit
from numpy.typing import NDArray

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._prefix import run_after_prefix
from polars_ti.utils._price import c_price_array, legacy_float_array
from polars_ti.utils._validate import v_expr


@njit(cache=True)
def nb_vidya(
    close: NDArray[np.float64], abs_cmo: NDArray[np.float64], alpha: float, length: int, drift: int = 1
) -> NDArray[np.float64]:
    """Seed with the last complete close mean before the first eligible CMO.

    Undefined CMO values arrive as zero weights. Indices before the seed
    remain NaN. Nonpositive and unit drifts retain the original seed index.
    """
    size = close.size
    vidya = np.full(size, np.nan)
    if not 0 < length <= size:
        return vidya

    window = np.intp(length)
    seed = window - 1
    if drift > 1:
        # Bound the delay before converting a possibly unsigned count to an index.
        if drift > size - window + 1:
            return vidya
        seed += np.intp(drift) - 1

    vidya[seed] = close[seed - window + 1 : seed + 1].mean()
    for i in range(seed + 1, size):
        vidya[i] = alpha * abs_cmo[i] * close[i] + vidya[i - 1] * (1 - alpha * abs_cmo[i])
    return vidya


def _native_momentum(prices: pl.Series, drift: int | pl.Expr) -> tuple[pl.Series, int]:
    if type(drift) is int:
        return prices.diff(drift), drift

    if isinstance(drift, str):
        lag = pl.col(drift)
    else:
        lag = drift if isinstance(drift, pl.Expr) else pl.lit(drift)

    frame = prices.to_frame()
    # Plan native diff first so invalid projections fail before evaluating lag.
    frame.lazy().select_seq(pl.col(prices.name).diff(lag)).collect_schema()
    try:
        # Check the materialized result before casting to preserve strict
        # conversion and reject malformed scalar callbacks without a retry.
        resolved = frame.select(lag)
        if resolved.width != 1:
            raise pl.exceptions.ShapeError("VIDYA lag must resolve to exactly one column")
        if resolved.height != 1:
            raise pl.exceptions.ComputeError("n must be a single value.")
        effective_drift = resolved.to_series().cast(pl.Int64).item()
    except (pl.exceptions.InvalidOperationError, pl.exceptions.ShapeError):
        # Let diff keep its original diagnostic for invalid lag values or shapes.
        prices.diff(drift)
        raise

    return prices.diff(effective_drift), effective_drift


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

    TA-Lib starts the average from the first close and prints it once the CMO
    window is complete. The native route starts one bar earlier, with the mean
    of the last ``length`` closes before the first structurally eligible CMO
    window at positive drift, counting from the first finite close. Both follow
    the same recursion afterwards, so they approach each other only as fast as
    the price moves in one direction.

    Sources:
        https://www.tradingview.com/script/hdrf0fXV-Variable-Index-Dynamic-Average-VIDYA/

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: CMO period. Default: 14
        drift: Difference period for CMO. The native route uses the integer
            lag resolved by Polars. Default: 1
        talib: If True and TA-Lib available, uses TA-Lib's VIDYA at drift 1. Default: True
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
    # TA-Lib measures one-bar changes only, so another drift stays native.
    _use_talib = Imports["talib"] and v_talib(talib) and drift == 1

    def compute_vidya(s: pl.Series) -> pl.Series:
        arr = legacy_float_array(s)

        if _use_talib:
            from talib import VIDYA

            return pl.Series(c_price_array(VIDYA, (arr,), timeperiod=_length, cmoperiod=_length))

        # Calculate alpha
        alpha = 2.0 / (_length + 1)

        # Classic fork (commit 1474768) inlines a rolling-sum CMO here — the
        # flat pos/neg window sums, NOT the standalone (Wilder-smoothed) CMO
        # indicator. Keep it inlined so VIDYA tracks the classic reference
        # regardless of the standalone cmo()'s smoothing convention.
        mom, effective_drift = _native_momentum(pl.Series(arr), _drift)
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
        result = run_after_prefix(
            (arr, abs_cmo), lambda arrays: (nb_vidya(*arrays, alpha, _length, effective_drift),), valid_inputs=1
        )[0]

        return pl.Series(result)

    result = close_expr.map_batches(compute_vidya, return_dtype=pl.Float64)

    # Apply offset
    if offset != 0:
        result = result.shift(offset)

    return result.alias(f"VIDYA_{length}")
