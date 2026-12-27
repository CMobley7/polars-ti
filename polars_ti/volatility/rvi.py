# -*- coding: utf-8 -*-
# =============================================================================
# Polars RVI Implementation
# =============================================================================
from functools import partial

import numpy as np
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.utils._gap_restart import run_finite_spans
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._rolling import rolling_standard_deviation
from polars_ti.utils._validate import v_expr

# TA-Lib's default. Dorsey's index measures the deviation over 10 candles,
# whatever the period of the smoothing.
_TALIB_DEVIATION_PERIOD = 10


def _rolling_std(arr: np.ndarray, length: int, ddof: int) -> np.ndarray:
    """Compute rolling sample deviation with centered compensated moments."""
    if length <= ddof:
        return np.full(len(arr), np.nan)
    return rolling_standard_deviation(arr, length, ddof)


def _dispatch_ma(arr: np.ndarray, mamode: str, length: int, talib: bool) -> np.ndarray:
    """Smooth *arr* with the requested MA via the shared ``ma()`` dispatcher.

    The MA is applied from the first valid (non-NaN) index onward, mirroring the
    stoch/trama native-mamode handling, so every MA type supported by ``ma()``
    works for RVI's averaging step.
    """
    from polars_ti.ma import ma

    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.flatnonzero(~np.isnan(arr))
    if valid.size == 0:
        return out
    start = int(valid[0])
    sub = arr[start:]
    smoothed = pl.DataFrame({"_c": sub}).select(ma(mamode, "_c", length=length, talib=talib)).to_series().to_numpy()
    out[start:] = smoothed
    return out


def _pl_rvi_single(
    arr: np.ndarray,
    length: int,
    scalar: float,
    mamode: str | None,
    drift: int,
    talib: bool = True,
) -> np.ndarray:
    """Core RVI computation on a NumPy array.

    Without a mamode, TA-Lib's ``RVI`` where it covers the setting. Otherwise our
    formula, which mirrors OLD pandas-ta ``_rvi``:
        std = stdev(source, length)
        pos, neg = unsigned_differences(source, drift)
        pos_avg = ma(mode, pos * std, length)
        neg_avg = ma(mode, neg * std, length)
        rvi = scalar * pos_avg / (pos_avg + neg_avg)

    Honours ``talib`` (Decision 4): with TA-Lib available and ``talib=True``,
    ``stdev`` is TA-Lib ``STDDEV`` (population, ddof=0) and the averaging MA is
    the TA-Lib EMA/SMA — matching the OLD library's talib-mode output. Native
    mode uses ddof=1 std and the pandas ``ewm`` EMA seed.
    """
    from polars_ti.maps import Imports
    from polars_ti.overlap.ema import _ema_numba

    n = len(arr)
    if n == 0 or length < 1:
        return np.full(n, np.nan)
    use_talib = bool(talib) and Imports["talib"]

    if mamode is None and use_talib and drift == 1:
        from talib import RVI

        # C alone repeats its last value on a missing price and has no right one after it.
        index = run_finite_spans(arr, 1, partial(RVI, timeperiod=length, stddevperiod=_TALIB_DEVIATION_PERIOD))
        return index * (scalar / 100.0)

    if length < 2:
        return np.full(n, np.nan)

    if use_talib:
        from talib import STDDEV

        std_arr = STDDEV(arr, length)  # population std (ddof=0)
    else:
        std_arr = _rolling_std(arr, length, ddof=1)

    # unsigned_differences: diff is NaN-filled to 0 at the first bar.
    diff = np.zeros(n, dtype=np.float64)
    if drift < n:
        diff[drift:] = arr[drift:] - arr[:-drift]
        diff[:drift] = 0.0
    pos = (diff > 0).astype(np.float64)
    neg = (diff < 0).astype(np.float64)

    pos_std = pos * std_arr
    neg_std = neg * std_arr

    _mamode = (mamode or "ema").lower()
    if _mamode in ("sma", "ema"):
        # Fast paths preserved byte-for-byte so the default (ema) output is
        # unchanged versus the pre-dispatch implementation.
        if use_talib:
            from talib import EMA, SMA

            if _mamode == "sma":
                pos_avg, neg_avg = SMA(pos_std, length), SMA(neg_std, length)
            else:
                pos_avg, neg_avg = EMA(pos_std, length), EMA(neg_std, length)
        elif _mamode == "sma":
            from polars_ti.momentum.ppo import _sma_numba_ppo

            pos_avg = _sma_numba_ppo(pos_std, length)
            neg_avg = _sma_numba_ppo(neg_std, length)
        else:
            # Native EMA seeded from the first valid value (pandas ewm).
            pos_avg = _ema_numba(pos_std, length, False, False)
            neg_avg = _ema_numba(neg_std, length, False, False)
    else:
        # All other MA types route through the shared ``ma()`` dispatcher,
        # mirroring OLD pandas-ta ``ma(mode, pos_std, length=length)`` (and the
        # trama/stoch native-mamode fixes). Without this branch non-sma/ema
        # modes silently fell back to EMA.
        pos_avg = _dispatch_ma(pos_std, _mamode, length, use_talib)
        neg_avg = _dispatch_ma(neg_std, _mamode, length, use_talib)

    denom = pos_avg + neg_avg
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(denom != 0, scalar * pos_avg / denom, np.nan)
    return result


def rvi(
    close: IntoExpr,
    high: IntoExpr | None = None,
    low: IntoExpr | None = None,
    length: int = 14,
    scalar: float = 100.0,
    refined: bool = False,
    thirds: bool = False,
    mamode: str | None = None,
    drift: int = 1,
    talib: bool = True,
    offset: int = 0,
) -> pl.Expr:
    """Polars: Relative Volatility Index (RVI)

    RVI adds up standard deviations based on price direction (unlike RSI
    which adds up price changes).

    There are two formulas, and mamode chooses between them:

    - Left out (None), with drift=1, talib=True and TA-Lib installed: TA-Lib's
      RVI, which follows Dorsey. It smooths the standard deviations of 10 candles
      with Wilder's average over ``length``. A length of 1 is allowed.
    - Given, or with talib=False, or without TA-Lib: the formula of pandas-ta. It
      uses ``length`` for both the deviation and the chosen average, and needs a
      length of at least 2.

    So the default gives other numbers on a system without TA-Lib. Pass
    mamode="ema" for the same formula everywhere.

    Sources:
        Donald Dorsey, "The Relative Volatility Index", Technical Analysis of
        Stocks & Commodities 11:6 (June 1993)
        https://www.tradingview.com/support/solutions/43000594684-relative-volatility-index/

    Args:
        close: Column name or pl.Expr for 'close'
        high: Column name or pl.Expr for 'high' (for refined/thirds mode)
        low: Column name or pl.Expr for 'low' (for refined/thirds mode)
        length: The period. Default: 14
        scalar: Scale factor. Default: 100.0
        refined: Average of RVI(high) and RVI(low). Default: False
        thirds: Average of high, low, and close. Default: False
        mamode: MA type of our formula. Default: None, which means TA-Lib's RVI,
            or 'ema' where our formula is used
        drift: The diff period. Other values than 1 use our formula. Default: 1
        talib: If True and TA-Lib installed, uses TA-Lib's RVI, or with a given
            mamode TA-Lib's STDDEV and averages. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: RVI expression
    """
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    _length = length
    _scalar = scalar
    _drift = drift
    _mamode = mamode
    _refined = refined
    _thirds = thirds
    _talib = talib

    if refined or thirds:
        high_expr = v_expr(high)
        low_expr = v_expr(low)

        def compute_refined(s: pl.Series) -> pl.Series:
            df = s.struct.unnest()
            c_arr = legacy_float_array(df["close"])
            h_arr = legacy_float_array(df["high"])
            l_arr = legacy_float_array(df["low"])

            high_rvi = _pl_rvi_single(h_arr, _length, _scalar, _mamode, _drift, _talib)
            low_rvi = _pl_rvi_single(l_arr, _length, _scalar, _mamode, _drift, _talib)

            if _thirds:
                close_rvi = _pl_rvi_single(c_arr, _length, _scalar, _mamode, _drift, _talib)
                result = (high_rvi + low_rvi + close_rvi) / 3.0
            else:
                result = 0.5 * (high_rvi + low_rvi)

            return pl.Series(result)

        struct_expr = pl.struct(close=close_expr, high=high_expr, low=low_expr)
        result = struct_expr.map_batches(compute_refined, return_dtype=pl.Float64)
        _mode = "r" if refined else "t"
    else:

        def compute_simple(s: pl.Series) -> pl.Series:
            arr = legacy_float_array(s)
            return pl.Series(_pl_rvi_single(arr, _length, _scalar, _mamode, _drift, _talib))

        result = close_expr.map_batches(compute_simple, return_dtype=pl.Float64)
        _mode = ""

    if offset != 0:
        result = result.shift(offset)

    return result.alias(f"RVI{_mode}_{length}")
