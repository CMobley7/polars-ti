# -*- coding: utf-8 -*-
# =============================================================================
# Polars SUPERTREND Implementation (pl_hl2 + pl_atr composition)
# =============================================================================
import numpy as np
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr
from polars_ti.overlap.hl2 import hl2
from polars_ti.utils._prefix import first_finite_index
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr
from polars_ti.volatility.atr import atr


@njit(cache=True)
def nb_supertrend_bands(close: np.ndarray, lb: np.ndarray, ub: np.ndarray, length: int) -> tuple:
    """Numba kernel for recursive Supertrend band preservation logic."""
    m = len(close)

    dir_ = np.ones(m, dtype=np.int64)
    trend = np.zeros(m, dtype=np.float64)
    long = np.empty(m, dtype=np.float64)
    short = np.empty(m, dtype=np.float64)
    long[:] = np.nan
    short[:] = np.nan

    # Make copies so we can modify in-place
    lb = lb.copy()
    ub = ub.copy()

    for i in range(1, m):
        if close[i] > ub[i - 1]:
            dir_[i] = 1
        elif close[i] < lb[i - 1]:
            dir_[i] = -1
        else:
            dir_[i] = dir_[i - 1]

        # Band preservation logic (TradingView style)
        if lb[i] < lb[i - 1] and close[i - 1] >= lb[i - 1]:
            lb[i] = lb[i - 1]
        if ub[i] > ub[i - 1] and close[i - 1] <= ub[i - 1]:
            ub[i] = ub[i - 1]

        if dir_[i] > 0:
            trend[i] = lb[i]
            long[i] = lb[i]
        else:
            trend[i] = ub[i]
            short[i] = ub[i]

    if m:
        trend[0] = np.nan
    return trend, dir_, long, short


def supertrend(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    length: int = 7,
    multiplier: float = 3.0,
    mamode: str = "rma",
    talib: bool = True,
    offset: int = 0,
    atr_length: int | None = None,
    atr_mamode: str | None = None,
) -> pl.Expr:
    """Polars: Supertrend - uses HL2 and ATR composition.

    Returns struct with SUPERT, SUPERTd, SUPERTl, SUPERTs.

    Args:
        high: Column name or pl.Expr for 'high'
        low: Column name or pl.Expr for 'low'
        close: Column name or pl.Expr for 'close'
        length: ATR period. Default: 7
        multiplier: Band distance multiplier. Default: 3.0
        mamode: MA type for ATR ('rma', 'sma', 'ema'). Default: 'rma'
        offset: Shift result by N periods. Default: 0
        atr_length: ATR period override (OLD pandas-ta ``atr_length``). When
            None, defaults to ``length``. Default: None
        atr_mamode: MA type for the internal ATR (OLD pandas-ta ``atr_mamode``).
            When None, defaults to ``mamode`` (i.e. 'rma'). Default: None

    Returns:
        pl.Expr: Struct with SUPERT, SUPERTd, SUPERTl, SUPERTs
    """
    _props = f"_{length}_{multiplier}"
    _length = length
    _multiplier = multiplier
    _offset = offset
    _atr_length = atr_length if atr_length is not None else length
    _atr_mamode = atr_mamode if atr_mamode is not None else mamode

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    # A prior close before the first complete candle must not seed its true range.
    started = (high_expr.is_finite() & low_expr.is_finite() & close_expr.is_finite()).fill_null(False).cum_max()
    high_expr = pl.when(started).then(high_expr).otherwise(None)
    low_expr = pl.when(started).then(low_expr).otherwise(None)
    close_expr = pl.when(started).then(close_expr).otherwise(None)

    # Use pl_hl2 and pl_atr composition!
    hl2_expr = hl2(high_expr, low_expr, talib=talib)
    atr_expr = atr(high_expr, low_expr, close_expr, length=_atr_length, mamode=_atr_mamode, talib=talib)

    def compute_supertrend(struct: pl.Series) -> pl.Series:
        df = struct.struct.unnest()
        close_arr = legacy_float_array(df["_close"])
        hl2_arr = df["_hl2"].to_numpy().astype(np.float64)
        atr_arr = df["_atr"].to_numpy().astype(np.float64)

        # Compute basic bands
        lb = hl2_arr - _multiplier * atr_arr
        ub = hl2_arr + _multiplier * atr_arr

        # Numba for recursive band logic only
        trend, dir_, long, short = nb_supertrend_bands(close_arr, lb, ub, _length)
        dir_f = dir_.astype(np.float64)
        dir_f[: first_finite_index((close_arr, hl2_arr, atr_arr))] = np.nan

        if _offset != 0:
            for arr in [trend, dir_f, long, short]:
                arr[:] = np.roll(arr, _offset)
                if _offset > 0:
                    arr[:_offset] = np.nan
                else:
                    arr[_offset:] = np.nan

        return pl.DataFrame(
            {
                f"SUPERT{_props}": trend,
                f"SUPERTd{_props}": dir_f,
                f"SUPERTl{_props}": long,
                f"SUPERTs{_props}": short,
            }
        ).to_struct(f"SUPERT{_props}")

    fields = [
        pl.Field(f"SUPERT{_props}", pl.Float64),
        pl.Field(f"SUPERTd{_props}", pl.Float64),
        pl.Field(f"SUPERTl{_props}", pl.Float64),
        pl.Field(f"SUPERTs{_props}", pl.Float64),
    ]

    return (
        pl.struct(
            [
                close_expr.alias("_close"),
                hl2_expr.alias("_hl2"),
                atr_expr.alias("_atr"),
            ]
        )
        .map_batches(compute_supertrend, return_dtype=pl.Struct(fields))
        .alias(f"SUPERT{_props}")
    )
