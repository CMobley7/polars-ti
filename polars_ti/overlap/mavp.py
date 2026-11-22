# -*- coding: utf-8 -*-
# =============================================================================
# Polars MAVP (Moving Average with Variable Period) Implementation
# =============================================================================
import numpy as np
import polars as pl
from numba import njit

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._order_stats import variable_mean
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr


@njit(cache=True)
def _nb_mavp(
    close: np.ndarray,
    periods: np.ndarray,
    min_period: int,
    max_period: int,
) -> np.ndarray:
    """Compute variable-window SMA with TA-Lib's max_period-1 warmup.

    Fractional periods truncate before clamping; NaN periods use min_period.
    Native missing-price windows recover locally, unlike TA-Lib's period-specific
    running sums. A compensated range-sum tree avoids rescanning each window.
    """
    return variable_mean(close, periods, min_period, max_period)


def mavp(
    close: IntoExpr,
    periods: IntoExpr,
    min_period: int = 2,
    max_period: int = 30,
    matype: int = 0,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Moving Average with Variable Period (MAVP)

    A moving average whose window length varies per bar according to the
    ``periods`` input. The native implementation supports ``matype=0`` (Simple
    Moving Average) only; other ``matype`` values require TA-Lib.

    Args:
        close: Column name or pl.Expr for 'close' prices
        periods: Column name or pl.Expr giving the per-bar period
        min_period: Minimum period clamp. Default: 2
        max_period: Maximum period clamp. Default: 30
        matype: TA-Lib MA type. Default: 0 (SMA). Non-zero requires TA-Lib.
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: MAVP expression aliased ``MAVP_{min_period}_{max_period}``

    Raises:
        ValueError: If ``matype != 0`` and TA-Lib is not available/enabled, as
            the native kernel only implements the Simple Moving Average.
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    close_expr = v_expr(close)
    periods_expr = v_expr(periods)
    if close_expr is None or periods_expr is None:
        return None

    _use_talib = Imports["talib"] and v_talib(talib)
    _min = min_period
    _max = max_period
    _matype = matype

    if not _use_talib and matype != 0:
        raise ValueError(
            "mavp: native implementation supports matype=0 (SMA) only; enable TA-Lib for other matype values"
        )

    def compute_mavp(s: pl.Series) -> pl.Series:
        df = s.struct.unnest()
        c = legacy_float_array(df["_c"])
        p = legacy_float_array(df["_p"])
        if _use_talib:
            from talib import MAVP as TALIB_MAVP

            return pl.Series(TALIB_MAVP(c, p, minperiod=_min, maxperiod=_max, matype=_matype))
        return pl.Series(_nb_mavp(c, p, _min, _max))

    struct_expr = pl.struct(close_expr.alias("_c"), periods_expr.alias("_p"))
    mavp_expr = struct_expr.map_batches(compute_mavp, return_dtype=pl.Float64)

    if offset != 0:
        mavp_expr = mavp_expr.shift(offset)

    return mavp_expr.alias(f"MAVP_{min_period}_{max_period}")
