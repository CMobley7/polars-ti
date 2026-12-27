# -*- coding: utf-8 -*-
# =============================================================================
# Polars CRSI (Connors RSI) Implementation
# =============================================================================
from fractions import Fraction

import numpy as np
import polars as pl
from numba import njit
from numpy.typing import NDArray

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._integer_momentum import integral_source
from polars_ti.utils._prefix import first_finite_index
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._rolling import rolling_ranks
from polars_ti.utils._validate import v_expr


@njit(cache=True)
def nb_consecutive_streak(close: np.ndarray) -> np.ndarray:
    """Numba: Count the days of the current run of rising (positive) or falling (negative) closes.

    An unchanged or unavailable price ends the run and resets the count to 0.
    """
    n = len(close)
    result = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        diff = close[i] - close[i - 1]
        if diff > 0:
            result[i] = max(result[i - 1], 0.0) + 1.0
        elif diff < 0:
            result[i] = min(result[i - 1], 0.0) - 1.0
    return result


@njit(cache=True)
def nb_percent_rank(close: np.ndarray, lookback: int) -> np.ndarray:
    """Numba: Calculate percent rank of daily returns over lookback period."""
    n = len(close)
    # Calculate daily returns
    returns = np.empty(n)
    if n == 0:
        return returns
    returns[0] = np.nan
    for i in range(1, n):
        returns[i] = (close[i] - close[i - 1]) / close[i - 1]
    return _rank_returns(returns, lookback)


@njit(cache=True)
def _rank_returns(returns: NDArray[np.float64], lookback: int) -> NDArray[np.float64]:
    n = len(returns)
    result = np.full(n, np.nan)
    # The first price has no return, so the first window starts one row later.
    first = 0
    while first < n and np.isnan(returns[first]):
        first += 1

    # Preserve the fixed lookback denominator: missing historical returns add
    # no comparisons but still occupy a window position in both implementations.
    # LLVM vectorizes the bounded scan; measured tree overhead dominates below
    # this crossover. Larger windows use logarithmic order statistics.
    if lookback <= 1024:
        for i in range(first + lookback, n):
            if np.isnan(returns[i]):
                continue
            count_less = 0
            for j in range(i - lookback, i):
                if not np.isnan(returns[j]) and returns[j] < returns[i]:
                    count_less += 1
            result[i] = (count_less / lookback) * 100.0
        return result
    less, _ = rolling_ranks(returns, returns, lookback)
    for i in range(first + lookback, n):
        if not np.isnan(returns[i]):
            result[i] = (less[i] / lookback) * 100.0
    return result


def _integer_streak(prices: list[int | None]) -> NDArray[np.float64]:
    streaks = [0.0] * len(prices)
    for row, (previous, current) in enumerate(zip(prices, prices[1:], strict=False), start=1):
        if current is None or previous is None or current == previous:
            continue
        run = streaks[row - 1]
        streaks[row] = max(run, 0.0) + 1.0 if current > previous else min(run, 0.0) - 1.0
    return np.array(streaks, dtype=np.float64)


def _integer_return_codes(prices: list[int | None]) -> NDArray[np.float64]:
    if not prices:
        return np.empty(0, dtype=np.float64)

    returns: list[Fraction | None] = [None]
    for previous, current in zip(prices, prices[1:], strict=False):
        if previous == 0:
            # The original prepass divides even before warmup or a missing price.
            raise ZeroDivisionError("division by zero")
        returns.append(None if previous is None or current is None else Fraction(current - previous, previous))

    # The existing rank engines need only strict order, ties and availability.
    distinct = sorted({value for value in returns if value is not None})
    codes = {value: index for index, value in enumerate(distinct)}
    return np.fromiter(
        (np.nan if value is None else codes[value] for value in returns), dtype=np.float64, count=len(returns)
    )


def crsi(
    close: IntoExpr,
    length_rsi: int = 3,
    length_streak: int = 2,
    length_rank: int = 100,
    scalar: float = 100.0,
    talib: bool = True,
    offset: int = 0,
) -> PlExpr:
    """Polars: Connors Relative Strength Index (CRSI)

    Integrates RSI, UpDown Streak RSI, and Percent Rank to evaluate
    overbought/oversold conditions.
    Formula: CRSI = (RSI(close) + RSI(streak) + PercentRank) / 3

    The streak counts the days of the current run: 1, 2, 3 for rising closes,
    -1, -2, -3 for falling ones and 0 for an unchanged close. PercentRank is the
    share of the previous ``length_rank`` one-day returns below the newest one,
    so the first value needs ``length_rank + 1`` earlier closes.

    Sources:
        https://www.qmatix.com/ConnorsRSI-Pullbacks-Guidebook.pdf (pp. 7-9)

    Args:
        close: Column name or pl.Expr for 'close' prices
        length_rsi: RSI period. Default: 3
        length_streak: Streak RSI period. Default: 2
        length_rank: Percent Rank lookback. Default: 100
        scalar: How much to magnify the RSI components. Default: 100.0
        talib: If True and TA-Lib installed, use TA-Lib for RSI. Default: True
        offset: Shift result. Default: 0

    Returns:
        pl.Expr: CRSI expression
    """
    from polars_ti.momentum.rsi import rsi

    close_expr = v_expr(close)
    _length_rank = length_rank

    # Compute the length of the current run as expression
    def compute_streak(s: pl.Series) -> pl.Series:
        arr = legacy_float_array(s)
        streak = _integer_streak(s.to_list()) if integral_source(s) else nb_consecutive_streak(arr)
        # The first price has no streak. A zero there would enter the start of the streak average.
        streak[: first_finite_index((arr,)) + 1] = np.nan
        return pl.Series(streak)

    streak_expr = close_expr.map_batches(compute_streak, return_dtype=pl.Float64)

    # Compute percent rank using Numba
    def compute_pr(s: pl.Series) -> pl.Series:
        if integral_source(s):
            return pl.Series(_rank_returns(_integer_return_codes(s.to_list()), _length_rank))
        arr = legacy_float_array(s)
        return pl.Series(nb_percent_rank(arr, _length_rank))

    pr_expr = close_expr.map_batches(compute_pr, return_dtype=pl.Float64)

    # Use pl_rsi for both RSI calculations (reuses existing RSI implementation)
    close_rsi_expr = rsi(close_expr, length=length_rsi, scalar=scalar, talib=talib, offset=0)
    streak_rsi_expr = rsi(streak_expr, length=length_streak, scalar=scalar, talib=talib, offset=0)

    # CRSI = (close_rsi + streak_rsi + percent_rank) / 3
    crsi_expr = (close_rsi_expr + streak_rsi_expr + pr_expr) / 3.0

    if offset != 0:
        crsi_expr = crsi_expr.shift(offset)

    return crsi_expr.alias(f"CRSI_{length_rsi}_{length_streak}_{length_rank}")
