# -*- coding: utf-8 -*-
# =============================================================================
# Polars UI Implementation (Pure Composition)
# =============================================================================
from math import frexp, isfinite, ldexp
from numbers import Real

import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.utils._movement import movement_integer, movement_result
from polars_ti.utils._price import integral_prices
from polars_ti.utils._rolling import rolling_window_sum
from polars_ti.utils._validate import v_expr


def _ulcer_rms(squares: pl.Expr, close: pl.Expr, length: int, everget: bool, *, talib: bool = True) -> pl.Expr:
    if everget:
        from polars_ti.overlap.sma import sma

        reduced = sma(squares, length=length, talib=talib)
    else:
        # A sum that subtracts outgoing squares can end below zero or keep a
        # residue where no drawdown is left. This one only adds the active window.
        reduced = rolling_window_sum(squares, length, scalar_inputs=(close,))
    return (reduced / pl.lit(length)).sqrt()


def ui(
    close: IntoExpr,
    length: int = 14,
    scalar: float = 100.0,
    everget: bool = False,
    offset: int = 0,
    *,
    talib: bool = True,
) -> pl.Expr:
    """Polars: Ulcer Index (UI)

    Pure composition using pl_sma and native rolling functions.

    The Ulcer Index measures downside volatility using the Quadratic Mean.

    Sources:
        https://library.tradingtechnologies.com/trade/chrt-ti-ulcer-index.html
        https://en.wikipedia.org/wiki/Ulcer_index

    Args:
        close: Column name or pl.Expr for 'close'
        length: The period. Default: 14
        scalar: Scale factor. Default: 100.0
        everget: Use TradingView's Everget SMA instead of SUM. Default: False
        offset: Shift result by N periods. Default: 0
        talib: If True and TA-Lib installed, uses TA-Lib for Everget SMA when
            everget=True. Default: True

    Returns:
        pl.Expr: UI expression
    """
    close_expr = v_expr(close)

    if close_expr is None:
        return None

    # Highest close over rolling window. Require a full window (min_samples=length)
    # to match the baseline first-valid index; a partial-window max systematically
    # understates the early Ulcer Index values.
    highest_close = close_expr.rolling_max(window_size=length, min_samples=length)

    # Downside = scalar * (close - highest) / highest
    downside = pl.lit(scalar) * (close_expr - highest_close) / highest_close
    eligible = integral_prices(close_expr)
    peak = movement_integer(highest_close, eligible)
    difference = (movement_integer(close_expr, eligible) - peak).cast(pl.Float64)
    exact = pl.lit(scalar) * difference / peak
    squares = movement_result(eligible, exact * exact, downside * downside)
    result = _ulcer_rms(squares, close_expr, length, everget, talib=talib)

    scale = float(scalar) if isinstance(scalar, Real) else float("nan")
    # Eligible differences and nonsingular ratios are bounded by 2**64.
    # Below this threshold their scaled squares leave ample room for the sum.
    if isfinite(scale) and abs(scale) > 2.0**400:
        mantissa, exponent = frexp(scale)
        normalized = pl.lit(mantissa) * difference / peak
        adjusted = _ulcer_rms(normalized * normalized, close_expr, length, everget, talib=talib)
        if exponent == 1024:
            adjusted = adjusted * 2.0
            exponent -= 1
        adjusted = adjusted * ldexp(1.0, exponent)
        # Preserve finite results from the ordinary multiply/divide/square order.
        result = movement_result(eligible & result.is_not_null() & ~result.is_finite(), adjusted, result)

    # Apply offset
    if offset != 0:
        result = result.shift(offset)

    _name = f"UI{'' if not everget else 'e'}_{length}"
    return result.alias(_name)
