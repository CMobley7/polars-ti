# -*- coding: utf-8 -*-
# =============================================================================
# Polars RMI (Relative Momentum Index) Implementation
# =============================================================================
from math import isfinite
from numbers import Real

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.maps import Imports
from polars_ti.utils._integer_momentum import movement_average, price_changes, scaled_share
from polars_ti.utils._movement import movement_result
from polars_ti.utils._price import finite_observation
from polars_ti.utils._rmi_midpoint import native_integer_midpoint_score
from polars_ti.utils._validate import v_expr, v_talib


def rmi(
    close: IntoExpr,
    length: int = 14,
    momentum: int = 5,
    scalar: float = 100.0,
    mamode: str = "rma",
    offset: int = 0,
    *,
    talib: bool = True,
) -> PlExpr:
    """Polars: Relative Momentum Index (RMI)

    RMI is a momentum oscillator similar to RSI, but measures momentum
    over multiple periods instead of single-period price changes.

    Sources:
        https://www.investopedia.com/terms/r/relative_momentum_index.asp

    Calculation:
        momentum_change = close.diff(momentum)
        gain = momentum_change.clip(lower=0)
        loss = (-momentum_change).clip(lower=0)
        avg_gain = ma(mamode, gain, length)
        avg_loss = ma(mamode, loss, length)
        RMI = 100 - (100 / (1 + avg_gain / avg_loss))

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Smoothing period. Default: 14
        momentum: Lookback period for momentum change. Default: 5
        scalar: Multiplication factor. Default: 100
        mamode: MA type for smoothing. Default: 'rma' (Wilder's)
        offset: Shift result by N periods. Default: 0
        talib: If True and TA-Lib installed, uses TA-Lib for gain/loss moving
            averages. Default: True

    Returns:
        pl.Expr: RMI expression for lazy evaluation
    """
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    # Momentum-based price changes (positive = gain, negative = loss)
    integral, legacy, exact = price_changes(close_expr, momentum)
    avg_gain_expr = movement_average(
        legacy.clip(lower_bound=0.0), exact.clip(lower_bound=0), integral, mamode, length, talib=talib
    )
    avg_loss_expr = movement_average(
        (-legacy).clip(lower_bound=0.0), (0 - exact).clip(lower_bound=0), integral, mamode, length, talib=talib
    )

    # RMI = scalar - (scalar / (1 + avg_gain / avg_loss))
    rs_expr = avg_gain_expr / avg_loss_expr
    historical_quotient = scalar / (1 + rs_expr)
    rmi_expr = scalar - historical_quotient
    use_talib = Imports["talib"] and v_talib(talib)
    native_midpoint = isinstance(mamode, str) and mamode.lower() == "midpoint" and not (use_talib and length > 1)
    # A selector around native MIDPOINT's final subtraction would change
    # the Float32 materialization or the grouped and shifted evaluation.
    if not native_midpoint and isinstance(scalar, Real) and isfinite(scalar) and scalar != 0:
        positive = (
            integral
            & finite_observation(avg_gain_expr)
            & finite_observation(avg_loss_expr)
            & (avg_gain_expr > 0)
            & (avg_loss_expr > 0)
        )
        stable = scaled_share(avg_gain_expr, avg_gain_expr + avg_loss_expr, scalar, positive)
        rmi_expr = movement_result(positive, stable, rmi_expr)

    if native_midpoint and not use_talib and type(mamode) is str:
        rmi_expr = native_integer_midpoint_score(exact, integral, historical_quotient, rmi_expr, length, scalar)

    if offset != 0:
        rmi_expr = rmi_expr.shift(offset)

    return rmi_expr.alias(f"RMI_{length}_{momentum}")
