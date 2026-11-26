# -*- coding: utf-8 -*-
# =============================================================================
# Polars RSI (Relative Strength Index) Implementation
# =============================================================================
from math import copysign, frexp, isfinite
from numbers import Real

import numpy as np
import polars as pl
from numpy.typing import NDArray

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._derived_ma import _first_observed
from polars_ti.utils._integer_momentum import movement_average, price_changes, scaled_share
from polars_ti.utils._price import c_price_array, legacy_float_array
from polars_ti.utils._talib_lookback import c_unstable_bars, retained_c_updates
from polars_ti.utils._validate import v_expr, v_pos_int

_PRICE_UNIT_SHIFT = 1074


def _price_units(price: int | float | None) -> int | None:
    """Represent a finite price in units of the smallest positive binary64."""
    if price is None:
        return None
    if isinstance(price, int):
        return price << _PRICE_UNIT_SHIFT
    if not isfinite(price):
        return None
    numerator, denominator = price.as_integer_ratio()
    return numerator << (_PRICE_UNIT_SHIFT + 1 - denominator.bit_length())


def _directional_score(gained: bool, lost: bool, scalar: float) -> float:
    if gained:
        return scalar
    return 0.0 if lost else scalar / 2


def _wilder_values(prices: list[int | float | None], length: int, scalar: float) -> list[float]:
    """Evaluate exact Wilder seeds and bound the error after long recurrences."""
    result = [np.nan] * len(prices)
    scale_numerator, scale_denominator = abs(scalar).as_integer_ratio()
    scale_resolution = _PRICE_UNIT_SHIFT + frexp(scalar)[1] if scalar else 0
    precision_bits = max(53, scale_resolution) + length.bit_length() + 5
    fixed_unit = 1 << precision_bits
    decay_numerator = length - 1

    previous: int | None = None
    exact_denominator: int | None = 1
    gain = loss = changes = 0
    saw_gain = saw_loss = False
    score = np.nan

    for row, price in enumerate(prices):
        units = _price_units(price)
        if units is None:
            previous = None
            exact_denominator = 1
            gain = loss = changes = 0
            saw_gain = saw_loss = False
            score = np.nan
            continue
        if previous is None:
            previous = units
            continue

        change = units - previous
        previous = units
        if length == 1:
            result[row] = _directional_score(change > 0, change < 0, scalar)
            continue

        rise, fall = max(change, 0), max(-change, 0)
        saw_gain = saw_gain or rise > 0
        saw_loss = saw_loss or fall > 0
        seeding = changes < length
        if seeding:
            gain += rise
            loss += fall
            changes += 1
            if changes < length:
                continue
        elif exact_denominator is None:
            gain = (decay_numerator * gain) // length + (rise << precision_bits)
            loss = (decay_numerator * loss) // length + (fall << precision_bits)
        else:
            exact_denominator *= length
            gain = decay_numerator * gain + rise * exact_denominator
            loss = decay_numerator * loss + fall * exact_denominator

        # A flat after seeding ages both components while retaining the last score bits.
        if seeding or change:
            if saw_gain and saw_loss:
                # The common state denominator cancels before the single Float64 rounding.
                magnitude = (scale_numerator * gain) / (scale_denominator * (gain + loss))
                score = copysign(magnitude, scalar)
            else:
                score = _directional_score(saw_gain, saw_loss, scalar)
        result[row] = score

        # Publish the crossing row exactly. Subsequently each component's error
        # stays below length / fixed_unit in original price units under Wilder decay.
        if exact_denominator is not None and exact_denominator > fixed_unit:
            gain = (gain << precision_bits) // exact_denominator
            loss = (loss << precision_bits) // exact_denominator
            exact_denominator = None

    return result


def _wilder_scale(scalar: float) -> float:
    if isinstance(scalar, (bool, np.bool_, np.timedelta64)) or not isinstance(scalar, Real):
        raise TypeError("Wilder RSI scalar must be a real number")
    try:
        scale = float(scalar)
    except OverflowError as error:
        raise ValueError("Wilder RSI scalar must be finite in Float64") from error
    if not isfinite(scale):
        raise ValueError("Wilder RSI scalar must be finite in Float64")
    return scale


def _wilder_expr(close: pl.Expr, length: int, scalar: float) -> pl.Expr:
    def compute_wilder(prices: pl.Series) -> pl.Series:
        if length >= len(prices):
            return pl.Series([np.nan] * len(prices), dtype=pl.Float64)
        integral = prices.dtype.is_integer() and prices.dtype not in (pl.Int128, pl.UInt128)
        values = prices if integral else prices.cast(pl.Float64)
        return pl.Series(_wilder_values(values.to_list(), length, scalar), dtype=pl.Float64)

    return close.map_batches(compute_wilder, return_dtype=pl.Float64, is_elementwise=False)


def _c_rsi_prices(source: pl.Series, length: int) -> NDArray[np.float64]:
    from talib import RSI

    if source.is_empty() or source.dtype not in (pl.Int64, pl.UInt64):
        return c_price_array(RSI, (legacy_float_array(source),), timeperiod=length)

    # The binding still owns sentinel, duration, and overflow validation.
    RSI(np.zeros(1, dtype=np.float64), timeperiod=length)
    period = int(length)
    if period == -(2**31):
        period = 14

    prices: list[int | None] = source.to_list()
    start = _first_observed(prices)
    seed_end = start + period
    publish = seed_end + c_unstable_bars("RSI", period)
    output = np.full(len(prices), np.nan, dtype=np.float64)
    if publish >= len(prices):
        return output

    neutral = 0.0 if retained_c_updates() else 50.0
    previous = prices[start]
    assert previous is not None
    gains = losses = 0
    for price in prices[start + 1 : seed_end + 1]:
        if price is None:
            output[publish:] = neutral
            return output
        change = price - previous
        gains += max(change, 0)
        losses += max(-change, 0)
        previous = price

    inverse = 1.0 / period
    gain, loss = gains * inverse, losses * inverse
    for row in range(seed_end, len(prices)):
        if row > seed_end:
            price = prices[row]
            if price is None:
                # A missing change poisons the C loss state. Its positive total
                # test publishes the neutral score for the remaining rows.
                output[max(row, publish) :] = neutral
                break
            change = price - previous
            gain = (gain * (period - 1) + max(change, 0)) * inverse
            loss = (loss * (period - 1) + max(-change, 0)) * inverse
            previous = price
        if row >= publish:
            total = gain + loss
            output[row] = 100.0 * (gain / total) if total > 0.0 else neutral
    return output


def _native_rsi(close: pl.Expr, length: int, scalar: float, mamode: str, *, floating_ingress: bool = False) -> pl.Expr:
    integral, legacy, exact = price_changes(close, 1)
    gain = pl.when(exact > 0).then(exact).otherwise(0)
    if floating_ingress:
        # QQE historically inserts binary64 NaNs before diff. After row zero
        # they feed the positive arm of Polars' ordered comparison.
        missing = (pl.int_range(pl.len()) > 0) & exact.is_null()
        gain = pl.when(missing).then(np.nan).otherwise(gain)
    loss = pl.when(exact < 0).then(exact).otherwise(0)
    legacy_gain = pl.when(legacy > 0).then(legacy).otherwise(0.0)
    legacy_loss = pl.when(legacy < 0).then(legacy).otherwise(0.0)
    avg_gain = movement_average(legacy_gain, gain, integral, mamode, length, talib=False, presma=False)
    avg_loss = movement_average(legacy_loss, loss, integral, mamode, length, talib=False, presma=False)
    return scaled_share(avg_gain, avg_gain + avg_loss.abs(), scalar, integral)


def rsi(
    close: IntoExpr,
    length: int = 14,
    scalar: float = 100.0,
    mamode: str = "rma",
    talib: bool = True,
    offset: int = 0,
    *,
    wilder: bool = False,
) -> PlExpr:
    """Polars: Relative Strength Index (RSI)

    Popular momentum oscillator measuring velocity and magnitude
    of directional price movements.

    RSI = scalar * avg_gain / (avg_gain + |avg_loss|)

    Wilder mode seeds after length consecutive changes and starts a new run
    after any unavailable price. A seeded run with zero gain and loss
    returns half the scale. Missing and warmup rows are Float64 NaN.

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Period. Default: 14
        scalar: Magnification (typically 100). In Wilder mode, a real number
            that converts to finite Float64. Default: 100
        mamode: MA type for smoothing. Default: 'rma'
        talib: If True and TA-Lib installed, use TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0
        wilder: Select seeded Wilder smoothing with mamode="rma" on all
            installations. Default: False

    Returns:
        pl.Expr: RSI expression. Wilder names add _wilder, with a _scalar
            token for a nondefault scale.

    Raises:
        TypeError: If wilder is not boolean, or the opt-in smoother or scale
            has the wrong type.
        ValueError: If an opt-in period, scale or smoother is invalid.
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    if not isinstance(wilder, (bool, np.bool_)):
        raise TypeError("RSI wilder must be a boolean")
    close_expr = v_expr(close)

    if close_expr is None:
        return None

    if wilder:
        if not isinstance(mamode, str):
            raise TypeError("Wilder RSI mamode must be a string")
        if mamode.lower() != "rma":
            raise ValueError('Wilder RSI requires mamode="rma"')
        if isinstance(length, np.timedelta64):
            raise ValueError(f"Wilder RSI length requires a positive count, got {length!r}")
        period = v_pos_int(length, "length")
        scale = _wilder_scale(scalar)
        result = _wilder_expr(close_expr, period, scale)
        if offset != 0:
            result = result.shift(offset)
        suffix = "" if scale == 100.0 else f"_scalar{repr(scale).removesuffix('.0')}"
        return result.alias(f"RSI_{period}_wilder{suffix}")

    _mamode = mamode.lower() if isinstance(mamode, str) else "rma"
    # TA-Lib's RSI is fixed to Wilder (rma) smoothing and emits a 0-100 index;
    # only route there for mamode="rma" so a non-default mamode falls back to the
    # native path (which honors it). The scalar is honored via a linear rescale.
    _use_talib = Imports["talib"] and v_talib(talib) and _mamode == "rma"
    _length = length
    _scalar = scalar

    if _use_talib:

        def compute_rsi(s: pl.Series) -> pl.Series:
            result = _c_rsi_prices(s, _length)
            if _scalar != 100.0:
                # TA-Lib RSI is 0-100; rescale so the user's scalar is honored.
                result = result * (_scalar / 100.0)
            return pl.Series(f"RSI_{_length}", result)

        rsi_expr = close_expr.map_batches(compute_rsi, return_dtype=pl.Float64)
    else:
        rsi_expr = _native_rsi(close_expr, length, scalar, mamode)

    if offset != 0:
        rsi_expr = rsi_expr.shift(offset)

    return rsi_expr.alias(f"RSI_{length}")
