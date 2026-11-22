# -*- coding: utf-8 -*-
# =============================================================================
# Polars ZSCORE Implementation
# =============================================================================
from math import copysign, inf, isfinite, isinf, isnan, isqrt, ldexp
from operator import index

import numpy as np
import polars as pl
from numba import njit
from numpy.typing import NDArray

from polars_ti._typing import IntoExpr
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._rolling import needs_scaling, rolling_extreme, rolling_moments, scaled_window_moments
from polars_ti.utils._validate import v_expr, v_pos_int


@njit(cache=True)
def nb_zscore(close: np.ndarray, length: int, std_mult: float) -> np.ndarray:
    """Use population deviation (ddof=0) for Z scores; constant windows are undefined."""
    mean, variance, _, _ = rolling_moments(close, length)
    result = np.full(len(close), np.nan)
    magnitude = rolling_extreme(np.abs(close), length, True)[0]
    for i in range(length - 1, len(close)):
        if needs_scaling(magnitude[i]):
            _, normalized2, normalized3, normalized4, _, last = scaled_window_moments(close, i - length + 1, i + 1)
            if normalized2 > 0:
                result[i] = last / (std_mult * np.sqrt(normalized2))
            continue
        if variance[i] > 0:
            result[i] = (close[i] - mean[i]) / (std_mult * np.sqrt(variance[i]))
    return result


def _rounded_sqrt_ratio(numerator: int, denominator: int) -> float:
    """Round a nonnegative rational square root at binary64 resolution."""
    if numerator == 0:
        return 0.0

    exponent = numerator.bit_length() - denominator.bit_length()
    below_power = numerator < (denominator << exponent) if exponent >= 0 else (numerator << -exponent) < denominator
    if below_power:
        exponent -= 1
    quantum = max(exponent // 2 - 52, -1074)
    if quantum >= 0:
        denominator <<= 2 * quantum
    else:
        numerator <<= -2 * quantum

    # At this scale the root fits a binary64 significand. Comparing squares
    # of midpoints rounds ties to even without a prior floating conversion.
    root = isqrt(numerator // denominator)
    midpoint = denominator * (2 * root + 1) ** 2
    quadrupled = 4 * numerator
    if quadrupled > midpoint or (quadrupled == midpoint and root % 2):
        root += 1
    try:
        return ldexp(float(root), quantum)
    except OverflowError:
        return inf


def _sample_zscore(close: NDArray[np.float64], length: int, std: float, ddof: int) -> NDArray[np.float64]:
    """Evaluate positive-degree scores with exact sliding binary64 moments."""
    length = index(length)
    if length < 1:
        raise ValueError("window must be positive")

    result = np.full(len(close), np.nan)
    if length <= ddof or len(close) < length or isnan(std):
        return result

    # A common binary unit makes insertion and eviction exact and cancels
    # from the final ratio. Store denominator exponents to keep the buffer small.
    prices: list[tuple[int, int] | None] = []
    alignment = 0
    for raw_price in close:
        price = float(raw_price)
        if not isfinite(price):
            prices.append(None)
            continue
        numerator, denominator = price.as_integer_ratio()
        exponent = denominator.bit_length() - 1
        alignment = max(alignment, exponent)
        prices.append((numerator, exponent))

    infinite_multiplier = isinf(std)
    if not infinite_multiplier:
        multiplier, multiplier_divisor = std.as_integer_ratio()
        numerator_scale = (length - ddof) * multiplier_divisor**2
        denominator_scale = length * multiplier**2

    total = square_sum = missing = 0
    for row, price in enumerate(prices):
        if row >= length:
            expired = prices[row - length]
            if expired is None:
                missing -= 1
            else:
                outgoing = expired[0] << (alignment - expired[1])
                total -= outgoing
                square_sum -= outgoing * outgoing

        if price is None:
            missing += 1
            continue
        incoming = price[0] << (alignment - price[1])
        total += incoming
        square_sum += incoming * incoming
        if row < length - 1 or missing:
            continue

        variance = length * square_sum - total * total
        if variance == 0:
            continue
        if std == 0.0:
            raise ZeroDivisionError("division by zero")

        residual = length * incoming - total
        magnitude = (
            0.0
            if infinite_multiplier
            else _rounded_sqrt_ratio(residual * residual * numerator_scale, variance * denominator_scale)
        )
        negative = (residual < 0) != (std < 0)
        result[row] = copysign(magnitude, -1.0 if negative else 1.0)

    return result


def zscore(
    close: IntoExpr,
    length: int = 30,
    std: float = 1.0,
    offset: int = 0,
    *,
    ddof: int = 0,
) -> pl.Expr:
    """Polars: Rolling Z Score

    Uses the last close's deviation from the mean of a complete finite window,
    divided by the scaled rolling standard deviation. Flat or incomplete
    windows yield NaN. The default name is ZS_<length>. A nondefault
    multiplier adds a _std token, and a positive ddof adds _ddof<n>.

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Rolling window period. Default: 30
        std: Standard deviation multiplier. Default: 1.0
        offset: Shift result by N periods, adding null padding. Default: 0
        ddof: Degrees of freedom from 0 to 255. Use 1 for sample deviation.
            Values at least as large as length make every window undefined.
            Default: 0

    Returns:
        pl.Expr: Float64 Z-score expression with NaN warmup.

    Raises:
        ValueError: If ddof is outside the supported integer range.
    """
    # NumPy classifies timedelta64 as an integer, but a duration is not a count.
    if isinstance(ddof, np.timedelta64):
        raise ValueError(f"ddof must be an integer >= 0, got {ddof!r}")
    degrees = v_pos_int(ddof, "ddof", minimum=0)
    if degrees > 255:
        raise ValueError("ddof must be at most 255")
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    _length = length
    _std = std

    def compute_zscore(s: pl.Series) -> pl.Series:
        """Compute rolling scores with the kernel for the requested degrees."""
        arr = legacy_float_array(s)
        result = _sample_zscore(arr, _length, float(_std), degrees) if degrees else nb_zscore(arr, _length, _std)
        return pl.Series(result)

    result = close_expr.map_batches(compute_zscore, return_dtype=pl.Float64)

    if offset != 0:
        result = result.shift(offset)

    suffix = "" if std == 1.0 else f"_std{repr(float(std)).removesuffix('.0')}"
    degrees_suffix = f"_ddof{degrees}" if degrees else ""
    return result.alias(f"ZS_{length}{suffix}{degrees_suffix}")
