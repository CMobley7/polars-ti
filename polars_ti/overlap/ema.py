# -*- coding: utf-8 -*-
# =============================================================================
# Polars EMA Implementation
# =============================================================================
from fractions import Fraction
from math import expm1, isfinite, log1p, ulp
from statistics import mean
from sys import float_info

import numpy as np
import polars as pl
from numba import njit
from numpy import empty, isnan, nan
from numpy.typing import NDArray

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.utils._gap_restart import (
    GapPolicy,
    restart_length,
    restart_length_token,
    restart_requested,
    run_finite_spans,
)
from polars_ti.utils._price import c_period, c_price_array, legacy_float_array
from polars_ti.utils._talib_lookback import c_unstable_bars
from polars_ti.utils._validate import v_expr, v_pos_int


@njit(cache=True)
def _ema_numba(close, length, presma=True, adjust=False):
    """Numba-optimized EMA matching Pandas ewm behavior with presma."""
    n = len(close)
    result = empty(n)
    result[:] = nan

    alpha = 2.0 / (length + 1)

    # First finite index (leading NaNs — e.g. a diff series or a cascaded EMA
    # whose warmup exceeds the window — must never poison the whole column).
    fv = -1
    for i in range(n):
        if not isnan(close[i]):
            fv = i
            break

    if presma and fv + length > n:
        # Too short for the mean. A start from the first price instead would be
        # replaced as soon as later candles complete the seed window.
        return result

    if presma and fv >= 0:
        # SMA seed over the first ``length`` FINITE values (contiguous from the
        # first finite index), placed at ``fv+length-1`` — exactly matching
        # TA-Lib's EMA warmup, including on leading-NaN inputs. For a fully finite
        # input (fv=0) this is the mean of close[0:length] at index length-1,
        # identical to before; on a leading-NaN input it seeds one bar later than
        # the old NaN-skipping window (which jumped the gun by a bar).
        seeded = empty(n)
        for i in range(n):
            seeded[i] = close[i]
        sma_sum = 0.0
        for i in range(fv, fv + length):
            sma_sum += close[i]
        for i in range(fv + length - 1):
            seeded[i] = nan
        seeded[fv + length - 1] = sma_sum / length
        close = seeded

    # ewm(adjust=False): seed from the first finite value, recurse, carrying the
    # previous value forward across internal NaNs (pandas ewm semantics).
    first_valid = -1
    for i in range(n):
        if not isnan(close[i]):
            first_valid = i
            break

    if first_valid >= 0:
        result[first_valid] = close[first_valid]
        for i in range(first_valid + 1, n):
            if not isnan(close[i]):
                result[i] = alpha * close[i] + (1 - alpha) * result[i - 1]
            else:
                result[i] = result[i - 1]

    return result


# Bounds keep the cancellation estimate inside the normal binary64 range.
_MIN_ORDINARY = 2.0**-450
_MAX_ORDINARY = 2.0**450
_UPDATE_ROUNDING = 2.0**-50
_CANCELLATION_THRESHOLD = 2.0**-47
_BINARY64_UNIT_SHIFT = 1074
_MAX_FLOAT_UNITS = int(float_info.max) << _BINARY64_UNIT_SHIFT
_REPLAY_REDUCE_AT = 4096
_REPLAY_RETAINED_BITS = 3072
# The first-price kernels add one to the period in signed 64-bit arithmetic.
_MAX_FIRST_PRICE_RESTART_LENGTH = (1 << 63) - 2


@njit(cache=True)
def _seed_position(finite: NDArray[np.bool_], length: int) -> int:
    """Find the first completed seed window, stopping after its last row."""
    consecutive = 0
    for index, valid in enumerate(finite):
        consecutive = consecutive + 1 if valid else 0
        if consecutive == length:
            return index
    return -1


def _magnitude_hazard(values: NDArray[np.float64]) -> NDArray[np.bool_]:
    magnitudes = np.abs(values)
    return ~np.isfinite(values) | (magnitudes > _MAX_ORDINARY) | ((magnitudes != 0) & (magnitudes < _MIN_ORDINARY))


@njit(cache=True)
def _cancellation_trigger(
    observations: NDArray[np.float64], candidates: NDArray[np.float64], length: int, error: float
) -> int:
    """Track prefix uncertainty until the first cancellation that requires replay."""
    alpha = 2.0 / (length + 1)
    log_decay = log1p(-alpha)
    count = 1
    for index in range(1, len(observations)):
        price = observations[index]
        if not isfinite(price):
            continue
        count += 1
        previous, current = candidates[index - 1], candidates[index]
        if price == previous == current:
            continue  # A fixed point adds no uncertainty.

        weight = (length + 1) / (2.0 * length) if count == 2 else -alpha / expm1(count * log_decay)
        retained_weight = 1.0 - weight
        old = retained_weight * previous
        fresh = weight * price
        gross = abs(old) + abs(fresh)
        error = min(1.0, retained_weight + _UPDATE_ROUNDING) * error + abs(current - (old + fresh))
        error += _UPDATE_ROUNDING * gross
        opposing = previous < 0 < price or price < 0 < previous
        if opposing and error >= _CANCELLATION_THRESHOLD * abs(current):
            return index
    return len(observations)


def _stable_suffix(observations: NDArray[np.float64], seed: Fraction, length: int, trigger: int) -> NDArray[np.float64]:
    """Replay once in bounded integer units and return the exceptional suffix."""
    decay_num, decay_den = Fraction(length - 1, length + 1).as_integer_ratio()
    # Every float is a multiple of the minimum subnormal. Dividing the exact
    # SMA seed by that unit can leave a fractional number of units.
    total, mass = (seed * (1 << _BINARY64_UNIT_SHIFT)).as_integer_ratio()
    denominator = mass
    current = float(seed)
    suffix = np.empty(len(observations) - trigger, dtype=np.float64)
    if trigger == 0:
        suffix[0] = current

    for index in range(1, len(observations)):
        price = float(observations[index])
        if isfinite(price):
            numerator, price_den = price.as_integer_ratio()
            units = numerator << (_BINARY64_UNIT_SHIFT - (price_den.bit_length() - 1))

            denominator *= decay_den
            total = total * decay_num + units * denominator
            mass = mass * decay_num + denominator

            # Reduce the common scale while retaining hundreds of guard bits
            # beyond the full exponent range of any binary64 observation.
            bits = denominator.bit_length()
            if bits > _REPLAY_REDUCE_AT:
                scale = 1 << (bits - _REPLAY_RETAINED_BITS)
                total = round(Fraction(total, scale))
                mass = round(Fraction(mass, scale))
                denominator = round(Fraction(denominator, scale))

            if index >= trigger:
                bound = _MAX_FLOAT_UNITS * mass
                bounded = max(-bound, min(bound, total))
                current = bounded / (mass << _BINARY64_UNIT_SHIFT)
        if index >= trigger:
            suffix[index - trigger] = current
    return suffix


def _adjusted_batch(prices: pl.Series, length: int, presma: bool) -> pl.Series:
    values = prices.to_numpy()
    finite = np.isfinite(values)
    if presma:
        first = _seed_position(finite, length)
    else:
        first = int(finite.argmax()) if finite.any() else -1
    if first < 0:
        return pl.repeat(nan, len(prices), dtype=pl.Float64, eager=True)

    observations = values[first:]
    observed = finite[first:]
    stream = prices.slice(first)
    if not observed.all():
        stream = stream.set(pl.Series(~observed), None)
    risky_seed = False
    if presma:
        window = values[first - length + 1 : first + 1]
        seed = mean(map(Fraction.from_float, map(float, window)))
        risky_seed = bool(_magnitude_hazard(window).any())
        stream = pl.Series([float(seed)], dtype=pl.Float64).append(stream.slice(1))
    else:
        seed = Fraction.from_float(float(observations[0]))

    candidate = stream.ewm_mean(span=length, adjust=True, min_samples=1, ignore_nulls=True).forward_fill()
    candidates = candidate.to_numpy()
    if risky_seed:
        trigger = 0
    else:
        hazards = observed & (_magnitude_hazard(observations) | _magnitude_hazard(candidates))
        trigger = int(hazards.argmax()) if hazards.any() else len(observations)

    # Comparing each price against the previous published mean lets the
    # ordinary one-sign batch skip the scalar uncertainty scan.
    if trigger > 1:
        previous, fresh = candidates[: trigger - 1], observations[1:trigger]
        opposing = ((previous < 0) & (fresh > 0)) | ((previous > 0) & (fresh < 0))
        if (observed[1:trigger] & opposing).any():
            rounded = float(seed)
            error = ulp(rounded) / 2 if presma and Fraction.from_float(rounded) != seed else 0.0
            trigger = _cancellation_trigger(observations[:trigger], candidates[:trigger], length, error)

    if trigger < len(observations):
        suffix = _stable_suffix(observations, seed, length, trigger)
        candidate = candidate.head(trigger).append(pl.Series(suffix))
    if first:
        prefix = pl.repeat(nan, first, dtype=pl.Float64, eager=True)
        candidate = prefix.append(candidate)
    return candidate


def _adjusted_ema(close: pl.Expr, length: int, presma: bool) -> pl.Expr:
    prices = close.cast(pl.Float64)
    if length == 1:
        return pl.when(prices.is_finite()).then(prices).forward_fill().fill_null(nan)

    def compute(batch: pl.Series) -> pl.Series:
        return _adjusted_batch(batch, length, presma)

    return prices.map_batches(compute, return_dtype=pl.Float64, is_elementwise=False)


def _restart_ema(close: pl.Expr, length: int, presma: bool, adjust: bool, use_talib: bool) -> pl.Expr:
    if adjust:
        close = close.cast(pl.Float64)
        if length == 1:
            return pl.when(close.is_finite()).then(close).fill_null(nan)

    def compute(batch: pl.Series) -> pl.Series:
        minimum = length if presma else 1
        values = batch.to_numpy() if adjust else legacy_float_array(batch)
        if use_talib:
            from talib import EMA as TALIB_EMA

            minimum = length + c_unstable_bars("EMA", length)
            result = run_finite_spans(values, minimum, lambda span: TALIB_EMA(span, timeperiod=length))
        elif adjust:
            result = run_finite_spans(
                values, minimum, lambda span: _adjusted_batch(pl.Series(span), length, presma).to_numpy()
            )
        else:
            result = run_finite_spans(values, minimum, lambda span: _ema_numba(span, length, presma))
        return pl.Series(result)

    return close.map_batches(compute, return_dtype=pl.Float64, is_elementwise=False)


def ema(
    close: IntoExpr,
    length: int = 10,
    talib: bool = True,
    presma: bool = True,
    adjust: bool = False,
    offset: int = 0,
    *,
    gap_policy: GapPolicy = "legacy",
) -> PlExpr:
    """Polars: Exponential Moving Average (EMA)

    The Exponential Moving Average is a more responsive moving average
    compared to the Simple Moving Average (SMA). The weights are determined
    by alpha which is proportional to its length.

    Sources:
        https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:moving_averages
        https://www.investopedia.com/ask/answers/122314/what-exponential-moving-average-ema-formula-and-how-ema-calculated.asp

    Args:
        close: Column name or pl.Expr for 'close' prices
        length: Span period for EMA calculation. Default: 10
        talib: Use TA-Lib for eligible recursive, SMA-seeded EMA. Default: True
        presma: Seed with an SMA and publish nothing before its window is
            complete. Adjusted mode waits for the first complete finite window.
            When False, start at the first observed price. Default: True
        adjust: Normalize exponential weights over observed prices. This mode
            uses Polars for ordinary data with a stable evaluation when needed.
            With gap_policy="legacy", it carries the last output across missing rows.
            Default: False
        offset: Shift result by N periods. Default: 0
        gap_policy: Use historical behavior with "legacy" or start a new
            finite run after each null, NaN or infinity with "restart".
            Default: "legacy"

    Returns:
        pl.Expr: Float64 EMA. The default name is EMA_<length>. Adjusted
            output adds _adjust1 and adds _presma0 when presma is False.
            Restart output adds _gaprestart and includes _presma0 for any
            first-price seed.

    Raises:
        TypeError: If gap_policy is not a string.
        ValueError: If gap_policy is unsupported or length is invalid.
    """
    from polars_ti.maps import Imports
    from polars_ti.utils import v_talib

    restart = restart_requested(gap_policy)
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    if restart:
        period = restart_length(length)
        if not presma and period > _MAX_FIRST_PRICE_RESTART_LENGTH:
            raise ValueError(f"length for first-price EMA restart must be at most {_MAX_FIRST_PRICE_RESTART_LENGTH}")
        use_talib = not adjust and Imports["talib"] and v_talib(talib) and period > 1 and presma
        if use_talib:
            from talib import EMA as TALIB_EMA

            period = c_period(period, TALIB_EMA, 1)
        period_token = restart_length_token(period)
        result = _restart_ema(close_expr, period, presma, adjust, use_talib)
        if offset != 0:
            result = result.shift(offset)
        adjusted = "_adjust1" if adjust else ""
        seed = "" if presma else "_presma0"
        return result.alias(f"EMA_{period_token}{adjusted}{seed}_gaprestart")

    _length = v_pos_int(length, "length")
    suffix = ""
    if adjust:
        suffix = "_adjust1" if presma else "_adjust1_presma0"
        ema_expr = _adjusted_ema(close_expr, _length, presma)
    else:
        _presma = presma
        _adjust = adjust
        # TA-Lib EMA always SMA-seeds its warmup (presma=True); only route there for
        # presma=True so presma=False falls back to native (which honors it).
        _use_talib = Imports["talib"] and v_talib(talib) and length > 1 and presma

        def compute_ema(s: pl.Series) -> pl.Series:
            arr = legacy_float_array(s)

            if _use_talib:
                from talib import EMA as TALIB_EMA

                result = c_price_array(TALIB_EMA, (arr,), timeperiod=_length)
            else:
                result = _ema_numba(arr, _length, _presma, _adjust)

            return pl.Series(result)

        ema_expr = close_expr.map_batches(compute_ema, return_dtype=pl.Float64)

    # Apply offset
    if offset != 0:
        ema_expr = ema_expr.shift(offset)

    return ema_expr.alias(f"EMA_{length}{suffix}")
