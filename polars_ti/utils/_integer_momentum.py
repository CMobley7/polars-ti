"""Exact deltas and direct seeds for legacy momentum indicators."""

from math import copysign, inf, isfinite, nan
from numbers import Integral, Real
from sys import float_info, maxsize, version_info

import numpy as np
import polars as pl
from numpy.typing import NDArray

from polars_ti.maps import Imports
from polars_ti.utils._derived_ma import _first_observed, _wide_average
from polars_ti.utils._movement import movement_integer, movement_result
from polars_ti.utils._price import c_price_array, integral_prices
from polars_ti.utils._talib_lookback import c_unstable_bars, retained_c_updates
from polars_ti.utils._validate import v_pos_int, v_talib

if version_info >= (3, 13):
    from math import fma as _fused_step
else:

    def _fused_step(left: float, right: float, addend: float) -> float:
        # All three values come from finite integer changes or their smoothed
        # state. Round their exact sum once on Python 3.12, which lacks math.fma.
        left_num, left_den = left.as_integer_ratio()
        right_num, right_den = right.as_integer_ratio()
        add_num, add_den = addend.as_integer_ratio()
        product_den = left_den * right_den
        return (left_num * right_num * add_den + add_num * product_den) / (product_den * add_den)


def integral_source(source: pl.Series) -> bool:
    """Check whether the source is one of the supported integer price types."""
    return source.dtype.is_integer() and source.dtype not in (pl.Int128, pl.UInt128)


def price_changes(close: pl.Expr, drift: int) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """Form the original and widened deltas in their respective input lanes."""
    integral = integral_prices(close)
    # The legacy UInt64 diff converts to signed 64-bit before subtracting.
    legacy = pl.when(~integral).then(close).diff(drift)
    return integral, legacy, movement_integer(close, integral).diff(drift)


def _real_terms(values: list[int | None]) -> NDArray[np.float64]:
    return np.fromiter((nan if value is None else value for value in values), dtype=np.float64, count=len(values))


def _integer_c_sma(values: list[int | None], length: int) -> pl.Series:
    from talib import SMA

    # The C branch can accept a raw period above one that coerces to one.
    # Validate the original argument on a nonempty input for that lookback.
    SMA(np.zeros(1, dtype=np.float64), timeperiod=length)
    period = int(length)
    if period == 1:
        if not values:
            return pl.Series([], dtype=pl.Float64)
        return pl.Series(SMA(_real_terms(values), timeperiod=period))
    return _wide_average(values, period, "sma", True)


def _seeded_ema(values: list[int | None], length: int, use_talib: bool) -> pl.Series:
    from polars_ti.overlap.ema import _ema_numba

    real = _real_terms(values)
    start = _first_observed(values)
    seed_end = start + length - 1
    has_seed = seed_end < len(values)
    seed = values[start : seed_end + 1] if has_seed else []

    if not use_talib:
        if not has_seed:
            return pl.Series(np.full(len(values), nan, dtype=np.float64))
        real[:seed_end] = nan
        real[seed_end] = nan if None in seed else sum(value for value in seed if value is not None) / length
        return pl.Series(_ema_numba(real, length, False, False))

    from talib import EMA

    if length > 100_000:
        return pl.Series(c_price_array(EMA, (real,), timeperiod=length))

    publish = seed_end + c_unstable_bars("EMA", length)
    output = np.full(len(values), nan, dtype=np.float64)
    if publish >= len(values) or None in seed:
        return pl.Series(output)

    state = sum(value for value in seed if value is not None) / length
    retained = retained_c_updates()
    beta = (length - 1) / (length + 1)
    alpha = 2.0 / (length + 1) if retained else 1.0 - beta
    if beta < 0.5:
        beta = 1.0 - alpha
    for row in range(seed_end, len(values)):
        if row > seed_end:
            value = values[row]
            if value is None:
                break
            if retained:
                state = _fused_step(float(value) - state, alpha, state)
            else:
                state = _fused_step(beta, state, alpha * float(value))
        if row >= publish:
            output[row] = state
    return pl.Series(output)


def movement_average(
    legacy: pl.Expr,
    exact: pl.Expr,
    integral: pl.Expr,
    mode: str,
    length: int,
    *,
    talib: bool,
    presma: bool | None = None,
) -> pl.Expr:
    """Smooth a signed lane with the same MA, retaining a direct integral seed."""
    from polars_ti.ma import _PL_MA_FUNCS, ma

    baseline = ma(mode, legacy, length=length, talib=talib, presma=presma)
    resolved = mode.lower() if isinstance(mode, str) and mode.lower() in _PL_MA_FUNCS else "ema"
    c_requested = Imports["talib"] and v_talib(talib)
    if resolved == "sma" and c_requested and length > 1:
        corrected = exact.map_batches(
            lambda terms: _integer_c_sma(terms.to_list(), length),
            return_dtype=pl.Float64,
            is_elementwise=False,
        )
    elif (
        resolved == "sma"
        and isinstance(length, Integral)
        and not isinstance(length, np.timedelta64)
        and 0 < length < maxsize
    ):
        period = int(length)
        corrected = exact.rolling_sum(period, min_samples=period) / period
    elif resolved == "ema" and presma is not False and (period := v_pos_int(length, "length")) < maxsize:
        accelerated = c_requested and length > 1
        corrected = exact.map_batches(
            lambda terms: _seeded_ema(terms.to_list(), period, accelerated),
            return_dtype=pl.Float64,
            is_elementwise=False,
        )
    else:
        corrected = ma(mode, exact.cast(pl.Float64), length=length, talib=talib, presma=presma)
    return movement_result(integral, corrected, baseline)


def scaled_share(numerator: pl.Expr, denominator: pl.Expr, scalar: float, integral: pl.Expr) -> pl.Expr:
    """Keep the legacy ratio order and round once at a binary64 range boundary."""
    product = scalar * numerator
    ordinary = product / denominator
    if not isinstance(scalar, Real) or not isfinite(scalar) or scalar == 0:
        return ordinary

    scale = float(scalar)
    scale_num, scale_den = scale.as_integer_ratio()

    def compute(operands: pl.Series) -> pl.Series:
        top_column = operands.struct.field("numerator")
        if top_column.null_count() == len(top_column):
            return top_column
        tops = top_column.to_numpy()
        bottoms = operands.struct.field("denominator").to_numpy()
        valid = np.isfinite(tops) & np.isfinite(bottoms) & (tops != 0) & (bottoms != 0)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            products = scale * tops
            quotients = products / bottoms
            normal = np.isfinite(products) & (np.abs(products) >= float_info.min)
            normal &= np.isfinite(quotients) & (np.abs(quotients) >= float_info.min)
        output: list[float | None] = [None] * len(tops)
        for row in np.flatnonzero(valid & ~normal):
            top, bottom = float(tops[row]), float(bottoms[row])
            top_num, top_den = top.as_integer_ratio()
            bottom_num, bottom_den = bottom.as_integer_ratio()
            scaled_num, scaled_den = scale_num * top_num * bottom_den, scale_den * top_den * bottom_num
            try:
                output[row] = scaled_num / scaled_den
            except OverflowError:
                output[row] = copysign(inf, -1 if (scaled_num < 0) != (scaled_den < 0) else 1)
        return pl.Series(output, dtype=pl.Float64)

    corrected = pl.struct(
        numerator=pl.when(integral).then(numerator).cast(pl.Float64, strict=False),
        denominator=pl.when(integral).then(denominator).cast(pl.Float64, strict=False),
    ).map_batches(compute, return_dtype=pl.Float64, is_elementwise=True)
    return pl.coalesce(corrected.cast(pl.dtype_of(ordinary), strict=False), ordinary)
