"""Exact integer reductions for the private AOBV and EFI streams."""

from collections import deque
from collections.abc import Callable
from math import ceil, floor, nan

import numpy as np
import polars as pl

from polars_ti.ma import _PL_MA_FUNCS, ma
from polars_ti.maps import Imports
from polars_ti.utils._derived_ma import Terms, _first_observed, _integer_ema, integer_weighted_average
from polars_ti.utils._talib_lookback import c_unstable_bars
from polars_ti.utils._validate import v_talib
from polars_ti.utils._volume import integral_dtype, unpack_terms, volume_types

_EXACT_MODES = {"sma", "midpoint", "ema", "wma", "swma", "trima"}


def _native_midpoints(values: Terms, length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    minima: deque[tuple[int, int]] = deque()
    maxima: deque[tuple[int, int]] = deque()
    previous_hole = -1
    for row, value in enumerate(values):
        if value is None:
            previous_hole = row
            minima.clear()
            maxima.clear()
            continue
        while minima and minima[-1][1] >= value:
            minima.pop()
        while maxima and maxima[-1][1] <= value:
            maxima.pop()
        minima.append((row, value))
        maxima.append((row, value))
        if minima[0][0] <= row - length:
            minima.popleft()
        if maxima[0][0] <= row - length:
            maxima.popleft()
        if row - previous_hole >= length:
            result[row] = (minima[0][1] + maxima[0][1]) / 2
    return result


def _c_midpoints(values: Terms, length: int) -> list[float]:
    result = [nan] * len(values)
    start = _first_observed(values)
    # Match the C block scans: a missing incumbent is sticky, while a
    # missing challenger does not alter the extrema of either half-window.
    for block in range(start, len(values) - length + 1, length):
        boundary = block + length - 1
        minimum = maximum = values[boundary]
        if minimum is None:
            continue
        suffix: list[tuple[int, int]] = [(minimum, minimum)] * length
        for row in range(boundary - 1, block - 1, -1):
            value = values[row]
            if value is not None:
                minimum, maximum = min(minimum, value), max(maximum, value)
            suffix[row - block] = minimum, maximum
        result[boundary] = (minimum + maximum) / 2
        if boundary + 1 == len(values):
            break
        prefix_min = prefix_max = values[boundary + 1]
        for offset in range(1, min(length, len(values) - boundary)):
            value = values[boundary + offset]
            minimum, maximum = suffix[offset]
            if value is not None and prefix_min is not None:
                prefix_min, prefix_max = min(prefix_min, value), max(prefix_max, value)
            if prefix_min is not None:
                minimum, maximum = min(minimum, prefix_min), max(maximum, prefix_max)
            result[boundary + offset] = (minimum + maximum) / 2
    return result


def _effective_period(mode: str, length: int, accelerated: bool) -> int:
    # EFI and AOBV already validate a positive Python int. Let the actual C
    # binding report out-of-range periods using a safe nonempty array.
    if accelerated and length > 100_000:
        import talib

        getattr(talib, mode.upper())(np.zeros(1, dtype=np.float64), timeperiod=length)
    return length


def _exact_average(values: Terms, length: int, mode: str, accelerated: bool) -> pl.Series:
    if mode == "swma":
        # SWMA checks the original request before resolving its triangle.
        if len(values) < length:
            return pl.repeat(None, len(values), dtype=pl.Float64, eager=True)
        period = int(np.fabs(length))
    else:
        period = _effective_period(mode, length, accelerated)
    if mode == "ema":
        if accelerated:
            unstable = c_unstable_bars("EMA", period)
        else:
            unstable = 0
        return _integer_ema(values, period, accelerated, unstable, first_price=False)
    if mode == "midpoint":
        output = _c_midpoints(values, period) if accelerated else _native_midpoints(values, period)
        return pl.Series(output, dtype=pl.Float64)

    unavailable = None if not accelerated and mode in ("sma", "swma") else nan
    masked: list[bool] | None = None
    if accelerated:
        import talib

        if None in values[_first_observed(values) :]:
            markers = np.array([nan if value is None else 0.0 for value in values], dtype=np.float64)
            masked = np.isnan(getattr(talib, mode.upper())(markers, timeperiod=period)).tolist()

    triangle = (ceil(length / 2), floor(length / 2) + 1) if mode == "trima" and not accelerated else None
    return integer_weighted_average(values, period, mode, unavailable, masked, triangle=triangle)


def exact_volume_mode(mode: str) -> bool:
    """Whether the selected average has a scoped integer reducer."""
    return _resolve_mode(mode) in _EXACT_MODES


def uses_native_midpoint(mode: str, length: int, talib: bool) -> bool:
    """Whether the selected MIDPOINT uses the native rolling expression."""
    return _resolve_mode(mode) == "midpoint" and not (Imports["talib"] and v_talib(talib) and length > 1)


def _resolve_mode(mode: str) -> str:
    resolved = mode.lower() if isinstance(mode, str) else "ema"
    return resolved if resolved in _PL_MA_FUNCS else "ema"


def volume_average(
    close: pl.Expr,
    volume: pl.Expr,
    private: pl.Expr,
    legacy: pl.Expr,
    mode: str,
    length: int,
    talib: bool,
    bound: Callable[[pl.DataType, pl.DataType], int],
    *,
    levels: bool = False,
) -> pl.Expr:
    """Feed an exact private stream to a compatible reducer."""
    resolved = _resolve_mode(mode)
    supported, integer_close, integer_volume = volume_types(close, volume)
    integral = supported & integer_volume if levels else supported & integer_close & integer_volume
    c_requested = Imports["talib"] and v_talib(talib)
    c_levels = levels and c_requested
    if resolved not in _EXACT_MODES:
        metadata = pl.struct(
            pl.lit(None).cast(pl.dtype_of(close)).alias("close"),
            pl.lit(None).cast(pl.dtype_of(volume)).alias("volume"),
        )

        def exactly_representable(types: pl.Series) -> pl.Series:
            close_type, volume_type = types.struct.unnest().dtypes
            eligible = integral_dtype(volume_type) and (levels or integral_dtype(close_type))
            small = eligible and bound(close_type, volume_type) <= 2**53
            return pl.Series([small], dtype=pl.Boolean)

        small = integral & metadata.map_batches(exactly_representable, return_dtype=pl.Boolean, returns_scalar=True)

        def real_terms(series: pl.Series) -> pl.Series:
            missing = nan if c_levels else None
            return pl.Series(
                [missing if value is None else float(value) for value in unpack_terms(series)], dtype=pl.Float64
            )

        corrected = private.map_batches(real_terms, return_dtype=pl.Float64, is_elementwise=True)
        return pl.when(small).then(ma(resolved, corrected, length, talib=talib)).otherwise(legacy)

    accelerated = resolved != "swma" and c_requested and length > 1

    def smooth(inputs: list[pl.Series]) -> pl.Series:
        terms, eligible = inputs
        if len(eligible) and eligible.item(0):
            values = unpack_terms(terms)
            result = _exact_average(values, length, resolved, accelerated)
            if c_levels and not accelerated and resolved in ("sma", "swma", "midpoint"):
                # C OBV emits NaNs, so only the rolling warmup is a true null.
                warmup = min(length - 1, len(terms))
                return result[:warmup].append(result[warmup:].fill_null(nan))
            return result
        return pl.repeat(None, len(terms), dtype=pl.Float64, eager=True)

    corrected = pl.map_batches([private, integral], smooth, return_dtype=pl.Float64, is_elementwise=False)
    dtype = pl.dtype_of(legacy)
    return pl.when(integral).then(corrected.cast(dtype, strict=False)).otherwise(legacy)
