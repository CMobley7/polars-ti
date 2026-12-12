# -*- coding: utf-8 -*-
# =============================================================================
# Polars BBANDS Implementation (Pure Native Polars + TA-Lib option)
# =============================================================================
import numpy as np
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.maps import Imports
from polars_ti.utils import v_talib
from polars_ti.utils._polars import POLARS_2
from polars_ti.utils._price_schema import price_field_projection
from polars_ti.utils._price import legacy_float_array
from polars_ti.utils._validate import v_expr, v_pos_int


def _is_integer_count(value: int) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_, np.timedelta64))


def _assemble_native_width_bbands(
    close_expr: pl.Expr,
    mid: pl.Expr,
    length: int,
    std: float,
    ddof: int,
    offset: int,
    props: str,
    *,
    preserve_null_unknown: bool,
) -> pl.Expr:
    """Assemble native-width BBANDS struct from a precomputed center expression."""
    std_dev = close_expr.rolling_std(window_size=length, min_samples=length, ddof=ddof)
    if POLARS_2:
        # Streaming can restart its variance accumulator at a partition
        # boundary. Share the eager rolling order across collection engines.
        def rolling_deviation(prices: pl.Series) -> pl.Series:
            return prices.rolling_std(window_size=length, min_samples=length, ddof=ddof)

        stabilized = close_expr.map_batches(rolling_deviation, return_dtype=pl.dtype_of(std_dev))
        if preserve_null_unknown:
            # Unknown cannot instantiate a batch return dtype. The original
            # expression also preserves Null's engine-specific materialization.
            std_dev = price_field_projection(
                (close_expr,),
                lambda types: "original" if types[0] in (pl.Null, pl.Unknown) else "stabilized",
                original=std_dev,
                stabilized=stabilized,
            )
        else:
            std_dev = stabilized

    deviations = pl.lit(std) * std_dev
    lower = mid - deviations
    upper = mid + deviations

    ulr = upper - lower
    # Guard divide-by-zero to match the TA-Lib branch (NaN, not inf) when
    # mid==0 (e.g. zero-mean/detrended input) or ulr==0 (flat bands).
    bandwidth = pl.when(mid != 0).then((pl.lit(100.0) * ulr) / mid).otherwise(None)
    percent = pl.when(ulr != 0).then((close_expr - lower) / ulr).otherwise(None)

    if offset != 0:
        lower = lower.shift(offset)
        mid = mid.shift(offset)
        upper = upper.shift(offset)
        bandwidth = bandwidth.shift(offset)
        percent = percent.shift(offset)

    return pl.struct(
        [
            lower.alias(f"BBL{props}"),
            mid.alias(f"BBM{props}"),
            upper.alias(f"BBU{props}"),
            bandwidth.alias(f"BBB{props}"),
            percent.alias(f"BBP{props}"),
        ]
    ).alias(f"BBANDS{props}")


def _native_width_sma_bbands(
    close_expr: pl.Expr,
    length: int,
    std: float,
    ddof: int = 0,
    offset: int = 0,
    *,
    center_talib: bool = True,
) -> pl.Expr:
    """Build native-width SMA BBANDS with independent control of the center backend."""
    from polars_ti.overlap.sma import sma

    mid = sma(close_expr, length=length, talib=center_talib)
    return _assemble_native_width_bbands(
        close_expr,
        mid,
        length,
        std,
        ddof,
        offset,
        f"_{length}_{std}",
        preserve_null_unknown=True,
    )


def bbands(
    close: IntoExpr,
    length: int = 5,
    std: float = 2.0,
    ddof: int = 0,
    talib: bool = True,
    offset: int = 0,
    *,
    mamode: str = "sma",
) -> pl.Expr:
    """Polars: Bollinger Bands (BBANDS)

    The selected moving average centers the bands. Their width uses the
    trailing standard deviation of raw closes about their arithmetic mean.
    Direct TA-Lib BBANDS aligns its fields to a joint lookback. Native
    composition exposes the selected center as soon as it is available.
    The SMA center uses native composition for integer length 1 and integer
    ddof 0, and forwards the caller's ``talib`` flag to standalone SMA on
    native-width SMA routes. Non-SMA centers reject NumPy durations for length
    and ddof.

    Sources:
        https://www.tradingview.com/wiki/Bollinger_Bands_(BB)

    Args:
        close: Column name or pl.Expr for 'close'
        length: Center and deviation period. Default: 5
        std: Standard deviation multiplier. Default: 2.0
        ddof: Degrees of freedom for the raw-close deviation. A nonzero
            value selects native composition. Default: 0
        talib: Request direct TA-Lib BBANDS for supported modes with ddof=0.
            Default: True
        offset: Shift result by N periods. Default: 0
        mamode: Case-insensitive moving-average name for the center. KAMA and
            MAMA require direct TA-Lib BBANDS. Default: "sma"

    Returns:
        pl.Expr: Struct with BBL, BBM, BBU, BBB, BBP columns. Non-SMA
            names add _ma<mode> and, for nonzero ddof, _ddof<n>.

    Raises:
        TypeError: If mamode is not a string.
        ValueError: If mamode is unsupported on the selected route, a non-SMA
            center receives a duration for length or ddof, or a non-SMA
            native variant receives an invalid length or ddof.
    """
    from polars_ti.ma import _oscillator_ma_type, ma

    if not isinstance(mamode, str):
        raise TypeError("BBANDS mamode must be a string")
    mode = mamode.lower()
    close_expr = v_expr(close)

    if close_expr is None:
        return None

    if mode != "sma":
        if isinstance(length, np.timedelta64):
            raise ValueError(f"BBANDS length requires a row count, got {length!r}")
        if isinstance(ddof, np.timedelta64):
            raise ValueError(f"BBANDS ddof requires a count, got {ddof!r}")

    one_bar_sma = mode == "sma" and _is_integer_count(length) and _is_integer_count(ddof) and length == 1 and ddof == 0
    use_talib = not one_bar_sma and Imports["talib"] and v_talib(talib) and ddof == 0
    props = f"_{length}_{std}"
    if mode == "sma":
        ma_type = 0 if use_talib else None
    else:
        try:
            ma_type = _oscillator_ma_type(mode, use_talib)
        except ValueError as error:
            route = "TA-Lib or native" if use_talib else "the native route"
            raise ValueError(f"unsupported BBANDS mamode {mode!r} with {route}") from error
        props += f"_ma{mode}"
        if ddof != 0:
            props += f"_ddof{ddof}"

    if ma_type is not None:
        # TA-Lib path
        def compute_bbands_talib(s: pl.Series) -> pl.Series:
            from talib import BBANDS

            arr = legacy_float_array(s)
            upper, mid, lower = BBANDS(arr, length, std, std, ma_type)

            # Bandwidth and percent
            ulr = upper - lower
            bandwidth = np.full_like(ulr, np.nan, dtype=np.float64)
            percent = np.full_like(ulr, np.nan, dtype=np.float64)
            np.divide(100 * ulr, mid, out=bandwidth, where=mid != 0)
            np.divide(arr - lower, ulr, out=percent, where=ulr != 0)

            if offset != 0:
                lower = np.roll(lower, offset)
                mid = np.roll(mid, offset)
                upper = np.roll(upper, offset)
                bandwidth = np.roll(bandwidth, offset)
                percent = np.roll(percent, offset)
                if offset > 0:
                    lower[:offset] = np.nan
                    mid[:offset] = np.nan
                    upper[:offset] = np.nan
                    bandwidth[:offset] = np.nan
                    percent[:offset] = np.nan
                else:
                    lower[offset:] = np.nan
                    mid[offset:] = np.nan
                    upper[offset:] = np.nan
                    bandwidth[offset:] = np.nan
                    percent[offset:] = np.nan

            return pl.DataFrame(
                {
                    f"BBL{props}": lower,
                    f"BBM{props}": mid,
                    f"BBU{props}": upper,
                    f"BBB{props}": bandwidth,
                    f"BBP{props}": percent,
                }
            ).to_struct(f"BBANDS{props}")

        return close_expr.map_batches(
            compute_bbands_talib,
            return_dtype=pl.Struct(
                [
                    pl.Field(f"BBL{props}", pl.Float64),
                    pl.Field(f"BBM{props}", pl.Float64),
                    pl.Field(f"BBU{props}", pl.Float64),
                    pl.Field(f"BBB{props}", pl.Float64),
                    pl.Field(f"BBP{props}", pl.Float64),
                ]
            ),
        ).alias(f"BBANDS{props}")
    else:
        if mode == "sma":
            # Forward the caller's talib flag to standalone SMA so explicit
            # talib=False avoids C SMA while talib=True with nonzero ddof retains it.
            return _native_width_sma_bbands(
                close_expr,
                length,
                std,
                ddof=ddof,
                offset=offset,
                center_talib=talib,
            )
        length = v_pos_int(length, "length", minimum=2 if mode == "hma" else 1)
        ddof = v_pos_int(ddof, "ddof", minimum=0)
        if ddof > 255:
            raise ValueError("BBANDS ddof must be at most 255")
        close_expr = close_expr.cast(pl.Float64)
        mid = ma(mode, close_expr, length=length, talib=False)
        return _assemble_native_width_bbands(
            close_expr,
            mid,
            length,
            std,
            ddof,
            offset,
            props,
            preserve_null_unknown=False,
        )
