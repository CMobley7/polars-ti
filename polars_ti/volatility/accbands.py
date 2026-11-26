# -*- coding: utf-8 -*-
# =============================================================================
# Polars ACCBANDS Implementation (pl_ma composition + TA-Lib option)
# =============================================================================
import numpy as np
import polars as pl
from numpy.typing import NDArray

from polars_ti._typing import IntoExpr
from polars_ti.maps import Imports
from polars_ti.utils import v_talib
from polars_ti.utils._math import non_zero_range
from polars_ti.utils._price import (
    c_first_row,
    c_period,
    legacy_float_array,
    needs_wide_prices,
    price_difference,
    price_sum,
)
from polars_ti.utils._validate import v_expr


def _accbands_c_exact(
    frame: pl.DataFrame, length: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    from talib import SMA

    names = ("_high", "_low", "_close")
    start = c_first_row(frame, *names)
    if start == len(frame):
        return np.full(len(frame), np.nan), np.full(len(frame), np.nan), np.full(len(frame), np.nan)

    high, low, close = (pl.col(name) for name in names)
    width = price_difference(high, low)
    total = price_sum(high, low)
    # The C band factor uses a relative zero test to handle cancellation.
    scale = high.cast(pl.Float64).abs() + low.cast(pl.Float64).abs()
    factor = pl.when(total.abs() <= 1e-14 * scale).then(0.0).otherwise(4 * width / total)
    bands = frame.slice(start).select(
        (high.cast(pl.Float64) * (1 + factor)).alias("upper"),
        close.cast(pl.Float64),
        (low.cast(pl.Float64) * (1 - factor)).alias("lower"),
    )
    prefix = np.full(start, np.nan)
    upper, middle, lower = (np.concatenate((prefix, SMA(band.to_numpy(), timeperiod=length))) for band in bands)
    return upper, middle, lower


def accbands(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    length: int = 20,
    c: float = 4.0,
    mamode: str = "sma",
    talib: bool = True,
    offset: int = 0,
) -> pl.Expr:
    """Polars: Acceleration Bands (ACCBANDS)

    Plots upper and lower envelope bands around a moving average.

    Uses TA-Lib when available and talib=True, otherwise uses pl_ma composition.

    Sources:
        https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/acceleration-bands-abands/

    Args:
        high: Column name or pl.Expr for 'high'
        low: Column name or pl.Expr for 'low'
        close: Column name or pl.Expr for 'close'
        length: MA period. Default: 20
        c: Multiplier. Default: 4.0
        mamode: MA type ('sma', 'ema', etc.). Default: 'sma'
        talib: If True and TA-Lib installed, uses TA-Lib. Default: True
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: Struct with ACCBL, ACCBM, ACCBU columns
    """
    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if high_expr is None or low_expr is None or close_expr is None:
        return None

    _length = length
    _c = c
    _mamode = mamode.lower() if isinstance(mamode, str) else "sma"
    _offset = offset
    # TA-Lib ACCBANDS is fixed at multiplier c=4.0 and an SMA; `c` sits inside
    # low*(1 - hl_ratio) (non-linear, no clean rescale), so honor non-default c or
    # mamode by falling through to the native path (which applies both).
    _use_talib = Imports["talib"] and v_talib(talib) and _c == 4.0 and _mamode == "sma"

    if _use_talib:
        # TA-Lib path: use map_batches for direct TA-Lib ACCBANDS call
        def compute_accbands_talib(struct: pl.Series) -> pl.Series:
            from talib import ACCBANDS

            df = struct.struct.unnest()
            high, low, close = (df[name] for name in ("_high", "_low", "_close"))
            if needs_wide_prices(high, low):
                effective = c_period(_length, ACCBANDS, 3, default=20)
                upper, mid, lower = _accbands_c_exact(df, effective)
            else:
                highs, lows, closes = (legacy_float_array(column) for column in (high, low, close))
                if df.is_empty():
                    probe = np.zeros(1, dtype=np.float64)
                    upper, mid, lower = (part[:0] for part in ACCBANDS(probe, probe, probe, timeperiod=_length))
                else:
                    upper, mid, lower = ACCBANDS(highs, lows, closes, timeperiod=_length)

            if _offset != 0:
                lower = np.roll(lower, _offset)
                mid = np.roll(mid, _offset)
                upper = np.roll(upper, _offset)
                if _offset > 0:
                    lower[:_offset] = np.nan
                    mid[:_offset] = np.nan
                    upper[:_offset] = np.nan
                else:
                    lower[_offset:] = np.nan
                    mid[_offset:] = np.nan
                    upper[_offset:] = np.nan

            return pl.DataFrame(
                {
                    f"ACCBL_{_length}": lower,
                    f"ACCBM_{_length}": mid,
                    f"ACCBU_{_length}": upper,
                }
            ).to_struct(f"ACCBANDS_{_length}")

        return (
            pl.struct(
                [
                    high_expr.alias("_high"),
                    low_expr.alias("_low"),
                    close_expr.alias("_close"),
                ]
            )
            .map_batches(
                compute_accbands_talib,
                return_dtype=pl.Struct(
                    [
                        pl.Field(f"ACCBL_{length}", pl.Float64),
                        pl.Field(f"ACCBM_{length}", pl.Float64),
                        pl.Field(f"ACCBU_{length}", pl.Float64),
                    ]
                ),
            )
            .alias(f"ACCBANDS_{length}")
        )
    else:
        # Polars composition path using pl_ma
        from polars_ti.ma import ma

        # High-Low range with non-zero protection
        hl_range = non_zero_range(high_expr, low_expr)

        # hl_ratio = c * hl_range / (high + low)
        hl_ratio = (pl.lit(c) * hl_range) / price_sum(high_expr, low_expr)

        # Lower = low * (1 - hl_ratio), Upper = high * (1 + hl_ratio)
        lower_raw = low_expr * (pl.lit(1.0) - hl_ratio)
        upper_raw = high_expr * (pl.lit(1.0) + hl_ratio)

        # Apply MA to each using pl_ma dispatcher
        lower = ma(name=mamode, source=lower_raw, length=length, talib=False)
        mid = ma(name=mamode, source=close_expr, length=length, talib=False)
        upper = ma(name=mamode, source=upper_raw, length=length, talib=False)

        if offset != 0:
            lower = lower.shift(offset)
            mid = mid.shift(offset)
            upper = upper.shift(offset)

        return pl.struct(
            [
                lower.alias(f"ACCBL_{length}"),
                mid.alias(f"ACCBM_{length}"),
                upper.alias(f"ACCBU_{length}"),
            ]
        ).alias(f"ACCBANDS_{length}")
