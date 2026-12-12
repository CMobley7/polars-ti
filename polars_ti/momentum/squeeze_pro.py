# -*- coding: utf-8 -*-
# =============================================================================
# Polars Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.momentum._squeeze import classify_squeeze, observation_inputs, squeeze_flags
from polars_ti.utils._validate import v_expr


def squeeze_pro(
    high: IntoExpr = "high",
    low: IntoExpr = "low",
    close: IntoExpr = "close",
    bb_length: int = 20,
    bb_std: float = 2.0,
    kc_length: int = 20,
    kc_scalar_wide: float = 2.0,
    kc_scalar_normal: float = 1.5,
    kc_scalar_narrow: float = 1.0,
    mom_length: int = 12,
    mom_smooth: int = 6,
    mamode: str = "sma",
    use_tr: bool = True,
    asint: bool = True,
    offset: int = 0,
    *,
    talib: bool = True,
) -> PlExpr:
    """Polars: Squeeze PRO (SQZPRO)

    Extended version of "TTM Squeeze" from John Carter with multiple
    Keltner Channel scalars (wide, normal, narrow).

    Sources:
        https://usethinkscript.com/threads/john-carters-squeeze-pro-indicator-for-thinkorswim-free.4021/
        https://www.tradingview.com/script/TAAt6eRX-Squeeze-PRO-Indicator-Makit0/

    Args:
        high (IntoExpr): Column name or expression for 'high'. Default: "high"
        low (IntoExpr): Column name or expression for 'low'. Default: "low"
        close (IntoExpr): Column name or expression for 'close'. Default: "close"
        bb_length (int): Bollinger Bands period. Default: 20
        bb_std (float): Bollinger Bands Std. Dev. Default: 2
        kc_length (int): Keltner Channel period. Default: 20
        kc_scalar_wide (float): Keltner Channel scalar for wider channel. Default: 2
        kc_scalar_normal (float): Keltner Channel scalar for normal channel. Default: 1.5
        kc_scalar_narrow (float): Keltner Channel scalar for narrow channel. Default: 1
        mom_length (int): Momentum Period. Default: 12
        mom_smooth (int): Smoothing Period of Momentum. Default: 6
        mamode (str): Only "ema" or "sma". Default: "sma"
        use_tr (bool): Use True Range for Keltner Channels. Default: True
        asint (bool): Use integers instead of bool. Default: True
        offset (int): How many periods to offset the result. Default: 0
        talib (bool): If True and TA-Lib installed, uses TA-Lib for Bollinger Bands
            SMA center and Keltner Channels (including True Range). Default: True

    Returns:
        pl.Expr: Struct with Float64 SQZPRO momentum and nullable SQZPRO_ON_WIDE,
            SQZPRO_ON_NORMAL, SQZPRO_ON_NARROW, SQZPRO_OFF and SQZPRO_NO flags.
            Each flag requires the observed, finite bounds it compares.
    """
    from polars_ti.volatility.bbands import _native_width_sma_bbands
    from polars_ti.volatility.kc import kc
    from polars_ti.momentum.mom import mom
    from polars_ti.ma import ma

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if high_expr is None or low_expr is None or close_expr is None:
        return None

    # Validate kc scalars
    if not (kc_scalar_wide > kc_scalar_normal > kc_scalar_narrow):
        return None

    _props = "" if use_tr else "hlr"
    _props += f"_{bb_length}_{bb_std}_{kc_length}_{kc_scalar_wide}_{kc_scalar_normal}_{kc_scalar_narrow}"

    # Calculate Bollinger Bands
    bb_struct = _native_width_sma_bbands(close_expr, length=bb_length, std=bb_std, offset=0, center_talib=talib)
    bb_lower_name = f"BBL_{bb_length}_{bb_std}"
    bb_upper_name = f"BBU_{bb_length}_{bb_std}"

    channels = tuple(
        kc(
            high_expr,
            low_expr,
            close_expr,
            length=kc_length,
            scalar=scalar,
            mamode=mamode,
            talib=talib,
            tr=use_tr,
            offset=0,
        )
        for scalar in (kc_scalar_wide, kc_scalar_normal, kc_scalar_narrow)
    )

    # Calculate momentum component
    momo = mom(close_expr, length=mom_length, talib=False, offset=0)
    sqz_val = ma(name=mamode, source=momo, length=mom_smooth, talib=False)

    name = f"SQZPRO{_props}"
    channel_names = ("_wide", "_normal", "_narrow")
    combined = pl.struct(
        bb_struct.alias("_bb"),
        *(channel.alias(label) for channel, label in zip(channels, channel_names, strict=True)),
        *observation_inputs(high_expr, low_expr, close_expr, use_tr=use_tr, talib=talib),
        sqz_val.alias("_momentum"),
    )

    def flags(ready: pl.Expr) -> tuple[pl.Expr, ...]:
        bb = pl.col("_bb")
        bb_lower, bb_upper = bb.struct.field(bb_lower_name), bb.struct.field(bb_upper_name)
        wide, normal, narrow = (
            squeeze_flags(ready, bb_lower, bb_upper, channel.struct.field("kcl"), channel.struct.field("kcu"))
            for channel in (pl.col(label) for label in channel_names)
        )
        return wide[0], normal[0], narrow[0], wide[1], wide[2]

    labels = ("SQZPRO_ON_WIDE", "SQZPRO_ON_NORMAL", "SQZPRO_ON_NARROW", "SQZPRO_OFF", "SQZPRO_NO")
    return classify_squeeze(
        combined, flags, labels, name, bb_length=bb_length, kc_length=kc_length, asint=asint, offset=offset
    )
