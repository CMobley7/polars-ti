# -*- coding: utf-8 -*-
# =============================================================================
# Polars Implementation
# =============================================================================
import numpy as np
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.momentum._squeeze import classify_squeeze, observation_inputs, squeeze_flags
from polars_ti.utils._price import price_average
from polars_ti.utils._validate import v_expr, v_pos_int


def squeeze(
    high: IntoExpr = "high",
    low: IntoExpr = "low",
    close: IntoExpr = "close",
    bb_length: int = 20,
    bb_std: float = 2.0,
    kc_length: int = 20,
    kc_scalar: float = 1.5,
    mom_length: int = 12,
    mom_smooth: int = 6,
    mamode: str = "sma",
    use_tr: bool = True,
    lazybear: bool = False,
    asint: bool = True,
    offset: int = 0,
    *,
    talib: bool = True,
) -> PlExpr:
    """Polars: Squeeze (SQZ)

    The default is based on John Carter's "TTM Squeeze" indicator, as
    discussed in his book "Mastering the Trade" (chapter 11). The Squeeze
    indicator captures the relationship between Bollinger Bands® and
    Keltner's Channels.

    Sources:
        https://tradestation.tradingappstore.com/products/TTMSqueeze
        https://www.tradingview.com/scripts/lazybear/
        https://stockcharts.com/school/doku.php?id=chart_school:technical_indicators:indicators_ttm_squeeze

    Args:
        high (IntoExpr): Column name or expression for 'high'. Default: "high"
        low (IntoExpr): Column name or expression for 'low'. Default: "low"
        close (IntoExpr): Column name or expression for 'close'. Default: "close"
        bb_length (int): Bollinger Bands period. Default: 20
        bb_std (float): Bollinger Bands Std. Dev. Default: 2
        kc_length (int): Keltner Channel period. LazyBear requires at least
            two bars for its regression. Standard SMA mode supports one bar.
            Default: 20
        kc_scalar (float): Keltner Channel scalar. Default: 1.5
        mom_length (int): Momentum Period. Default: 12
        mom_smooth (int): Smoothing Period of Momentum. Default: 6
        mamode (str): Only "ema" or "sma". Default: "sma"
        use_tr (bool): Use True Range for Keltner Channels. Default: True
        lazybear (bool): Use LazyBear's TradingView implementation. Default: False
        asint (bool): Use integers instead of bool. Default: True
        offset (int): How many periods to offset the result. Default: 0
        talib (bool): If True and TA-Lib installed, uses TA-Lib for Bollinger Bands
            SMA center, Keltner Channels (including True Range), and LazyBear linear
            regression. Default: True

    Returns:
        pl.Expr: Struct with Float64 SQZ momentum and nullable SQZ_ON,
            SQZ_OFF and SQZ_NO flags. A flag requires observed, finite bands.
    """
    from polars_ti.volatility.bbands import _native_width_sma_bbands
    from polars_ti.volatility.kc import kc
    from polars_ti.momentum.mom import mom
    from polars_ti.overlap.linreg import linreg
    from polars_ti.ma import ma

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    if high_expr is None or low_expr is None or close_expr is None:
        return None

    # The LazyBear rolling extrema must still reject durations as row counts.
    if lazybear and not isinstance(kc_length, np.timedelta64):
        kc_length = v_pos_int(kc_length, "kc_length", minimum=2)

    _props = "" if use_tr else "hlr"
    _props += f"_{bb_length}_{bb_std}_{kc_length}_{kc_scalar}"
    _props += "_LB" if lazybear else ""

    # Calculate Bollinger Bands - get struct fields
    bb_struct = _native_width_sma_bbands(close_expr, length=bb_length, std=bb_std, offset=0, center_talib=talib)
    bb_lower_name = f"BBL_{bb_length}_{bb_std}"
    bb_upper_name = f"BBU_{bb_length}_{bb_std}"

    # Calculate Keltner Channels - get struct fields
    # OLD squeeze never threaded ``talib`` into kc(), so its internal
    # true_range defaulted to TA-Lib's TRANGE (TR[0]=NaN) when TA-Lib is
    # installed. Mirror that default so the KC band warmup aligns with the
    # golden (off-by-one otherwise on the first valid squeeze classification).
    kc_struct = kc(
        high_expr,
        low_expr,
        close_expr,
        length=kc_length,
        scalar=kc_scalar,
        mamode=mamode,
        talib=talib,
        tr=use_tr,
        offset=0,
    )

    # Calculate momentum component
    if lazybear:
        # LazyBear mode (matches f158f3e squeeze(lazybear=True)):
        #   avg_ = 0.5 * (0.5 * (HH + LL) + KC_middle)
        #   SQZ  = linreg(close - avg_, length=kc_length)   (tsf default False)
        # Reuse the Keltner Channel MIDDLE (basis) band already derived above so
        # the basis stays consistent with the KC bands used for classification.
        highest_high = high_expr.rolling_max(window_size=kc_length)
        lowest_low = low_expr.rolling_min(window_size=kc_length)
        kc_mid = kc_struct.struct.field("kcb")
        avg_ = 0.5 * (price_average(highest_high, lowest_low) + kc_mid)
        sqz_val = linreg(close_expr - avg_, length=kc_length, talib=talib, offset=0)
    else:
        # Standard mode: smoothed momentum
        momo = mom(close_expr, length=mom_length, talib=False, offset=0)
        sqz_val = ma(name=mamode, source=momo, length=mom_smooth, talib=False)

    name = f"SQZ{_props}"
    combined = pl.struct(
        bb_struct.alias("_bb"),
        kc_struct.alias("_kc"),
        *observation_inputs(high_expr, low_expr, close_expr, use_tr=use_tr, talib=talib),
        sqz_val.alias("_momentum"),
    )

    def flags(ready: pl.Expr) -> tuple[pl.Expr, ...]:
        bb, kc_bounds = pl.col("_bb"), pl.col("_kc")
        return squeeze_flags(
            ready,
            bb.struct.field(bb_lower_name),
            bb.struct.field(bb_upper_name),
            kc_bounds.struct.field("kcl"),
            kc_bounds.struct.field("kcu"),
        )

    labels = ("SQZ_ON", "SQZ_OFF", "SQZ_NO")
    return classify_squeeze(
        combined, flags, labels, name, bb_length=bb_length, kc_length=kc_length, asint=asint, offset=offset
    )
