# -*- coding: utf-8 -*-
# =============================================================================
# Polars ICHIMOKU Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.utils._price import c_window_result
from polars_ti.utils._validate import v_expr, v_pos_int, v_talib_route
from polars_ti.overlap.midprice import midprice


def ichimoku(
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    tenkan: int = 9,
    kijun: int = 26,
    senkou: int = 52,
    include_chikou: bool = True,
    lookahead: bool = True,
    offset: int = 0,
    forward: bool = False,
    *,
    talib: bool | None = None,
) -> pl.Expr:
    """Polars: Ichimoku Kinkō Hyō

    Developed Pre WWII as a forecasting model for financial markets.

    WARNING: This function may leak future data when used for machine learning
        if lookahead=True (default). Set lookahead=False to avoid data leakage.

    Args:
        high: Column name or pl.Expr for 'high' prices
        low: Column name or pl.Expr for 'low' prices
        close: Column name or pl.Expr for 'close' prices
        tenkan: Tenkan period. Default: 9
        kijun: Kijun period. Default: 26
        senkou: Senkou period. Default: 52
        include_chikou: Whether to include chikou span. Default: True
        lookahead: If False, excludes chikou span to prevent data leakage. Default: True
        offset: Shift result by N periods. Default: 0
        forward: If True, also emit the forward-projected ("future cloud") Senkou
            Span A/B as ``ISA_<tenkan>_F`` / ``ISB_<kijun>_F``. These carry the
            un-shifted span values that OLD pandas-ta returned as its separate
            forward DataFrame; the future cloud is obtained by projecting them
            ``kijun`` bars ahead (e.g. ``col.tail(kijun).shift(-1)``). Since a
            Polars expression cannot append future rows, the projection is
            exposed as row-aligned columns instead. Default: False
        talib: None takes the Tenkan, Kijun and Senkou B midpoints from TA-Lib's
            MIDPRICE, if installed, when all periods are from 2 to 100,000, and
            the native route otherwise. True raises an error for other periods,
            False is always native. The C ICHIMOKU function starts every line at
            the slowest one. Default: None

    Returns:
        pl.Expr: Struct expression with ISA, ISB, ITS, IKS, optionally ICS, and
            optionally the forward-projection columns when ``forward=True``.
    """
    tenkan = v_pos_int(tenkan, "tenkan")
    kijun = v_pos_int(kijun, "kijun")
    senkou = v_pos_int(senkou, "senkou")
    if not lookahead:
        include_chikou = False

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    close_expr = v_expr(close)

    use_talib = v_talib_route(
        talib,
        all(2 <= period <= 100_000 for period in (tenkan, kijun, senkou)),
        f"periods from 2 to 100000, got tenkan={tenkan}, kijun={kijun}, senkou={senkou}",
    )

    def midline(length: int) -> pl.Expr:
        """Return the midpoint of the rolling high and low."""
        if not use_talib:
            return midprice(high_expr, low_expr, length=length, talib=False)

        def compute_midline_talib(struct: pl.Series) -> pl.Series:
            from talib import MIDPRICE

            frame = struct.struct.unnest()
            return c_window_result(MIDPRICE, (frame["high"], frame["low"]), length)

        return pl.struct(high=high_expr, low=low_expr).map_batches(compute_midline_talib, return_dtype=pl.Float64)

    tenkan_sen = midline(tenkan)
    kijun_sen = midline(kijun)
    senkou_b = midline(senkou)

    # Span A = (tenkan + kijun) / 2
    span_a = 0.5 * (tenkan_sen + kijun_sen)

    # Spans shifted forward by kijun - 1 (Polars shift moves later rows down)
    span_a_shifted = span_a.shift(kijun - 1)
    span_b_shifted = senkou_b.shift(kijun - 1)

    # Chikou span = close shifted backward
    chikou_span = close_expr.shift(-kijun + 1)

    # Forward-projection ("future cloud") spans: the un-shifted Span A/B that
    # OLD pandas-ta returned in its separate forward DataFrame.
    span_a_forward = span_a
    span_b_forward = senkou_b

    if offset != 0:
        tenkan_sen = tenkan_sen.shift(offset)
        kijun_sen = kijun_sen.shift(offset)
        span_a_shifted = span_a_shifted.shift(offset)
        span_b_shifted = span_b_shifted.shift(offset)
        chikou_span = chikou_span.shift(offset)
        span_a_forward = span_a_forward.shift(offset)
        span_b_forward = span_b_forward.shift(offset)

    isa_name = f"ISA_{tenkan}"
    isb_name = f"ISB_{kijun}"
    its_name = f"ITS_{tenkan}"
    iks_name = f"IKS_{kijun}"
    ics_name = f"ICS_{kijun}"

    struct_fields = [
        span_a_shifted.alias(isa_name),
        span_b_shifted.alias(isb_name),
        tenkan_sen.alias(its_name),
        kijun_sen.alias(iks_name),
    ]
    if include_chikou:
        struct_fields.append(chikou_span.alias(ics_name))
    if forward:
        struct_fields.append(span_a_forward.alias(f"{isa_name}_F"))
        struct_fields.append(span_b_forward.alias(f"{isb_name}_F"))

    return pl.struct(struct_fields).alias(f"ICHIMOKU_{tenkan}_{kijun}_{senkou}")
