# -*- coding: utf-8 -*-
# =============================================================================
# Polars DRAWDOWN Implementation
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr
from polars_ti.utils._polars import POLARS_2
from polars_ti.utils._price_schema import price_field_projection, shift_materialized_price
from polars_ti.utils._validate import v_expr
from polars_ti.utils._volume import integral_dtype


def drawdown(
    close: IntoExpr,
    offset: int = 0,
) -> pl.Expr:
    """Polars: Drawdown (DD)

    Drawdown is a peak-to-trough decline during a specific period for an
    investment, trading account, or fund.

    Sources:
        https://www.investopedia.com/terms/d/drawdown.asp

    Args:
        close: Column name or pl.Expr for 'close' prices
        offset: Shift result by N periods. Default: 0

    Returns:
        pl.Expr: Struct with DD, DD_PCT, DD_LOG columns. Int8 through Int64
            closes publish DD in the corresponding unsigned width. Supported
            unsigned closes retain their original DD width.
    """
    close_expr = v_expr(close)
    if close_expr is None:
        return None

    def fields(decline: pl.Expr, ratio: pl.Expr, log_loss: pl.Expr, *, unresolved: bool = False) -> pl.Expr:
        terms = (decline, ratio, log_loss)
        if shifted:
            terms = tuple(
                shift_materialized_price(term, offset) if unresolved else term.shift(offset) for term in terms
            )
        return pl.struct(term.alias(name) for term, name in zip(terms, ("DD", "DD_PCT", "DD_LOG"), strict=True))

    peak = close_expr.cum_max()
    legacy_log = peak.log() - close_expr.log()
    shifted = bool(offset != 0)
    legacy = fields(peak - close_expr, 1 - close_expr / peak, legacy_log)

    close_type = pl.dtype_of(close_expr)
    wide_close = close_expr.cast(pl.Int128)
    wide_peak = peak.cast(pl.Int128)
    decline = wide_peak - wide_close
    # A negative peak still publishes positive zero on equality.
    ratio = pl.when((decline == 0) & (wide_peak != 0)).then(0.0).otherwise(decline / wide_peak)
    log_loss = pl.when((wide_close > 0) & (wide_peak > 0)).then((decline / wide_close).log1p()).otherwise(legacy_log)
    exact = fields(decline.cast(close_type.to_unsigned_integer()), ratio, log_loss)

    branches = {"exact": exact, "legacy": legacy}
    if POLARS_2:

        def materialized_log(prices: list[pl.Series]) -> pl.Series:
            high, current = prices
            if high.is_empty():
                return pl.Series([], dtype=pl.Float64)
            return (high.log() - current.log()).cast(pl.Float64)

        # A logarithm on an unresolved expression cannot plan in Polars 2.
        # Use its materialized input type for arithmetic before publication.
        unresolved_log = pl.map_batches([peak, close_expr], materialized_log, return_dtype=pl.Float64)
        branches["unresolved"] = fields(peak - close_expr, 1 - close_expr / peak, unresolved_log, unresolved=True)

    def route(types: tuple[pl.DataType, ...]) -> str:
        if POLARS_2 and types[0] == pl.Null:
            return "unresolved"
        return "exact" if integral_dtype(types[0]) else "legacy"

    return price_field_projection((close_expr,), route, **branches).alias("DRAWDOWN")
