# -*- coding: utf-8 -*-
# =============================================================================
# Polars CDL_ADVANCEBLOCK Implementation
# =============================================================================
"""Candle Pattern: Advance Block."""

from typing import Any

import numpy as np

from polars_ti._typing import IntoExpr, PlExpr
from polars_ti.candles._cdl_math import (
    CandleArrays,
    CandleSetting,
    candle_average,
    candle_avg_period,
    candle_total,
    run_pattern,
)


def _detect(ca: CandleArrays, out: np.ndarray, **kwargs: Any) -> None:
    # Settings and their avg periods
    shadow_short_period = candle_avg_period(CandleSetting.ShadowShort)
    shadow_long_period = candle_avg_period(CandleSetting.ShadowLong)
    near_period = candle_avg_period(CandleSetting.Near)
    far_period = candle_avg_period(CandleSetting.Far)
    body_long_period = candle_avg_period(CandleSetting.BodyLong)

    # Lookback: max(all avg periods) + 2
    lookback = (
        max(
            shadow_long_period,
            shadow_short_period,
            far_period,
            near_period,
            body_long_period,
        )
        + 2
    )
    start_idx = lookback
    if start_idx >= len(out):
        return

    arr_bl = ca._ranges[CandleSetting.BodyLong]
    arr_fr = ca._ranges[CandleSetting.Far]
    arr_nr = ca._ranges[CandleSetting.Near]
    arr_sl = ca._ranges[CandleSetting.ShadowLong]
    arr_ss = ca._ranges[CandleSetting.ShadowShort]

    # Trailing indices
    shadow_short_trail = start_idx - shadow_short_period
    shadow_long_trail = start_idx - shadow_long_period
    near_trail = start_idx - near_period
    far_trail = start_idx - far_period
    body_long_trail = start_idx - body_long_period

    # Seed ShadowShort totals [2], [1], [0]
    ss_total_2 = candle_total(arr_ss[shadow_short_trail - 2 : start_idx - 2])
    ss_total_1 = candle_total(arr_ss[shadow_short_trail - 1 : start_idx - 1])
    ss_total_0 = candle_total(arr_ss[shadow_short_trail:start_idx])
    # Seed ShadowLong totals [1], [0]
    sl_total_1 = candle_total(arr_sl[shadow_long_trail - 1 : start_idx - 1])
    sl_total_0 = candle_total(arr_sl[shadow_long_trail:start_idx])
    # Seed Near totals [2], [1]
    near_total_2 = candle_total(arr_nr[near_trail - 2 : start_idx - 2])
    near_total_1 = candle_total(arr_nr[near_trail - 1 : start_idx - 1])
    # Seed Far totals [2], [1]
    far_total_2 = candle_total(arr_fr[far_trail - 2 : start_idx - 2])
    far_total_1 = candle_total(arr_fr[far_trail - 1 : start_idx - 1])
    # Seed BodyLong total (applied to i-2)
    body_long_total = candle_total(arr_bl[body_long_trail - 2 : start_idx - 2])
    O = ca.open
    C = ca.close

    for i in range(start_idx, len(out)):
        if (
            # 1st white
            ca.color[i - 2] == 1
            # 2nd white
            and ca.color[i - 1] == 1
            # 3rd white
            and ca.color[i] == 1
            # Consecutive higher closes
            and C[i] > C[i - 1]
            and C[i - 1] > C[i - 2]
            # 2nd opens within/near 1st real body
            and O[i - 1] > O[i - 2]
            and O[i - 1] <= C[i - 2] + candle_average(CandleSetting.Near, near_total_2)
            # 3rd opens within/near 2nd real body
            and O[i] > O[i - 1]
            and O[i] <= C[i - 1] + candle_average(CandleSetting.Near, near_total_1)
            # 1st: long real body
            and ca.real_body[i - 2] > candle_average(CandleSetting.BodyLong, body_long_total)
            # 1st: short upper shadow
            and ca.upper_shadow[i - 2] < candle_average(CandleSetting.ShadowShort, ss_total_2)
            # Signs of weakening (any of 4 sub-conditions)
            and (
                # Sub-condition 1: 2nd far smaller than 1st AND
                # 3rd not longer than 2nd
                (
                    ca.real_body[i - 1] < ca.real_body[i - 2] - candle_average(CandleSetting.Far, far_total_2)
                    and ca.real_body[i] < ca.real_body[i - 1] + candle_average(CandleSetting.Near, near_total_1)
                )
                # Sub-condition 2: 3rd far smaller than 2nd
                or (ca.real_body[i] < ca.real_body[i - 1] - candle_average(CandleSetting.Far, far_total_1))
                # Sub-condition 3: progressively smaller bodies AND
                # (3rd or 2nd has non-short upper shadow)
                or (
                    ca.real_body[i] < ca.real_body[i - 1]
                    and ca.real_body[i - 1] < ca.real_body[i - 2]
                    and (
                        ca.upper_shadow[i] > candle_average(CandleSetting.ShadowShort, ss_total_0)
                        or ca.upper_shadow[i - 1] > candle_average(CandleSetting.ShadowShort, ss_total_1)
                    )
                )
                # Sub-condition 4: 3rd smaller than 2nd AND
                # 3rd has long upper shadow
                or (
                    ca.real_body[i] < ca.real_body[i - 1]
                    and ca.upper_shadow[i] > candle_average(CandleSetting.ShadowLong, arr_sl[i])
                )
            )
        ):
            out[i] = -100  # Always bearish

        # Update ShadowShort totals [2], [1], [0]
        ss_total_2 += arr_ss[i - 2] - arr_ss[shadow_short_trail - 2]
        ss_total_1 += arr_ss[i - 1] - arr_ss[shadow_short_trail - 1]
        ss_total_0 += arr_ss[i] - arr_ss[shadow_short_trail]

        # Update ShadowLong totals [1], [0]
        sl_total_1 += arr_sl[i - 1] - arr_sl[shadow_long_trail - 1]
        sl_total_0 += arr_sl[i] - arr_sl[shadow_long_trail]

        # Update Far and Near totals [2], [1]
        far_total_2 += arr_fr[i - 2] - arr_fr[far_trail - 2]
        far_total_1 += arr_fr[i - 1] - arr_fr[far_trail - 1]
        near_total_2 += arr_nr[i - 2] - arr_nr[near_trail - 2]
        near_total_1 += arr_nr[i - 1] - arr_nr[near_trail - 1]

        # Update BodyLong total (applied to i-2)
        body_long_total += arr_bl[i - 2] - arr_bl[body_long_trail - 2]

        shadow_short_trail += 1
        shadow_long_trail += 1
        near_trail += 1
        far_trail += 1
        body_long_trail += 1


def cdl_advanceblock(
    open_: IntoExpr,
    high: IntoExpr,
    low: IntoExpr,
    close: IntoExpr,
    scalar: float = 100.0,
    offset: int = 0,
    talib: bool = True,
) -> PlExpr:
    """Polars: Candle Pattern - Advance Block.

    Args:
        open_: Column name or pl.Expr for 'open' prices.
        high: Column name or pl.Expr for 'high' prices.
        low: Column name or pl.Expr for 'low' prices.
        close: Column name or pl.Expr for 'close' prices.
        scalar: Result multiplier. Default: 100.0
        offset: Shift result by N periods. Default: 0
        talib: Use TA-Lib when installed. Default: True

    Returns:
        pl.Expr: CDL_ADVANCEBLOCK expression (-scalar / 0).
    """
    return run_pattern(
        open_,
        high,
        low,
        close,
        _detect,
        "CDL_ADVANCEBLOCK",
        "ADVANCEBLOCK",
        scalar=scalar,
        offset=offset,
        talib=talib,
    )
