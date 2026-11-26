"""Correctly rounded native RMI MIDPOINT shares of exact integer changes."""

from fractions import Fraction
from math import isfinite, ulp

import numpy as np
import polars as pl

_WINDOW_TYPES = tuple(np.dtype(code).type for code in np.typecodes["AllInteger"])
_MIN_SUBNORMAL = ulp(0.0)


def _power_of_two(exponent: pl.Expr) -> pl.Expr:
    return pl.lit(2, dtype=pl.UInt128).pow(exponent.cast(pl.UInt32))


def _stage_ordinary(state: pl.Expr) -> pl.Expr:
    """Round the scaled fraction to the nearest representable binary64, ties to even."""
    field = pl.field
    state = state.struct.with_fields(
        (field("mantissa") * field("gain")).alias("numerator"),
        (field("gain") + field("loss")).alias("denominator"),
    )
    numerator, denominator = field("numerator"), field("denominator")
    state = state.struct.with_fields(
        (denominator.bitwise_leading_zeros().cast(pl.Int32) - numerator.bitwise_leading_zeros().cast(pl.Int32)).alias(
            "rough"
        )
    )
    rough = field("rough")
    overestimate = numerator * _power_of_two(pl.max_horizontal(-rough, 0)) < denominator * _power_of_two(
        pl.max_horizontal(rough, 0)
    )
    state = state.struct.with_fields(
        pl.max_horizontal(rough - overestimate.cast(pl.Int32) + field("scale_exponent") - 52, -1074).alias("e")
    )
    shift = field("scale_exponent") - field("e")
    state = state.struct.with_fields(
        (numerator * _power_of_two(pl.max_horizontal(shift, 0))).alias("expanded"),
        (denominator * _power_of_two(pl.max_horizontal(-shift, 0))).alias("divisor"),
    )
    expanded, divisor = field("expanded"), field("divisor")
    state = state.struct.with_fields((expanded // divisor).alias("whole"), (2 * (expanded % divisor)).alias("twice"))
    whole, twice = field("whole"), field("twice")
    round_up = (twice > divisor) | ((twice == divisor) & (whole % 2 == 1))
    scaled = field("sign") * (whole + round_up.cast(pl.UInt128)).cast(pl.Float64) * pl.lit(2.0).pow(field("e"))
    return state.struct.with_fields(scaled.alias("score"))


def _wide_score(state: pl.Expr) -> pl.Expr:
    """Divide the base-2**63 limbs of a wide exact Python integer scale."""

    def append(state: pl.Expr, value: pl.Expr, name: str) -> pl.Expr:
        return state.struct.with_fields(value.alias(name))

    gain = pl.field("gain")
    denominator = gain + pl.field("loss")
    mantissa = pl.field("mantissa")
    limb = pl.lit(2**63, dtype=pl.UInt128)
    low_product = pl.field("low_product")
    middle_product = pl.field("middle_product")
    upper_product = pl.field("upper_product")
    upper_remainder = pl.field("upper_remainder")
    middle_trial = pl.field("middle_trial")
    low_trial = pl.field("low_trial")
    whole = pl.field("whole")
    remainder = pl.field("remainder")
    exponent = pl.field("exponent")
    left_factor = pl.field("left_factor")
    right_factor = pl.field("right_factor")

    state = append(state, (mantissa % limb) * gain, "low_product")
    state = append(state, ((mantissa // limb) % limb) * gain + low_product // limb, "middle_product")
    state = append(state, (mantissa // (limb * limb)) * gain + middle_product // limb, "upper_product")
    state = append(state, upper_product % denominator, "upper_remainder")
    state = append(state, upper_remainder * limb + middle_product % limb, "middle_trial")
    state = append(state, (middle_trial % denominator) * limb + low_product % limb, "low_trial")
    state = append(
        state,
        ((upper_product // denominator) * limb + middle_trial // denominator) * limb + low_trial // denominator,
        "whole",
    )
    state = append(state, low_trial % denominator, "remainder")
    state = append(state, 127 - whole.bitwise_leading_zeros().cast(pl.Int32), "exponent")
    state = append(state, _power_of_two(pl.max_horizontal(52 - exponent, 0)), "left_factor")
    state = append(state, _power_of_two(pl.max_horizontal(exponent - 52, 0)), "right_factor")
    left_quotient = whole * left_factor + (remainder * left_factor) // denominator
    left_twice_residue = 2 * ((remainder * left_factor) % denominator)
    left_round_up = (left_twice_residue > denominator) | (
        (left_twice_residue == denominator) & ((left_quotient % 2) == 1)
    )
    right_quotient = whole // right_factor
    right_twice_dropped = 2 * (whole % right_factor)
    right_round_up = (right_twice_dropped > right_factor) | (
        (right_twice_dropped == right_factor) & ((remainder > 0) | ((right_quotient % 2) == 1))
    )
    significand = (
        pl.when(exponent <= 52)
        .then(left_quotient + left_round_up.cast(pl.UInt128))
        .otherwise(right_quotient + right_round_up.cast(pl.UInt128))
    )
    scaled = significand.cast(pl.Float64) * pl.lit(2.0).pow(exponent + pl.field("scale_exponent") - 52)
    return state.struct.with_fields((pl.field("sign") * scaled).alias("score"))


def _exact_midpoint(exact: pl.Expr, integral: pl.Expr, period: int, scale: float | int) -> pl.Expr:
    scale_numerator, scale_denominator = abs(scale).as_integer_ratio()
    trailing_zeros = (scale_numerator & -scale_numerator).bit_length() - 1
    mantissa = scale_numerator >> trailing_zeros
    exponent = trailing_zeros - (scale_denominator.bit_length() - 1)
    high = exact.rolling_max(period, min_samples=period)
    low = exact.rolling_min(period, min_samples=period)
    extrema = pl.struct(high.alias("high"), low.alias("low"))
    element = pl.element()
    observed_high = element.struct.field("high")
    observed_low = element.struct.field("low")
    mixed = (observed_high > 0) & (observed_low < 0)
    high, low = pl.field("high"), pl.field("low")
    # Filter within the list so the staged arithmetic only sees mixed windows.
    state = element.filter(mixed).struct.with_fields(
        high.cast(pl.UInt128, strict=False).alias("gain"),
        (0 - low).cast(pl.UInt128, strict=False).alias("loss"),
        pl.lit(mantissa, pl.UInt128).alias("mantissa"),
        pl.lit(exponent, pl.Int32).alias("scale_exponent"),
        pl.lit(-1.0 if scale < 0 else 1.0).alias("sign"),
    )
    state = _stage_ordinary(state) if mantissa.bit_length() <= 64 else _wide_score(state)
    rounded = state.struct.field("score").first()
    singular = (
        pl.when(observed_high.is_null())
        .then(None)
        .when(observed_high > 0)
        .then(float(scale))
        .when(observed_low < 0)
        .then(0.0)
        .otherwise(pl.lit(0.0) / pl.lit(0.0))
        .first()
    )
    # A null count makes excluded rows null lists without packing their extrema.
    # Keep the list boundary so outer streaming reductions retain the source shape.
    count = pl.when(integral).then(pl.lit(1, pl.UInt32))
    return extrema.repeat_by(count).list.agg(pl.coalesce(rounded, singular))


def native_integer_midpoint_score(
    change: pl.Expr,
    integral: pl.Expr,
    quotient: pl.Expr,
    historical: pl.Expr,
    length: int,
    scalar: float,
) -> pl.Expr:
    """Correct native integer MIDPOINT scores while preserving the historical quotient's dtype."""
    kind = type(length)
    if issubclass(kind, int):
        period = int.__index__(length)
    elif any(kind is accepted for accepted in _WINDOW_TYPES):
        period = int(length)
    else:
        return historical
    if period <= 1 or not any(type(scalar) is accepted for accepted in (int, bool, float, np.float64, Fraction)):
        return historical
    # Original Polars arithmetic has already validated the supplied scalar.
    scale = int(scalar) if type(scalar) in (int, bool) else float(scalar)
    if not isfinite(scale) or scale == 0:
        return historical
    # The lag can also expand. Inspect the library-built difference so a
    # caller's expression subclass keeps its own metadata behavior.
    expands = change.meta.has_multiple_outputs()
    change = pl.coalesce(change, pl.lit(None, pl.Int128)) if expands else change
    score = _exact_midpoint(change, pl.lit(True) if expands else integral, period, scale)
    positive = scale > 0
    if abs(scale) == _MIN_SUBNORMAL:
        # Equal gain and loss can round both complementary shares to zero.
        interior = pl.when(integral).then(1.0 if positive else -1.0)
        quotient = quotient.clip(lower_bound=interior) if positive else quotient.clip(upper_bound=interior)
    # On eligible rows the share and quotient have the same sign. Clip to the
    # opposite-signed score so the final subtraction from signed zero is exact.
    # Keeping the weak literal's subtraction preserves the Float32 context.
    # Match the literal kind on excluded prices, including Boolean schemas on empty input.
    zero = False if type(scalar) is bool else 0 if type(scalar) is int else -0.0
    origin = pl.when(integral).then(zero).otherwise(scalar)
    bounded = quotient.clip(upper_bound=-score) if positive else quotient.clip(lower_bound=-score)
    return origin - bounded
