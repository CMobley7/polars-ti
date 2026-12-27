"""Pre-operation widening for price arithmetic in native and batched expressions."""

from collections.abc import Callable
from numbers import Integral

import numpy as np
import polars as pl
import polars.selectors as cs
from numba import njit
from numpy.typing import NDArray

from polars_ti.utils._polars import POLARS_21

_EXCLUDED_INTEGERS = cs.by_dtype(pl.Int128, pl.UInt128)
_SUPPORTED_INTEGERS = cs.integer() - _EXCLUDED_INTEGERS
_WIDE_INTEGERS = (pl.Int64, pl.UInt64)
_NAN = float("nan")
_C_DEFAULT_PERIOD = -(2**31)
# Our window averages are exact to about 4e-16, and the smallest real distance
# between a price and its average measured so far is 4e-10.
_PRICE_TOLERANCE = 1e-12


def integral_prices(*prices: pl.Expr) -> pl.Expr:
    """Match the original expression dtypes eligible for signed Int128 arithmetic."""
    return pl.all_horizontal(pl.dtype_of(price).matches(_SUPPORTED_INTEGERS) for price in prices)


def declared_decimal_prices(*prices: pl.Expr) -> pl.Expr:
    """Check declared Decimal types before dynamic expressions are materialized."""
    return pl.any_horizontal(pl.dtype_of(price).matches(cs.decimal()) for price in prices)


def wide_price_route(*prices: pl.Expr) -> pl.Expr:
    """Select a wide-integral operation from its original expression dtypes."""
    return integral_prices(*prices) & pl.any_horizontal(
        pl.dtype_of(price).matches(cs.by_dtype(*_WIDE_INTEGERS)) for price in prices
    )


def wide_price(price: pl.Expr) -> pl.Expr:
    """Widen an eligible price while allowing unselected expressions to typecheck."""
    return price.cast(pl.Int128, strict=False)


def finite_observation(price: pl.Expr) -> pl.Expr:
    """Test availability without using the predicate cast for price arithmetic."""
    # Polars does not accept Decimal in is_finite. All supported Decimal and
    # integer values fit within Float64's finite range.
    return price.cast(pl.Float64).is_finite()


def price_difference(
    left: pl.Expr, right: pl.Expr, *, absolute: bool = False, dtype_from: pl.Expr | None = None
) -> pl.Expr:
    """Compute a real-valued price difference, with optional pre-conversion magnitude."""
    legacy = left - right
    exact = wide_price(left) - wide_price(right)
    if absolute:
        legacy = legacy.abs()
        exact = exact.abs()
    target = pl.dtype_of(legacy / 1 if dtype_from is None else dtype_from)
    return pl.when(integral_prices(left, right)).then(exact.cast(target)).otherwise(legacy.cast(target)).cast(target)


def _combine(left: pl.Expr, right: pl.Expr, weight: int) -> pl.Expr:
    return left + right if weight > 0 else left - right


def _weighted(price: pl.Expr, weight: int) -> pl.Expr:
    return price if abs(weight) == 1 else abs(weight) * price


def _cast_exact_operand(operand: pl.Expr, target: pl.DataTypeExpr) -> pl.Expr:
    # A historical fixed-width integer operator consumes a residue at its
    # own width. Preserve that conversion without masking an observed operand.
    return (
        pl.when(target.matches(cs.integer()))
        .then(operand.cast(target, strict=False, wrap_numerical=True))
        .otherwise(operand.cast(target, strict=False))
    )


def _linear_price(prices: tuple[pl.Expr, ...], weights: tuple[int, ...], divisor: int | float | None) -> pl.Expr:
    """Preserve the historical operation order while widening eligible integral prefixes."""
    legacy = fallback = _weighted(prices[0], weights[0])
    exact = _weighted(wide_price(prices[0]), weights[0])
    for index, (price, weight) in enumerate(zip(prices[1:], weights[1:], strict=True), start=1):
        term = _weighted(price, weight)
        wide_term = _weighted(wide_price(price), weight)
        next_legacy = _combine(legacy, term, weight)
        target = pl.dtype_of(next_legacy)
        operation = _combine(fallback, term, weight)
        integer_prefix = integral_prices(*prices[:index])
        integer_term = integral_prices(price)
        prefix_has_arithmetic = index > 1 or abs(weights[0]) > 1

        # Only widen the original integral subtrees. Once an operation has
        # crossed a type boundary, its result keeps the historical coercion.
        fallback = (
            pl.when(integer_prefix & ~integer_term & prefix_has_arithmetic)
            .then(_combine(_cast_exact_operand(exact, target), term, weight).cast(target))
            .when(~integer_prefix & integer_term & (abs(weight) > 1))
            .then(_combine(fallback, _cast_exact_operand(wide_term, target), weight).cast(target))
            .otherwise(operation.cast(target))
        )
        legacy = next_legacy
        exact = _combine(exact, wide_term, weight)

    if divisor is None:
        target = pl.dtype_of(legacy / 1)
    else:
        legacy = legacy / pl.lit(divisor)
        fallback = fallback / pl.lit(divisor)
        exact = exact / pl.lit(divisor)
        target = pl.dtype_of(legacy)

    # Keep the legacy arm uncast after division. On the floor, a Decimal
    # divided by a floating literal plans as Decimal and materializes as Float64.
    corrected = pl.when(integral_prices(*prices)).then(exact.cast(target))
    return corrected.otherwise(fallback if divisor is not None else fallback.cast(target))


def price_average(*prices: pl.Expr, weights: tuple[int, ...] | None = None, floating_divisor: bool = False) -> pl.Expr:
    """Average exact eligible integer combinations with the caller's divisor type."""
    factors = (1,) * len(prices) if weights is None else weights
    total = sum(factors)
    return _linear_price(prices, factors, float(total) if floating_divisor else total)


def price_sum(left: pl.Expr, right: pl.Expr) -> pl.Expr:
    """Return a real-valued sum formed before converting eligible prices."""
    return _linear_price((left, right), (1, 1), None)


def money_flow_numerator(high: pl.Expr, low: pl.Expr, close: pl.Expr) -> pl.Expr:
    """Compute the signed close-location numerator before real division."""
    return _linear_price((close, high, low), (2, -1, -1), None)


def needs_wide_prices(*prices: pl.Series) -> bool:
    """Select exact batch arithmetic from the declared price dtypes."""
    return all(price.dtype.is_integer() and price.dtype not in (pl.Int128, pl.UInt128) for price in prices) and any(
        price.dtype in _WIDE_INTEGERS for price in prices
    )


def needs_wide_sum(*prices: pl.Series, weights: tuple[int, ...] | None = None) -> bool:
    """Check the total, its prefixes and standalone weighted terms for wide integers."""
    return any(needs_wide_prices(*prices[:end]) for end in range(2, len(prices) + 1)) or (
        weights is not None
        and any(abs(weight) > 1 and needs_wide_prices(price) for price, weight in zip(prices, weights, strict=True))
    )


def legacy_float_array(values: pl.Series) -> NDArray[np.float64]:
    """Convert to doubles, preserving the historical nullable 128-bit lane."""
    if POLARS_21 and values.dtype in (pl.Int128, pl.UInt128) and (values.is_empty() or values.has_nulls()):
        # The old NumPy interop used a floating buffer for nullable integers.
        # Newer Polars also rejects that representation for 128-bit input.
        values = values.cast(pl.Float64)
    return values.to_numpy().astype(np.float64)


def price_tolerance(*prices: pl.Series) -> float:
    """Return the relative difference up to which two prices count as equal.

    Float32 stores prices less precisely than the calculation, so its precision decides there.
    """
    precisions = (float(np.finfo(np.float32).eps) for price in prices if price.dtype == pl.Float32)
    return max((_PRICE_TOLERANCE, *precisions))


@njit(cache=True)
def equal_prices(left: float, right: float, tolerance: float) -> bool:
    """Decide whether two prices differ by no more than rounding.

    The smaller magnitude sets the scale, so an infinite price equals no finite one.
    """
    return abs(left - right) <= tolerance * min(abs(left), abs(right))


def as_c_prices(
    frame: pl.DataFrame, names: tuple[str, ...], *, legacy_excluded_conversion: bool = False
) -> pl.DataFrame:
    """Keep eligible integers exact and use binary64 for the other C inputs.

    Oscillators can opt into the historical array conversion for excluded
    128-bit sources, including its existing conversion errors.
    """
    if legacy_excluded_conversion:
        frame = frame.with_columns(
            pl.Series(name, legacy_float_array(frame[name]))
            for name in names
            if frame[name].dtype in (pl.Int128, pl.UInt128)
        )
    return frame.with_columns(
        pl.col(name).cast(pl.Float64)
        for name in names
        if not frame[name].dtype.is_integer() or frame[name].dtype in (pl.Int128, pl.UInt128)
    )


def c_first_row(frame: pl.DataFrame, *names: str) -> int:
    """Find the first jointly available row using the TA-Lib Python prefix rule."""
    valid = [
        pl.col(name).is_not_null() if frame[name].dtype.is_integer() else pl.col(name).cast(pl.Float64).is_not_nan()
        for name in names
    ]
    first = frame.select(pl.all_horizontal(valid).fill_null(False).arg_true().first()).item()
    return len(frame) if first is None else first


def c_price_result(frame: pl.DataFrame, result: pl.Expr) -> pl.Series:
    """Evaluate a corrected batch expression with the C route's Float64 NaNs."""
    return frame.select(result.cast(pl.Float64).fill_null(_NAN)).to_series()


def c_price_average(
    struct: pl.Series,
    names: tuple[str, ...],
    compute: Callable[..., NDArray[np.float64]],
    *,
    weights: tuple[int, ...] | None = None,
) -> pl.Series:
    """Use exact arithmetic when an accelerated average has eligible wide prices."""
    # The Python wrapper's zero-lookback calls require a nonempty input.
    if struct.is_empty():
        return pl.Series([], dtype=pl.Float64)
    frame = struct.struct.unnest()
    operands = tuple(frame[name] for name in names)
    if needs_wide_sum(*operands, weights=weights):
        result = price_average(*(pl.col(name) for name in names), weights=weights)
        return c_price_result(as_c_prices(frame, names), result)
    return pl.Series(compute(*(legacy_float_array(price) for price in operands)))


def c_price_array(
    compute: Callable[..., NDArray[np.float64]],
    arrays: tuple[NDArray[np.float64], ...],
    *periods: int,
    **named_periods: int,
) -> NDArray[np.float64]:
    """Preserve C parameter validation on an empty public price projection."""
    if arrays[0].size:
        return compute(*arrays, *periods, **named_periods)
    # The Python binding returns immediately for zero rows. Use one finite bar so C
    # owns range validation and Python still converts each parameter once.
    probe = np.zeros(1, dtype=np.float64)
    return compute(*(probe,) * len(arrays), *periods, **named_periods)[:0]


def null_incomplete_windows(result: pl.Series, length: int, *sources: pl.Series) -> pl.Series:
    """Report null where Polars rolling expressions do: short windows and windows holding a null."""
    for source in sources:
        nulls = source.is_null().cast(pl.Int64).rolling_sum(length, min_samples=length)
        result = result.set(nulls.is_null() | (nulls > 0), None)
    return result


def c_window_result(
    compute: Callable[..., NDArray[np.float64]], sources: tuple[pl.Series, ...], length: int
) -> pl.Series:
    """Run a C window function and restore the rows that native windows leave missing.

    Only for functions whose complete windows do not depend on older rows. C can
    print a number for a window that holds a missing input, so those rows are
    blanked from the input positions alone. No published number is altered.
    """
    # These copies keep C away from the caller's buffers.
    arrays = tuple(legacy_float_array(source) for source in sources)
    result = pl.Series(c_price_array(compute, arrays, timeperiod=length))
    if not any(source.has_nulls() for source in sources) and not any(np.isnan(array).any() for array in arrays):
        # Complete inputs leave only the short windows at the start missing.
        return result.set(pl.int_range(len(result), eager=True) < length - 1, None)
    missing = pl.Series(np.isnan(arrays).any(axis=0)).cast(pl.Int64).rolling_sum(length, min_samples=length)
    return null_incomplete_windows(result.set((missing > 0).fill_null(False), _NAN), length, *sources)


def c_period(
    period: int,
    compute: Callable[..., NDArray[np.float64] | tuple[NDArray[np.float64], ...]],
    input_count: int,
    *,
    default: int | None = None,
) -> int:
    """Resolve the selected C route's period before inspecting data availability."""
    if isinstance(period, Integral):
        if period == _C_DEFAULT_PERIOD and default is not None:
            return default
        if 2 <= period <= 100_000:
            return int(period)

    # Delegate rejection and Python-wrapper coercion to the same backend on
    # one finite bar. The wrapper returns early on empty arrays before C validation.
    probe = np.zeros(1, dtype=np.float64)
    compute(*(probe,) * input_count, timeperiod=period)
    effective = int(period)
    return default if effective == _C_DEFAULT_PERIOD and default is not None else effective


def c_wide_return(
    prices: pl.Series, length: int, compute: Callable[..., NDArray[np.float64]], *, percentage: bool = False
) -> NDArray[np.float64]:
    """Apply the selected C return conventions to exact wide integer differences."""
    length = c_period(length, compute, 1)
    frame = prices.to_frame("price")
    start = c_first_row(frame, "price")
    output = np.full(len(frame), _NAN)
    if len(frame) - start <= length:
        return output

    current = pl.col("price")
    lagged = current.shift(length)
    ratio = price_difference(current, lagged) / lagged
    if percentage:
        # C ROC starts from a quotient of one on equal prices, yielding +0.
        ratio = pl.when(current == lagged).then(0.0).otherwise(ratio * 100.0)
    result = pl.when(lagged == 0).then(0.0).otherwise(ratio)
    output[start:] = c_price_result(frame.slice(start), result).to_numpy()
    return output


def c_block_extrema(high: pl.Expr, low: pl.Expr, position: pl.Expr, length: int) -> tuple[pl.Expr, pl.Expr]:
    """Build the extrema from the C block suffix and prefix scans.

    Callers provide zero-based positions after prefix alignment and encode
    unavailable extrema as nulls.
    """
    block = position // length
    end_of_block = position % length == length - 1

    def extrema(price: pl.Expr, *, maximum: bool) -> pl.Expr:
        # C scans each block from either end. A missing initial incumbent
        # cannot be replaced by comparison, even when other prices exist.
        forward = price.cum_max() if maximum else price.cum_min()
        reverse = price.cum_max(reverse=True) if maximum else price.cum_min(reverse=True)
        prefix = pl.when(price.first().over(block).is_not_null()).then(forward.forward_fill().over(block))
        suffix = pl.when(price.last().over(block).is_not_null()).then(reverse.backward_fill().over(block))
        prior = suffix.shift(length - 1)
        better = prefix > prior if maximum else prefix < prior
        return pl.when(~end_of_block & better).then(prefix).otherwise(prior)

    return extrema(high, maximum=True), extrema(low, maximum=False)


def c_rolling_midpoint(
    frame: pl.DataFrame, high: str, low: str, length: int, *, exact_derived: bool = False
) -> pl.Series:
    """Evaluate rolling extrema on original values using the C route's gap rules."""
    source = frame if exact_derived else as_c_prices(frame, (high, low))
    start = c_first_row(source, high, low)
    active = source.slice(start).with_columns(pl.int_range(pl.len()).alias("_position"))
    high_expr, low_expr = pl.col(high), pl.col(low)
    if not exact_derived:
        high_expr, low_expr = high_expr.fill_nan(None), low_expr.fill_nan(None)
    highest, lowest = c_block_extrema(high_expr, low_expr, pl.col("_position"), length)
    # The two corrected derived terms together still fit signed Int128.
    result = (highest + lowest) / 2 if exact_derived else price_average(highest, lowest)
    return pl.Series([_NAN] * start, dtype=pl.Float64).append(c_price_result(active, result))
