"""Shared compensated rolling primitives with explicit missing-window semantics."""

from fractions import Fraction
from math import frexp, fsum, inf, ldexp
from operator import index

import numpy as np
import polars as pl
from numba import njit
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

_FLAG_NULL = np.uint8(1)
_FLAG_NAN = np.uint8(2)
_FLAG_POS_INF = np.uint8(4)
_FLAG_NEG_INF = np.uint8(8)


@njit(cache=True)
def compensated_add(total: float, correction: float, value: float) -> tuple[float, float]:
    """Add a finite value with Neumaier compensation."""
    updated = total + value
    if abs(total) >= abs(value):
        correction += (total - updated) + value
    else:
        correction += (value - updated) + total
    return updated, correction


@njit(cache=True)
def _rolling_window_sum_fast(
    values: FloatArray,
    present: BoolArray,
    window: int,
    single: bool,
) -> tuple[FloatArray, BoolArray, BoolArray]:
    """Compute causal, subtraction-free compensated sums and flag unresolved boundary windows."""
    if window < 1:
        raise ValueError("window must be positive")
    size = len(values)
    output = np.full(size, np.nan)
    valid = np.zeros(size, dtype=np.bool_)
    unresolved = np.zeros(size, dtype=np.bool_)
    if window > size:
        return output, valid, unresolved

    if window == 1:
        for i in range(size):
            if not present[i]:
                continue
            valid[i] = True
            term = values[i]
            if not np.isfinite(term):
                output[i] = term
            elif term == 0.0:
                output[i] = 0.0
            elif single:
                if abs(term) <= (2.0 - 2.0**-23) * (2.0**127):
                    rounded = float(np.float32(term))
                    output[i] = 0.0 if rounded == 0.0 else rounded
                else:
                    unresolved[i] = True
            else:
                output[i] = term
        return output, valid, unresolved

    pre_hi = np.zeros(size, dtype=np.float64)
    pre_lo = np.zeros(size, dtype=np.float64)
    pre_max = np.zeros(size, dtype=np.float64)
    pre_flags = np.zeros(size, dtype=np.uint8)

    total = correction = max_val = 0.0
    flags = np.uint8(0)
    for i in range(size):
        if i % window == 0:
            total = correction = max_val = 0.0
            flags = np.uint8(0)
        if not present[i]:
            flags |= _FLAG_NULL
        else:
            term = values[i]
            if np.isnan(term):
                flags |= _FLAG_NAN
            elif term == np.inf:
                flags |= _FLAG_POS_INF
            elif term == -np.inf:
                flags |= _FLAG_NEG_INF
            else:
                abs_term = abs(term)
                if abs_term > max_val:
                    max_val = abs_term
                if flags == 0:
                    total, correction = compensated_add(total, correction, term)
        pre_hi[i] = total
        pre_lo[i] = correction
        pre_max[i] = max_val
        pre_flags[i] = flags

    # Suffixes are computed only for complete blocks; block b's suffix covers [k, (b+1)*window),
    # which is read exclusively at rows r >= (b+1)*window (strictly causal).
    complete_end = (size // window) * window
    suf_hi = np.zeros(size, dtype=np.float64)
    suf_lo = np.zeros(size, dtype=np.float64)
    suf_max = np.zeros(size, dtype=np.float64)
    suf_flags = np.zeros(size, dtype=np.uint8)

    total = correction = max_val = 0.0
    flags = np.uint8(0)
    for i in range(complete_end - 1, -1, -1):
        if (i + 1) % window == 0:
            total = correction = max_val = 0.0
            flags = np.uint8(0)
        if not present[i]:
            flags |= _FLAG_NULL
        else:
            term = values[i]
            if np.isnan(term):
                flags |= _FLAG_NAN
            elif term == np.inf:
                flags |= _FLAG_POS_INF
            elif term == -np.inf:
                flags |= _FLAG_NEG_INF
            else:
                abs_term = abs(term)
                if abs_term > max_val:
                    max_val = abs_term
                if flags == 0:
                    total, correction = compensated_add(total, correction, term)
        suf_hi[i] = total
        suf_lo[i] = correction
        suf_max[i] = max_val
        suf_flags[i] = flags

    # Integer multiplication by 1.0 avoids float(bool) Numba TypingError when window is bool.
    win_f = window * 1.0
    # Conservative Higham/Neumaier accumulation error bound: 4 * (w + 2)^3 * 2^-106 * max_mag.
    err_coeff = ((win_f + 2.0) ** 3) * (2.0**-104)
    guard_scale = 1.0 - 2.0**-50

    for i in range(window - 1, size):
        if i % window == window - 1:
            combined_flags = pre_flags[i]
            hi = pre_hi[i]
            lo = pre_lo[i]
            max_mag = pre_max[i]
        else:
            left = i - window + 1
            combined_flags = suf_flags[left] | pre_flags[i]
            hi, lo = compensated_add(suf_hi[left], suf_lo[left] + pre_lo[i], pre_hi[i])
            max_mag = suf_max[left] if suf_max[left] >= pre_max[i] else pre_max[i]

        if combined_flags & _FLAG_NULL:
            continue
        valid[i] = True
        if (combined_flags & _FLAG_NAN) or ((combined_flags & _FLAG_POS_INF) and (combined_flags & _FLAG_NEG_INF)):
            output[i] = np.nan
            continue
        if combined_flags & _FLAG_POS_INF:
            output[i] = np.inf
            continue
        if combined_flags & _FLAG_NEG_INF:
            output[i] = -np.inf
            continue
        if max_mag == 0.0:
            output[i] = 0.0
            continue

        if win_f < 16777216.0 and max_mag < 1e290 / win_f and np.isfinite(hi) and np.isfinite(lo):
            cand, rem = compensated_add(hi, 0.0, lo)
            err = err_coeff * max_mag
            if np.isfinite(cand) and abs(cand) > 2.0**-900:
                if single:
                    if 2.0**-120 <= abs(cand) < 2.0**126:
                        f32 = float(np.float32(cand))
                        m32, e32 = frexp(abs(f32))
                        half_ulp = ldexp(1.0, e32 - 26) if m32 == 0.5 else ldexp(1.0, e32 - 25)
                        if (abs(cand - f32) + abs(rem) + err) < half_ulp * guard_scale:
                            output[i] = f32
                            continue
                else:
                    mc, ec = frexp(abs(cand))
                    half_ulp = ldexp(1.0, ec - 55) if mc == 0.5 else ldexp(1.0, ec - 54)
                    if (abs(rem) + err) < half_ulp * guard_scale:
                        output[i] = cand
                        continue

        unresolved[i] = True

    return output, valid, unresolved


@njit(cache=True)
def rolling_sum(values: FloatArray, window: int) -> FloatArray:
    """Return O(n) causal, subtraction-free compensated full-window sums."""
    if window < 1:
        raise ValueError("window must be positive")
    size = len(values)
    result = np.full(size, np.nan)
    if window > size:
        return result

    if window == 1:
        for i in range(size):
            result[i] = values[i]
        return result

    pre_hi = np.zeros(size, dtype=np.float64)
    pre_lo = np.zeros(size, dtype=np.float64)
    pre_flags = np.zeros(size, dtype=np.uint8)

    total = correction = 0.0
    flags = np.uint8(0)
    for i in range(size):
        if i % window == 0:
            total = correction = 0.0
            flags = np.uint8(0)
        term = values[i]
        if np.isnan(term):
            flags |= _FLAG_NAN
        elif term == np.inf:
            flags |= _FLAG_POS_INF
        elif term == -np.inf:
            flags |= _FLAG_NEG_INF
        elif flags == 0:
            total, correction = compensated_add(total, correction, term)
        pre_hi[i] = total
        pre_lo[i] = correction
        pre_flags[i] = flags

    complete_end = (size // window) * window
    suf_hi = np.zeros(size, dtype=np.float64)
    suf_lo = np.zeros(size, dtype=np.float64)
    suf_flags = np.zeros(size, dtype=np.uint8)

    total = correction = 0.0
    flags = np.uint8(0)
    for i in range(complete_end - 1, -1, -1):
        if (i + 1) % window == 0:
            total = correction = 0.0
            flags = np.uint8(0)
        term = values[i]
        if np.isnan(term):
            flags |= _FLAG_NAN
        elif term == np.inf:
            flags |= _FLAG_POS_INF
        elif term == -np.inf:
            flags |= _FLAG_NEG_INF
        elif flags == 0:
            total, correction = compensated_add(total, correction, term)
        suf_hi[i] = total
        suf_lo[i] = correction
        suf_flags[i] = flags

    for i in range(window - 1, size):
        if i % window == window - 1:
            combined_flags = pre_flags[i]
            hi = pre_hi[i]
            lo = pre_lo[i]
        else:
            left = i - window + 1
            combined_flags = suf_flags[left] | pre_flags[i]
            hi, lo = compensated_add(suf_hi[left], suf_lo[left] + pre_lo[i], pre_hi[i])
        if (combined_flags & _FLAG_NAN) or ((combined_flags & _FLAG_POS_INF) and (combined_flags & _FLAG_NEG_INF)):
            continue
        if combined_flags & _FLAG_POS_INF:
            result[i] = np.inf
        elif combined_flags & _FLAG_NEG_INF:
            result[i] = -np.inf
        else:
            result[i] = hi + lo
    return result


def _round_binary32_fraction(exact: Fraction) -> float:
    """Round an exact Fraction to the nearest-even binary32 value represented as float."""
    limit = Fraction(float(np.finfo(np.float32).max))
    if abs(exact) >= limit + 2**103:
        return inf if exact > 0 else -inf
    if abs(exact) > limit:
        return float(limit) if exact > 0 else -float(limit)
    estimate = np.float32(float(exact))
    with np.errstate(over="ignore"):
        candidates = (
            estimate,
            np.nextafter(estimate, np.float32(-np.inf)),
            np.nextafter(estimate, np.float32(np.inf)),
        )
    finite = [value for value in candidates if np.isfinite(value)]
    rounded = float(
        min(finite, key=lambda value: (abs(exact - Fraction(float(value))), int(value.view(np.uint32)) & 1))
    )
    return 0.0 if rounded == 0.0 else rounded


def _exact_window_sum_python(segment: FloatArray, single: bool) -> float:
    """Resolve rare tie/overflow windows via stdlib math.fsum with Fraction fallback."""
    terms = segment.tolist()
    if single:
        return _round_binary32_fraction(sum(map(Fraction, terms), Fraction(0)))
    try:
        total = fsum(terms)
    except OverflowError:
        exact = sum(map(Fraction, terms), Fraction(0))
        try:
            total = float(exact)
        except OverflowError:
            return inf if exact > 0 else -inf
    return 0.0 if total == 0.0 else total


def rolling_window_sum(
    source: pl.Expr,
    length: int,
    *,
    mean: bool = False,
    scalar_inputs: tuple[pl.Expr, ...] = (),
) -> pl.Expr:
    """Reduce a floating window for Vortex, CHOP, and TTM Trend while retaining nonfloating routes.

    Float32 and Float64 round at the sum boundary via O(n) compensated fast paths with
    rare tie/overflow resolution; ``mean=True`` divides the rounded sum inside the
    batch callback so Polars cannot rewrite division into reciprocal multiplication.
    """
    legacy = source.rolling_mean(length) if mean else source.rolling_sum(length)
    window = index(length)
    if window <= 0:
        return legacy

    def scalar_kind(prices: tuple[pl.Expr, ...]) -> bool | None:
        try:
            return bool(prices) and all(price.meta.is_scalar() for price in prices)
        except pl.exceptions.ColumnNotFoundError:
            return None

    has_selectors = any(price.meta.has_multiple_outputs() for price in scalar_inputs)
    scalar = None if has_selectors else scalar_kind(scalar_inputs)
    if scalar:
        return legacy

    def use_dtype(operands: list[tuple[pl.Expr, pl.DataType]]) -> pl.Expr:
        _, dtype = operands[0]
        resolved_scalar = scalar_kind(tuple(price for price, _ in operands[1:])) if has_selectors else scalar
        if resolved_scalar:
            return legacy
        if mean and dtype.is_decimal():
            dtype = pl.Float64()
        elif dtype not in (pl.Float32, pl.Float64):
            return legacy

        single = dtype == pl.Float32

        def compute(terms: pl.Series) -> pl.Series:
            if len(terms) < window:
                return pl.Series(terms.name, [None], dtype=dtype).new_from_index(0, len(terms))
            chunked = terms.rechunk()
            present = chunked.is_not_null().to_numpy()
            values = chunked.cast(pl.Float64).to_numpy()
            result, valid, unresolved = _rolling_window_sum_fast(values, present, window, single)
            for pos in np.flatnonzero(unresolved):
                result[pos] = _exact_window_sum_python(values[pos - window + 1 : pos + 1], single)
            if mean:
                if single:
                    if window <= 1 << 24:
                        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                            divided = (result.astype(np.float32) / np.float32(window)).astype(np.float64)
                        result = np.where(valid, divided, result)
                    else:
                        for pos in np.flatnonzero(valid):
                            val = result[pos]
                            if np.isfinite(val):
                                result[pos] = _round_binary32_fraction(Fraction(float(val)) / window)
                else:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        result = np.where(valid, result / float(window), result)
            return pl.Series(terms.name, result).cast(dtype).set(pl.Series(~valid), None)

        if resolved_scalar is None:

            def compute_lists(groups: pl.Series) -> pl.Series:
                return pl.Series(groups.name, [compute(group) for group in groups], dtype=pl.List(dtype))

            reduced = source.implode().map_batches(compute_lists, return_dtype=pl.List(dtype), returns_scalar=True)
            return reduced.list.get(source.is_null().cum_count() - 1)

        return source.map_batches(compute, return_dtype=dtype)

    operands = [source, *scalar_inputs] if has_selectors else [source]
    return pl.pipe_with_dtype(operands, use_dtype)


@njit(cache=True)
def rolling_extreme(
    values: FloatArray, window: int, maximum: bool, min_samples: int = 0
) -> tuple[FloatArray, IntArray]:
    """Return deque extrema and newest tied indices; invalid windows use -1."""
    if window < 1:
        raise ValueError("window must be positive")
    if min_samples == 0:
        min_samples = window
    size = len(values)
    result = np.full(size, np.nan)
    indices = np.full(size, -1, dtype=np.int64)
    queue = np.empty(size, dtype=np.int64)
    head = tail = invalid = 0
    for i in range(size):
        if i >= window and np.isnan(values[i - window]):
            invalid -= 1
        while head < tail and queue[head] <= i - window:
            head += 1
        value = values[i]
        if np.isnan(value):
            invalid += 1
        else:
            while head < tail:
                previous = values[queue[tail - 1]]
                if (maximum and previous <= value) or (not maximum and previous >= value):
                    tail -= 1
                else:
                    break
            queue[tail] = i
            tail += 1
        if i + 1 >= min_samples and invalid == 0 and head < tail:
            indices[i] = queue[head]
            result[i] = values[queue[head]]
    return result, indices


@njit(cache=True)
def rolling_moments(
    values: FloatArray, window: int, order: int = 2
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Compute mean and centered moments with compensated, periodically rebased sums.

    Values are shifted before powers are formed, avoiding large raw squares.
    Scheduled rebuilding once per window bounds drift in linear total work;
    condition-triggered rebuilds and extreme-scale fallbacks can cost O(n*w).
    The normal path centers on the rounded float64 mean, matching a two-pass
    reference. Extreme-scale windows keep the anchor and center separate so
    fractional-ULP spreads are not lost when reconstructing a large mean.
    """
    if window < 1:
        raise ValueError("window must be positive")
    size = len(values)
    mean = np.full(size, np.nan)
    second = np.full(size, np.nan)
    third = np.full(size, np.nan)
    fourth = np.full(size, np.nan)
    exact_means = rolling_sum(values, window) / window
    minimum = rolling_extreme(values, window, False)[0]
    maximum = rolling_extreme(values, window, True)[0]
    sums = np.zeros(4)
    corrections = np.zeros(4)
    anchor = 0.0
    max_delta = 0.0
    invalid = 0
    for i in range(size):
        # Discard stale large-scale state when the level or spread changes;
        # compensating updates alone cannot recover digits already lost.
        reanchor = (
            i >= window - 1
            and np.isfinite(exact_means[i])
            and abs(anchor - exact_means[i]) > 2 * (maximum[i] - minimum[i])
        )
        if i >= window - 1 and np.isfinite(minimum[i]):
            extent = max(abs(minimum[i] - anchor), abs(maximum[i] - anchor))
            reanchor = reanchor or max_delta > 2 * extent
        if i % window == 0 or reanchor:
            start = max(0, i - window + 1)
            anchor = values[i] if np.isfinite(values[i]) else 0.0
            max_delta = 0.0
            sums[:] = 0.0
            corrections[:] = 0.0
            invalid = 0
        else:
            start = i
            if i >= window:
                outgoing = values[i - window]
                if not np.isfinite(outgoing):
                    invalid -= 1
                else:
                    delta = outgoing - anchor
                    power = delta
                    for exponent in range(order):
                        sums[exponent], corrections[exponent] = compensated_add(
                            sums[exponent], corrections[exponent], -power
                        )
                        power *= delta
        for j in range(start, i + 1):
            if not np.isfinite(values[j]):
                invalid += 1
                continue
            delta = values[j] - anchor
            max_delta = max(max_delta, abs(delta))
            power = delta
            for exponent in range(order):
                sums[exponent], corrections[exponent] = compensated_add(sums[exponent], corrections[exponent], power)
                power *= delta
        if i < window - 1 or invalid:
            continue
        # Summing and then dividing a large constant can round the mean away
        # from that constant (or overflow). Its exact centered moments are zero.
        if minimum[i] == maximum[i]:
            mean[i] = minimum[i]
            second[i] = third[i] = fourth[i] = 0.0
            continue
        magnitude = max(abs(minimum[i]), abs(maximum[i]))
        if needs_scaling(magnitude):
            mean[i], normalized2, normalized3, normalized4, scale, _ = scaled_window_moments(
                values, i - window + 1, i + 1
            )
            second[i] = (normalized2 * scale) * scale
            third[i] = ((normalized3 * scale) * scale) * scale
            fourth[i] = (((normalized4 * scale) * scale) * scale) * scale
            continue
        first = (sums[0] + corrections[0]) / window
        mean[i] = exact_means[i]
        shift = mean[i] - anchor
        raw2 = (sums[1] + corrections[1]) / window
        centered_second = raw2 - 2 * shift * first + shift * shift
        second[i] = np.nan if np.isnan(centered_second) else max(0.0, centered_second)
        if order >= 3:
            raw3 = (sums[2] + corrections[2]) / window
            third[i] = raw3 - 3 * shift * raw2 + 3 * shift * shift * first - shift**3
        if order >= 4:
            raw4 = (sums[3] + corrections[3]) / window
            fourth[i] = raw4 - 4 * shift * raw3 + 6 * shift**2 * raw2 - 4 * shift**3 * first + shift**4
    return mean, second, third, fourth


@njit(cache=True)
def _count_add(tree: IntArray, index: int, delta: int) -> None:
    """Update one Fenwick count."""
    index += 1
    while index < len(tree):
        tree[index] += delta
        index += index & -index


@njit(cache=True)
def _count_prefix(tree: IntArray, end: int) -> int:
    """Count ranks strictly below an exclusive endpoint."""
    count = 0
    while end > 0:
        count += tree[end]
        end -= end & -end
    return count


@njit(cache=True)
def _select(tree: IntArray, rank: int) -> int:
    """Find a zero-based order statistic in logarithmic time."""
    index = 0
    step = 1
    while step < len(tree):
        step *= 2
    while step:
        candidate = index + step
        if candidate < len(tree) and tree[candidate] <= rank:
            index = candidate
            rank -= tree[candidate]
        step //= 2
    return index


@njit(cache=True)
def rolling_quantile(values: FloatArray, window: int, quantile: float) -> FloatArray:
    """Compute O(n log w) quantiles with O(w) block-local order statistics."""
    size = len(values)
    result = np.full(size, np.nan)
    if window < 1 or not 0 <= quantile <= 1:
        raise ValueError("positive window and quantile in [0, 1] required")
    index = quantile * (window - 1)
    lower = int(index)
    fraction = index - lower
    for block in range(window - 1, size, window):
        end = min(size, block + window)
        start = block - window + 1
        # Sorting this block plus its preceding window supplies a rank vocabulary.
        # Only active-window observations enter the Fenwick tree: future block
        # values cannot affect a query. Reuse bounds sorting work and memory.
        ordered = np.sort(values[start:end])
        tree = np.zeros(len(ordered) + 1, dtype=np.int64)
        invalid = 0
        for i in range(start, end):
            value = values[i]
            if np.isnan(value):
                invalid += 1
            else:
                _count_add(tree, np.searchsorted(ordered, value), 1)
            if i < block:
                continue
            if invalid == 0:
                low = ordered[_select(tree, lower)]
                result[i] = (
                    low
                    if fraction == 0.0 or lower == window - 1
                    else low * (1 - fraction) + ordered[_select(tree, lower + 1)] * fraction
                )
            outgoing = values[i - window + 1]
            if np.isnan(outgoing):
                invalid -= 1
            else:
                _count_add(tree, np.searchsorted(ordered, outgoing), -1)
    return result


@njit(cache=True)
def rolling_ranks(history: FloatArray, queries: FloatArray, window: int) -> tuple[FloatArray, FloatArray]:
    """Count strict less/greater values in the preceding window, ignoring NaNs."""
    size = len(history)
    less = np.full(size, np.nan)
    greater = np.full(size, np.nan)
    if window == 0:
        return np.zeros(size), np.zeros(size)
    if window < 0:
        raise ValueError("window must be nonnegative")
    for block in range(window, size, window):
        end = min(size, block + window)
        start = block - window
        # The block-wide vocabulary only assigns ranks; tree counts contain the
        # preceding window, so this compression cannot leak future observations.
        ordered = np.sort(history[start:end])
        tree = np.zeros(len(ordered) + 1, dtype=np.int64)
        count = 0
        for i in range(start, end):
            if i >= block:
                query = queries[i]
                if np.isnan(query):
                    less[i] = greater[i] = 0.0
                else:
                    less[i] = _count_prefix(tree, np.searchsorted(ordered, query, side="left"))
                    greater[i] = count - _count_prefix(tree, np.searchsorted(ordered, query, side="right"))
                outgoing = history[i - window]
                if not np.isnan(outgoing):
                    _count_add(tree, np.searchsorted(ordered, outgoing), -1)
                    count -= 1
            incoming = history[i]
            if not np.isnan(incoming):
                _count_add(tree, np.searchsorted(ordered, incoming), 1)
                count += 1
    return less, greater


@njit(cache=True)
def _rolling_linear(
    values: FloatArray, window: int, centered: bool, ascending: bool = True
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return sums, linearly weighted sums, and centered linear covariances.

    Ascending weights give the newest value the weight window and the oldest 1,
    descending weights the other way round.
    """
    if window < 1:
        raise ValueError("window must be positive")
    size = len(values)
    totals = np.full(size, np.nan)
    weighted = np.full(size, np.nan)
    covariance = np.full(size, np.nan)
    minimum = rolling_extreme(values, window, False)[0]
    maximum = rolling_extreme(values, window, True)[0]
    total = correction = weight_sum = weight_correction = anchor = 0.0
    state_magnitude = 0.0
    invalid = 0
    weight_total = window * (window + 1) / 2.0
    for i in range(size):
        reanchor = (
            centered
            and i >= window - 1
            and np.isfinite(minimum[i])
            and (anchor < minimum[i] - (maximum[i] - minimum[i]) or anchor > maximum[i] + (maximum[i] - minimum[i]))
        )
        magnitude = max(abs(minimum[i]), abs(maximum[i]))
        scale_drop = np.isfinite(magnitude) and state_magnitude > magnitude * 1e6
        if i % window == 0 or reanchor or scale_drop:
            start = max(0, i - window + 1)
            anchor = values[i] if centered and np.isfinite(values[i]) else 0.0
            total = correction = weight_sum = weight_correction = 0.0
            state_magnitude = 0.0
            invalid = 0
        else:
            start = i
            # Advancing ascending weights gives W_new = W_old - S_old + w*incoming,
            # advancing descending ones W_new = W_old + S_old - (w+1)*outgoing + incoming.
            # Move both compensated sum components before removing outgoing.
            step = -1.0 if ascending else 1.0
            weight_sum, weight_correction = compensated_add(weight_sum, weight_correction, step * total)
            weight_sum, weight_correction = compensated_add(weight_sum, weight_correction, step * correction)
            if i >= window:
                if not np.isfinite(values[i - window]):
                    invalid -= 1
                else:
                    outgoing = values[i - window] - anchor
                    total, correction = compensated_add(total, correction, -outgoing)
                    if not ascending:
                        weight_sum, weight_correction = compensated_add(
                            weight_sum, weight_correction, -(window + 1) * outgoing
                        )
        for j in range(start, i + 1):
            if not np.isfinite(values[j]):
                invalid += 1
                continue
            delta = values[j] - anchor
            state_magnitude = max(state_magnitude, abs(values[j]))
            weight = j - i + window if ascending else i - j + 1
            total, correction = compensated_add(total, correction, delta)
            weight_sum, weight_correction = compensated_add(weight_sum, weight_correction, weight * delta)
        if i >= window - 1 and invalid == 0:
            centered_total = total + correction
            centered_weight = weight_sum + weight_correction
            # A vanished outlier can leave a small absolute residue that becomes
            # dominant when the current weighted sum nearly cancels.
            if state_magnitude > magnitude and abs(centered_weight + weight_total * anchor) < (
                state_magnitude * weight_total * 1e-3
            ):
                total = correction = weight_sum = weight_correction = 0.0
                state_magnitude = magnitude
                for j in range(i - window + 1, i + 1):
                    delta = values[j] - anchor
                    weight = j - i + window if ascending else i - j + 1
                    total, correction = compensated_add(total, correction, delta)
                    weight_sum, weight_correction = compensated_add(weight_sum, weight_correction, weight * delta)
                centered_total = total + correction
                centered_weight = weight_sum + weight_correction
            totals[i] = centered_total + window * anchor
            weighted[i] = centered_weight + weight_total * anchor
            covariance[i] = centered_weight - ((window + 1) / 2.0) * centered_total
    return totals, weighted, covariance


@njit(cache=True)
def rolling_linear(values: FloatArray, window: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return compensated raw totals/weights and separately centered covariance."""
    total, weighted, _ = _rolling_linear(values, window, False)
    _, _, covariance = _rolling_linear(values, window, True)
    return total, weighted, covariance


@njit(cache=True)
def needs_scaling(magnitude: float) -> bool:
    """Identify finite scales where fourth powers overflow or underflow."""
    return np.isfinite(magnitude) and magnitude != 0.0 and (magnitude > 1e75 or magnitude < 1e-75)


@njit(cache=True)
def binary_scale(magnitude: float) -> float:
    """Return the power-of-two scale of a positive finite magnitude."""
    _, exponent = frexp(magnitude)
    return ldexp(1.0, exponent - 1)


@njit(cache=True)
def scaled_window_linear(
    values: FloatArray, start: int, end: int, ascending: bool = True
) -> tuple[float, float, float]:
    """Return normalized total, weighted total and scale for an extreme window."""
    magnitude = 0.0
    for i in range(start, end):
        if not np.isfinite(values[i]):
            return np.nan, np.nan, 1.0
        magnitude = max(magnitude, abs(values[i]))
    if magnitude == 0.0:
        return 0.0, 0.0, 1.0
    scale = binary_scale(magnitude)
    total = correction = weighted = weight_correction = 0.0
    for i in range(start, end):
        value = values[i] / scale
        weight = i - start + 1 if ascending else end - i
        total, correction = compensated_add(total, correction, value)
        weighted, weight_correction = compensated_add(weighted, weight_correction, value * weight)
    return total + correction, weighted + weight_correction, scale


@njit(cache=True)
def scaled_window_moments(values: FloatArray, start: int, end: int) -> tuple[float, float, float, float, float, float]:
    """Evaluate an extreme window using exact power-of-two scaling and centering.

    Returns its mean, normalized second/third/fourth moments, binary scale and
    normalized last centered value. Keeping the center as an offset avoids
    losing fractional ULPs when prices are large relative to their spread.
    """
    magnitude = 0.0
    for i in range(start, end):
        if not np.isfinite(values[i]):
            return np.nan, np.nan, np.nan, np.nan, 1.0, np.nan
        magnitude = max(magnitude, abs(values[i]))
    if magnitude == 0.0:
        return 0.0, 0.0, 0.0, 0.0, 1.0, 0.0
    scale = binary_scale(magnitude)
    anchor = values[start] / scale
    total = correction = 0.0
    for i in range(start, end):
        total, correction = compensated_add(total, correction, values[i] / scale - anchor)
    center = (total + correction) / (end - start)
    sums = np.zeros(3)
    corrections = np.zeros(3)
    for i in range(start, end):
        delta = (values[i] / scale - anchor) - center
        power = delta * delta
        for order in range(3):
            sums[order], corrections[order] = compensated_add(sums[order], corrections[order], power)
            power *= delta
    moments = (sums + corrections) / (end - start)
    return (
        (anchor + center) * scale,
        moments[0],
        moments[1],
        moments[2],
        scale,
        (values[end - 1] / scale - anchor) - center,
    )


@njit(cache=True)
def rolling_difference(values: FloatArray, window: int) -> FloatArray:
    """Sum differences from the last value using a locally centered recurrence."""
    if window < 1:
        raise ValueError("window must be positive")
    result = np.full(len(values), np.nan)
    minimum = rolling_extreme(values, window, False)[0]
    maximum = rolling_extreme(values, window, True)[0]
    anchor = total = correction = 0.0
    invalid = 0
    for i in range(len(values)):
        spread = maximum[i] - minimum[i]
        reanchor = np.isfinite(spread) and (anchor < minimum[i] - spread or anchor > maximum[i] + spread)
        if i % window == 0 or reanchor:
            anchor = values[i] if np.isfinite(values[i]) else 0.0
            total = correction = 0.0
            invalid = 0
            start = max(0, i - window + 1)
        else:
            start = i
            if i >= window:
                if np.isfinite(values[i - window]):
                    total, correction = compensated_add(total, correction, -(values[i - window] - anchor))
                else:
                    invalid -= 1
        for j in range(start, i + 1):
            if np.isfinite(values[j]):
                total, correction = compensated_add(total, correction, values[j] - anchor)
            else:
                invalid += 1
        if i >= window - 1 and invalid == 0:
            result[i] = (window * (values[i] - anchor) - total) - correction
    return result


@njit(cache=True)
def rolling_variance(values: FloatArray, window: int, ddof: int = 0) -> FloatArray:
    """Apply the sample adjustment before rounding extreme variances to float64."""
    if window <= ddof:
        return np.full(len(values), np.nan)
    adjustment = window / (window - ddof)
    result = rolling_moments(values, window)[1] * adjustment
    minimum = rolling_extreme(values, window, False)[0]
    maximum = rolling_extreme(values, window, True)[0]
    for i in range(window - 1, len(values)):
        magnitude = max(abs(minimum[i]), abs(maximum[i]))
        if minimum[i] != maximum[i] and needs_scaling(magnitude):
            _, second, _, _, scale, _ = scaled_window_moments(values, i - window + 1, i + 1)
            result[i] = ((second * adjustment) * scale) * scale
    return result


@njit(cache=True)
def rolling_standard_deviation(values: FloatArray, window: int, ddof: int = 0) -> FloatArray:
    """Compute standard deviation without first overflowing/underflowing variance."""
    result = np.full(len(values), np.nan)
    if window <= ddof:
        return result
    _, variance, _, _ = rolling_moments(values, window)
    minimum = rolling_extreme(values, window, False)[0]
    maximum = rolling_extreme(values, window, True)[0]
    adjustment = window / (window - ddof)
    for i in range(window - 1, len(values)):
        magnitude = max(abs(minimum[i]), abs(maximum[i]))
        if minimum[i] == maximum[i] and np.isfinite(minimum[i]):
            result[i] = 0.0
        elif needs_scaling(magnitude):
            _, second, _, _, scale, _ = scaled_window_moments(values, i - window + 1, i + 1)
            result[i] = np.sqrt(second * adjustment) * scale
        else:
            result[i] = np.sqrt(variance[i] * adjustment)
    return result
