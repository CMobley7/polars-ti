"""Stable range sums and mean absolute deviations over rolling windows."""

import numpy as np
from numba import njit

from polars_ti.utils._rolling import FloatArray, binary_scale, compensated_add


@njit(cache=True)
def _range_sum_components(
    sums: FloatArray,
    corrections: FloatArray,
    start: int,
    end: int,
    capacity: int,
    total: float = 0.0,
    correction: float = 0.0,
) -> tuple[float, float]:
    """Accumulate tree nodes while retaining compensation across split ranges."""
    start += capacity
    end += capacity
    while start < end:
        if start & 1:
            total, correction = compensated_add(total, correction, sums[start])
            total, correction = compensated_add(total, correction, corrections[start])
            start += 1
        if end & 1:
            end -= 1
            total, correction = compensated_add(total, correction, sums[end])
            total, correction = compensated_add(total, correction, corrections[end])
        start //= 2
        end //= 2
    return total, correction


@njit(cache=True)
def _range_sum(sums: FloatArray, corrections: FloatArray, start: int, end: int, capacity: int) -> float:
    """Combine disjoint tree nodes without subtracting large prefix sums."""
    total, correction = _range_sum_components(sums, corrections, start, end, capacity)
    return total + correction


@njit(cache=True)
def _set_sum(sums: FloatArray, corrections: FloatArray, index: int, value: float, capacity: int) -> None:
    """Replace one tree leaf and rebuild its ancestors without removal drift."""
    index += capacity
    sums[index] = value
    corrections[index] = 0.0
    index //= 2
    while index:
        total, correction = compensated_add(sums[2 * index], corrections[2 * index], sums[2 * index + 1])
        total, correction = compensated_add(total, correction, corrections[2 * index + 1])
        sums[index] = total
        corrections[index] = correction
        index //= 2


@njit(cache=True)
def variable_mean(values: FloatArray, periods: FloatArray, minimum: int, maximum: int) -> FloatArray:
    """Compute variable-window means in O(n log w), preserving local NaN recovery."""
    size = len(values)
    result = np.full(size, np.nan)
    if minimum < 1 or maximum < minimum:
        raise ValueError("period bounds must satisfy 1 <= minimum <= maximum")
    if size < maximum:
        return result
    capacity = 1
    while capacity < maximum:
        capacity *= 2
    sums = np.zeros(2 * capacity)
    corrections = np.zeros(2 * capacity)
    invalid = np.zeros(size + 1, dtype=np.int64)
    positive_inf = np.zeros(size + 1, dtype=np.int64)
    negative_inf = np.zeros(size + 1, dtype=np.int64)
    for i in range(size):
        value = values[i]
        invalid[i + 1] = invalid[i] + np.isnan(value)
        positive_inf[i + 1] = positive_inf[i] + (value == np.inf)
        negative_inf[i + 1] = negative_inf[i] + (value == -np.inf)
        _set_sum(sums, corrections, i % maximum, value if np.isfinite(value) else 0.0, capacity)
        if i < maximum - 1:
            continue
        period = minimum if np.isnan(periods[i]) else min(max(int(periods[i]), minimum), maximum)
        first = i - period + 1
        if invalid[i + 1] != invalid[first]:
            continue
        has_positive = positive_inf[i + 1] != positive_inf[first]
        has_negative = negative_inf[i + 1] != negative_inf[first]
        if has_positive or has_negative:
            if not (has_positive and has_negative):
                result[i] = np.inf if has_positive else -np.inf
            continue
        start = first % maximum
        end = i % maximum + 1
        if start < end:
            total = _range_sum(sums, corrections, start, end, capacity)
        else:
            total, correction = _range_sum_components(sums, corrections, start, maximum, capacity)
            total, correction = _range_sum_components(sums, corrections, 0, end, capacity, total, correction)
            total += correction
        if np.isfinite(total):
            result[i] = total / period
        else:
            # Tree nodes may overflow before opposite signs cancel at the root.
            scale = 0.0
            for j in range(first, i + 1):
                scale = max(scale, abs(values[j]))
            total = correction = 0.0
            if scale == 0.0:
                result[i] = 0.0
                continue
            scale = binary_scale(scale)
            for j in range(first, i + 1):
                total, correction = compensated_add(total, correction, values[j] / scale)
            result[i] = ((total + correction) / period) * scale
    return result


@njit(cache=True)
def rolling_mad(values: FloatArray, window: int) -> FloatArray:
    """Return causal full-window mean absolute deviations in O(n * window).

    A current-window power-of-two scale prevents finite intermediate overflow
    and underflow. Keeping the mean as an offset from the first scaled value
    preserves small dispersion around a large level without rounding the center
    back to that level. All reductions follow chronological current-window order.
    """
    if window < 1:
        raise ValueError("window must be positive")
    result = np.full(len(values), np.nan)
    for index in range(window - 1, len(values)):
        start = index - window + 1
        magnitude = 0.0
        valid = True
        for position in range(start, index + 1):
            if not np.isfinite(values[position]):
                valid = False
                break
            magnitude = max(magnitude, abs(values[position]))
        if not valid:
            continue
        if magnitude == 0.0:
            result[index] = 0.0
            continue
        scale = binary_scale(magnitude)
        anchor = values[start] / scale
        total = correction = 0.0
        for position in range(start, index + 1):
            total, correction = compensated_add(total, correction, values[position] / scale - anchor)
        mean_offset = (total + correction) / window
        total = correction = 0.0
        for position in range(start, index + 1):
            deviation = abs((values[position] / scale - anchor) - mean_offset)
            total, correction = compensated_add(total, correction, deviation)
        result[index] = ((total + correction) / window) * scale
    return result
