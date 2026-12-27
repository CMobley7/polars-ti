"""Find finite runs for explicitly restarted recurrences."""

from collections.abc import Callable
from functools import partial
from typing import Literal

import numpy as np
import polars as pl

from polars_ti.utils._prefix import ArrayKernel, FloatArray
from polars_ti.utils._price import legacy_float_array

GapPolicy = Literal["legacy", "restart"]


def restart_requested(gap_policy: GapPolicy) -> bool:
    """Validate the public policy and return whether to restart at gaps."""
    if not isinstance(gap_policy, str):
        raise TypeError("gap_policy must be a string")
    if gap_policy not in ("legacy", "restart"):
        raise ValueError("gap_policy must be 'legacy' or 'restart'")
    return gap_policy == "restart"


def restart_length(length: int) -> int:
    """Normalize a positive row count for a restarted recurrence."""
    if isinstance(length, (bool, np.bool_, np.timedelta64)) or not isinstance(length, (int, np.integer)):
        raise ValueError("length must be a positive integer")
    period = int(length)
    if period < 1:
        raise ValueError("length must be a positive integer")
    return period


def restart_length_token(length: int) -> str:
    """Render the normalized row count under Python's active decimal limit."""
    try:
        return str(length)
    except ValueError as error:
        raise ValueError("length exceeds the decimal conversion limit for restart output names") from error


def run_complete_spans(
    arrays: tuple[FloatArray, ...], minimum: int, compute: ArrayKernel, outputs: int = 1
) -> tuple[FloatArray, ...]:
    """Evaluate each stretch of rows on which every input is finite and restore the row count.

    Rows outside those stretches, and stretches of fewer than minimum rows, are NaN.
    """
    size = len(arrays[0])
    results = tuple(np.full(size, np.nan, dtype=np.float64) for _ in range(outputs))
    # Padding with false captures leading and trailing finite spans in the
    # same boundary scan and leaves missing rows in their original positions.
    finite = np.zeros(size + 2, dtype=np.bool_)
    finite[1:-1] = np.logical_and.reduce([np.isfinite(array) for array in arrays])
    boundaries = np.flatnonzero(finite[1:] != finite[:-1])
    for start, stop in boundaries.reshape(-1, 2):
        if int(stop - start) >= minimum:
            for result, values in zip(results, compute(tuple(array[start:stop] for array in arrays)), strict=True):
                result[start:stop] = values
    return results


def run_finite_spans(values: FloatArray, minimum: int, compute: Callable[[FloatArray], FloatArray]) -> FloatArray:
    """Evaluate complete finite spans and return the same number of rows."""
    return run_complete_spans((values,), minimum, lambda arrays: (compute(arrays[0]),))[0]


def c_span_result(compute: Callable[..., FloatArray], source: pl.Series, length: int) -> pl.Series:
    """Run a C window function on each stretch of finite prices separately.

    For functions with running sums, where one missing price would blank every
    later row. Rows without a complete window are NaN, as in the native kernels.
    """
    return pl.Series(run_finite_spans(legacy_float_array(source), length, partial(compute, timeperiod=length)))
