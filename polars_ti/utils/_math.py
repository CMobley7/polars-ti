# -*- coding: utf-8 -*-
from __future__ import annotations

from math import comb
from math import floor as mfloor
from sys import float_info as sflt

import numpy as np
from numba import njit
from numpy import (
    all,
    array,
    dot,
    exp,
    fabs,
    log,
    nan,
    ndarray,
    ones,
    sign,
    sqrt,
    sum,
    triu,
    zeros,
)
from numpy.typing import NDArray

from polars_ti._typing import Array, DictLike, Float, Int, IntFloat, List, Optional


def combination(n: Int = 1, r: Int = 0, repetition: bool = False, multichoose: bool = False) -> Int:
    """Return an exact binomial coefficient, optionally allowing repetition.

    Negative inputs retain the historical absolute-value convention.
    """
    n, r = abs(int(n)), abs(int(r))
    if repetition or multichoose:
        if n == 0:
            return int(r == 0)
        n += r - 1
    return comb(n, r)


def erf(x: IntFloat) -> Float:
    """Error Function erf(x)
    The algorithm comes from Handbook of Mathematical Functions, formula 7.1.26.
    Source: https://stackoverflow.com/questions/457408/is-there-an-easily-available-implementation-of-erf-for-python
    """
    x_sign = sign(x)
    x = abs(x)

    # constants
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911

    # A&S formula 7.1.26
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * exp(-x * x)
    return x_sign * y  # erf(-x) = -erf(x)


@njit(cache=True)
def fibonacci(n: int, weighted: bool) -> NDArray[np.float64]:
    """Return a Fibonacci sequence or normalized weights.

    Args:
        n: Number of terms, with a historical minimum of two.
        weighted: Normalize the sequence to sum to one without overflow.

    Returns:
        The sequence or weights, ordered from oldest to newest.
    """
    n = n if n > 1 else 2
    sqrt5 = sqrt(5.0)
    phi, psi = 0.5 * (1.0 + sqrt5), 0.5 * (1.0 - sqrt5)

    if weighted:
        # Scale Binet's formula by phi**n before evaluating any powers.
        result = zeros(n)
        for index in range(n):
            power = index + 1
            result[index] = phi ** (power - n) * (1.0 - (psi / phi) ** power)
        return result / result.sum()

    result = zeros(n)
    for i in range(0, n):
        result[i] = float(phi ** (i + 1) - psi ** (i + 1)) / sqrt5

    return result


def geometric_mean(series) -> Float:
    """Returns the Geometric Mean for a Series of positive values."""
    n = series.size
    if n < 1:
        return series.iloc[0]

    has_zeros = 0 in series.to_numpy()
    if has_zeros:
        series = series.fillna(0) + 1
    if all(series > 0):
        mean = series.prod() ** (1 / n)
        return mean if not has_zeros else mean - 1
    return 0


def hpoly(x: Array, v: IntFloat) -> Float:
    """Horner's Calculation for Polynomial Evaluation (hpoly)

    array: np.array of polynomial coefficients
        * Convert list or Series to np.array prior to calling the method for
        best performance
    v: value to evaluate

    Example:
    coeffs_0 = [4, -3, 0, 1] # 4x^3 - 3x^2 + 0x + 1
    coeffs_1 = np.array(coeffs_0) # Faster
    coeffs_2 = np.array(coeffs_0)  # equivalent to np.array(coeffs_0)
    x = -6.5

    hpoly(coeffs_0, x) => -1224.25
    hpoly(coeffs_1, x) or hpoly(coeffs_2, x) => -1224.25 # Faster
    """
    if not isinstance(x, ndarray):
        x = array(x)

    m, y = x.size, x[0]

    for i in range(1, m):
        y = x[i] + v * y
    return y


def linear_regression(x: Array | pl.Series, y: Array | pl.Series) -> DictLike:
    """Fit a line and return intercept, slope, Pearson r, t statistic and values.

    The result is independent of optional scikit-learn installation.

    Raises:
        ValueError: If inputs are not finite, equal-length one-dimensional arrays
            with at least two observations and nonconstant x.
    """
    import numpy as np
    from scipy.stats import linregress

    x_values = np.asarray(x, dtype=np.float64)
    y_values = np.asarray(y, dtype=np.float64)
    if (
        x_values.ndim != 1
        or y_values.ndim != 1
        or x_values.size != y_values.size
        or x_values.size < 2
        or not np.isfinite(x_values).all()
        or not np.isfinite(y_values).all()
    ):
        raise ValueError("regression requires equal-length finite vectors with at least two observations")
    if np.all(x_values == x_values[0]):
        raise ValueError("regression requires nonconstant x")
    fit = linregress(x_values, y_values)
    correlation = float(fit.rvalue)
    residual = max(0.0, 1.0 - correlation * correlation)
    statistic = np.nan
    if x_values.size > 2 and np.isfinite(correlation):
        statistic = (
            correlation * np.sqrt((x_values.size - 2) / residual) if residual else np.copysign(np.inf, correlation)
        )
    return {
        "a": float(fit.intercept),
        "b": float(fit.slope),
        "r": correlation,
        "t": float(statistic),
        "line": fit.intercept + fit.slope * x_values,
    }


def log_geometric_mean(series) -> Float:
    """Returns the Logarithmic Geometric Mean"""
    n = series.size
    if n > 1:
        series = series.fillna(0) + 1
        if all(series > 0):
            return exp(log(series).sum() / n) - 1
    return 0


def pascals_triangle(n: Int = None, inverse: bool = False, weighted: bool = False) -> Array:
    """Pascal's Triangle

    Returns a numpy array of the nth row of Pascal's Triangle.
    n=4  => triangle: [1, 4, 6, 4, 1]
         => weighted: [0.0625, 0.25, 0.375, 0.25, 0.0625]
         => inverse weighted: [0.9375, 0.75, 0.625, 0.75, 0.9375]
    """
    n = int(fabs(n)) if n is not None else 0

    # Calculation
    coefficients = [1]
    for index in range(n):
        coefficients.append(coefficients[-1] * (n - index) // (index + 1))
    triangle = array(coefficients)
    triangle_sum = sum(triangle)
    triangle_weights = triangle / triangle_sum
    inverse_weights = 1 - triangle_weights

    if weighted and inverse:
        return inverse_weights
    if weighted:
        return triangle_weights
    if inverse:
        return None

    return triangle


def strided_window(x: Array, length: Int) -> Array:
    """as_strided
    creates a view into the array given the exact strides and shape.
    * Recommended to avoid when possible.

    Source: https://numpy.org/devdocs/reference/generated/numpy.lib.stride_tricks.as_strided.html
    Polars TI Issue: https://github.com/CMobley7/polars-ti/issues/285
    """
    from numpy.lib.stride_tricks import as_strided

    strides = x.strides + (x.strides[-1],)
    shape = x.shape[:-1] + (x.shape[-1] - length + 1, length)
    return as_strided(x, shape=shape, strides=strides, writeable=False)


def symmetric_triangle(n: Int = None, weighted: bool = False) -> Optional[List[int]]:
    """Symmetric Triangle whenever n >= 1

    Returns a numpy array of the nth row of Symmetric Triangle.
    n=4  => triangle: [1, 2, 2, 1]
         => weighted: [0.16666667 0.33333333 0.33333333 0.16666667]
    """
    n = int(fabs(n)) if n is not None else 2

    triangle = [1] if n == 1 else None
    if n == 2:
        triangle = [1, 1]

    if n > 2:
        if n % 2 == 0:
            front = [i + 1 for i in range(0, mfloor(n / 2))]
            triangle = front + front[::-1]
        else:
            front = [i + 1 for i in range(0, mfloor(0.5 * (n + 1)))]
            triangle = front.copy()
            front.pop()
            triangle += front[::-1]

    if weighted and isinstance(triangle, list):
        return triangle / sum(triangle)

    return triangle


def weights(w: Array):
    """Calculates the dot product of weights with values x"""

    def _dot(x):
        return dot(w, x)

    return _dot


def zero(x: IntFloat) -> IntFloat:
    """If the value is close to zero, then return zero.
    Otherwise return itself."""
    return 0 if abs(x) < sflt.epsilon else x


# TESTING


def df_error_analysis(
    A,
    B,
    plot: bool = False,
    triangular: bool = False,
    method: str = "pearson",
):
    """DataFrame Correlation Analysis helper"""
    _r_method = ["pearson", "kendall", "spearman"]
    corr_method = method if method in _r_method else _r_method[0]

    # Find their differences and correlation
    diff = A - B
    result = A.corr(B, method=corr_method)

    # For plotting
    if plot:
        diff.hist()
        if diff[diff > 0].any():
            diff.plot(kind="kde")

    if triangular:
        return result.where(triu(ones(result.shape)).astype(bool))

    return result


# =============================================================================
# Polars Math Utilities (for Polars-TI conversion)
# =============================================================================
import polars as pl

from polars_ti._typing import IntoExpr, PlExpr


def non_zero_range(high: IntoExpr, low: IntoExpr) -> PlExpr:
    """Polars: Returns the difference of high-low, adding epsilon to zeros.

    This prevents division by zero in crypto data where high == low.
    """
    from polars_ti.utils._price import price_difference
    from polars_ti.utils._validate import v_expr

    high_expr = v_expr(high)
    low_expr = v_expr(low)
    diff = price_difference(high_expr, low_expr)
    return pl.when(diff == 0).then(diff + sflt.epsilon).otherwise(diff)


def signed_diff(col: IntoExpr, lag: int = 1) -> PlExpr:
    """Polars: Returns sign of differences (-1, 0, or 1).

    Useful for directional calculations in indicators.
    """
    from polars_ti.utils._validate import v_expr

    expr = v_expr(col)
    diff = expr.diff(lag)
    return pl.when(diff > 0).then(1).when(diff < 0).then(-1).otherwise(0)


def unsigned_differences(col: IntoExpr, lag: int = 1) -> tuple[PlExpr, PlExpr]:
    """Polars: Returns (positive, negative) series from differences.

    positive: 1 where diff > 0, else 0
    negative: 1 where diff < 0, else 0
    """
    from polars_ti.utils._validate import v_expr

    expr = v_expr(col)
    diff = expr.diff(lag).fill_null(0)
    positive = pl.when(diff > 0).then(1).otherwise(0)
    negative = pl.when(diff < 0).then(1).otherwise(0)
    return positive, negative


def fibonacci_weights(n: int) -> list[float]:
    """Returns fibonacci weights as a list for use in Polars rolling expressions."""
    return fibonacci(n, weighted=True).tolist()


def symmetric_triangle_weights(n: int) -> list[float]:
    """Returns symmetric triangle weights as a list for Polars rolling expressions."""
    weights = symmetric_triangle(n, weighted=True)
    return list(weights) if weights is not None else [1.0]


def pascals_triangle_weights(n: int, inverse: bool = False) -> list[float]:
    """Returns Pascal's triangle weights for Polars rolling expressions."""
    return pascals_triangle(n, inverse=inverse, weighted=True).tolist()
