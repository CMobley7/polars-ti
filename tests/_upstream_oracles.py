"""Independent mathematical references for corrected upstream definitions."""

from collections import defaultdict
from math import atan, atan2, cos, degrees, exp, fsum, pi, radians, sin, sqrt

import numpy as np

from scripts.rolling_kernel_audit.reference import original


def stochastic_cycle(source: np.ndarray, length: int, factor: float) -> tuple[np.ndarray, np.ndarray]:
    def stage(data: np.ndarray) -> np.ndarray:
        output = np.full(len(data), np.nan)
        fraction = 0.0
        previous = np.nan
        for index in range(length - 1, len(data)):
            window = data[index - length + 1 : index + 1]
            if not np.isfinite(window).all():
                continue
            span = np.max(window) - np.min(window)
            if span > 0:
                fraction = 100 * (data[index] - np.min(window)) / span
            previous = fraction if np.isnan(previous) else previous + factor * (fraction - previous)
            output[index] = previous
        return output

    first = stage(source)
    return stage(first), first


def msw_reference(source: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate each full DFT directly; retain the frozen exact-flat convention."""
    sine = np.full(len(source), np.nan)
    lead = np.full(len(source), np.nan)
    cosine = [cos(2 * pi * j / period) for j in range(period)]
    sinus = [sin(2 * pi * j / period) for j in range(period)]
    frozen = None
    for index in range(period, len(source)):
        window = source[index - period + 1 : index + 1][::-1]
        if not np.isfinite(window).all():
            continue
        if np.all(window == window[0]):
            if frozen is None:
                frozen = original("cycles.msw").nb_msw(source, period)
            sine[index], lead[index] = frozen[0][index], frozen[1][index]
            continue
        centered = window - window[0]
        real = fsum(value * weight for value, weight in zip(centered, cosine, strict=True))
        imaginary = fsum(value * weight for value, weight in zip(centered, sinus, strict=True))
        phase = (pi if real == imaginary == 0 else atan2(imaginary, real)) + pi / 2
        sine[index], lead[index] = sin(phase), sin(phase + pi / 4)
    return sine, lead


def super_smoother(
    prices: np.ndarray, period: float, first: tuple[float, float], pi_value: float = 3.14159, root: float = 1.414
) -> np.ndarray:
    """Filter prices with Ehlers' two-pole filter, whose listings give the angle in degrees."""
    decay = exp(-pi_value * (root / period))
    turn = 2 * decay * cos(radians(180 * (root / period)))
    gain = decay * decay - turn + 1
    smooth = np.zeros(len(prices))
    smooth[:2] = first
    for row in range(2, len(prices)):
        smooth[row] = (
            0.5 * gain * (prices[row] + prices[row - 1]) + turn * smooth[row - 1] - decay * decay * smooth[row - 2]
        )
    return smooth


def flex_reference(
    prices: np.ndarray, length: int, smooth: int, alpha: float, pi_value: float, root: float, reflex: bool
) -> np.ndarray:
    """Add up the distances to the newest filtered price as in Ehlers' listings, along the slope for Reflex.

    The count runs from 1 to length. The last distance along the slope is 0 by definition.
    """
    line = super_smoother(prices, smooth / 2, (0.0, 0.0), pi_value, root)
    result = np.zeros(len(prices))
    square = 0.0
    for row in range(length, len(prices)):
        slope = (line[row - length] - line[row]) / length if reflex else 0.0
        distance = fsum(line[row] - line[row - back] + back * slope for back in range(1, length + 1)) / length
        square = alpha * distance * distance + (1 - alpha) * square
        if square != 0.0:
            result[row] = distance / sqrt(square)
    return result


def mama_reference(prices: np.ndarray, fast_limit: float, slow_limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Follow Ehlers' EasyLanguage listing in "MAMA: The Mother of Adaptive Moving Averages".

    Two things differ from the listing on purpose, as in the library: the first
    row is 3 instead of 6, and a phase that cannot be calculated is 0 instead of
    the previous one.
    """
    smooth, detrender, in_phase, quadrature, in_phase_2, quadrature_2, real, imaginary, period, phase, mama, fama = (
        defaultdict(float) for _ in range(12)
    )

    def hilbert(series: defaultdict[int, float], row: int) -> float:
        # Equal values cancel exactly in this order, as they do on paper.
        advanced = 0.0962 * (series[row] - series[row - 6]) + 0.5769 * (series[row - 2] - series[row - 4])
        return advanced * (0.075 * period[row - 1] + 0.54)

    for row in range(3, len(prices)):
        before = row - 1
        smooth[row] = (4 * prices[row] + 3 * prices[row - 1] + 2 * prices[row - 2] + prices[row - 3]) / 10
        detrender[row] = hilbert(smooth, row)
        quadrature[row] = hilbert(detrender, row)
        in_phase[row] = detrender[row - 3]
        in_phase_2[row] = 0.2 * (in_phase[row] - hilbert(quadrature, row)) + 0.8 * in_phase_2[before]
        quadrature_2[row] = 0.2 * (quadrature[row] + hilbert(in_phase, row)) + 0.8 * quadrature_2[before]
        homodyne = in_phase_2[row] * in_phase_2[before] + quadrature_2[row] * quadrature_2[before]
        real[row] = 0.2 * homodyne + 0.8 * real[before]
        homodyne = in_phase_2[row] * quadrature_2[before] - quadrature_2[row] * in_phase_2[before]
        imaginary[row] = 0.2 * homodyne + 0.8 * imaginary[before]
        cycle = period[before]
        if imaginary[row] != 0 and real[row] != 0:
            cycle = 360 / degrees(atan(imaginary[row] / real[row]))
        cycle = max(min(cycle, 1.5 * period[before]), 0.67 * period[before])
        period[row] = 0.2 * min(max(cycle, 6), 50) + 0.8 * period[before]
        if in_phase[row] != 0:
            phase[row] = degrees(atan(quadrature[row] / in_phase[row]))
        alpha = max(fast_limit / max(phase[before] - phase[row], 1), slow_limit)
        mama[row] = alpha * prices[row] + (1 - alpha) * mama[before]
        fama[row] = 0.5 * alpha * mama[row] + (1 - 0.5 * alpha) * fama[before]
    rows = range(len(prices))
    return np.array([mama[row] for row in rows]), np.array([fama[row] for row in rows])
