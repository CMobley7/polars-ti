"""Independent mathematical references for corrected upstream definitions."""

from math import atan2, cos, fsum, pi, sin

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
