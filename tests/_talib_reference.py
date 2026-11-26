"""Small direct-binding oracles used by both qualified TA-Lib releases."""

import numpy as np


def flat_rsi_reference() -> float:
    """Return the selected C score for a fully published flat two-bar window."""
    import talib

    return float(talib.RSI(np.ones(12, dtype=np.float64), timeperiod=2)[-1])
