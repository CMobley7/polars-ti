"""Synthetic candles for comparing TA-Lib routes with the native calculations.

The cases hold the situations where C window code and native code tend to part:
flat prices, bars without range or volume, missing inputs, short frames, extreme
price scales and one spike whose rounding residue stays in a running sum.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import polars as pl

PRICES = ("open", "high", "low", "close")
COLUMNS = (*PRICES, "volume")


def candles(rows: int = 420, price: float = 100.0, step: float = 0.5, seed: int = 1, tick: float | None = None):
    """Return a random walk of consistent candles, optionally on a price grid."""
    random = np.random.default_rng(seed)
    close = np.maximum(price + np.cumsum(random.normal(0.0, step, rows)), price / 20)
    open_ = np.r_[price, close[:-1]][:rows] + random.normal(0.0, step / 4, rows)
    high = np.maximum(open_, close) + np.abs(random.normal(0.0, step / 2, rows))
    low = np.minimum(open_, close) - np.abs(random.normal(0.0, step / 2, rows))
    values = {"open": open_, "high": high, "low": low, "close": close}
    if tick is not None:
        values = {name: np.round(np.round(value / tick) * tick, 10) for name, value in values.items()}
    volume = np.round(random.lognormal(np.log(1000.0), 0.7, rows), 3)
    return pl.DataFrame({**values, "volume": volume})


def _replace(frame: pl.DataFrame, rows: Iterable[int], columns: Iterable[str], value: float | None) -> pl.DataFrame:
    selected = pl.int_range(pl.len()).is_in(list(rows))
    return frame.with_columns(
        pl.when(selected).then(pl.lit(value, dtype=pl.Float64)).otherwise(pl.col(name)).alias(name) for name in columns
    )


def _flat(frame: pl.DataFrame, rows: range) -> pl.DataFrame:
    return _replace(frame, rows, PRICES, frame["close"][rows.start - 1])


def spike(rows: int = 3_000, ratio: float = 1e6, seed: int = 5) -> pl.DataFrame:
    """Return one extreme bar followed by small moves around the old price."""
    frame = candles(rows, step=0.0005, seed=seed)
    close = frame["close"][100]
    frame = _replace(frame, [100], ["close"], close * ratio / 2)
    return _replace(frame, [100], ["high", "volume"], close * ratio)


def _first_tick_after_flat() -> pl.DataFrame:
    frame = _flat(candles(seed=3), range(120, 260))
    return _replace(frame, [260], ["high", "close"], frame["close"][259] + 0.01)


CASES: dict[str, Callable[[], pl.DataFrame]] = {
    "ordinary": candles,
    "price grid": lambda: candles(seed=2, tick=0.25),
    "flat then one tick": _first_tick_after_flat,
    "always flat": lambda: _replace(candles(300), range(300), PRICES, 100.1),
    "always zero": lambda: _replace(candles(60), range(60), PRICES, 0.0),
    "single bars without range": lambda: _flat(_flat(candles(seed=6), range(120, 121)), range(200, 202)),
    "bars without volume": lambda: _replace(candles(seed=7), [0, 110, *range(220, 300)], ["volume"], 0.0),
    "missing start": lambda: _replace(candles(seed=9), range(5), COLUMNS, None),
    "missing middle": lambda: _replace(candles(seed=9), [130, 131, 132, 280], COLUMNS, None),
    **{f"missing {name}": lambda name=name: _replace(candles(seed=9), [0, 140, 270], [name], None) for name in COLUMNS},
    "NaN start": lambda: _replace(candles(seed=9), range(5), COLUMNS, float("nan")),
    "NaN middle": lambda: _replace(candles(seed=9), [140, 270], COLUMNS, float("nan")),
    "null beside NaN": lambda: _replace(
        _replace(candles(seed=9), [140], COLUMNS, float("nan")), [143, 270], COLUMNS, None
    ),
    "all missing": lambda: _replace(candles(60), range(60), COLUMNS, None),
    **{f"{rows} rows": lambda rows=rows: candles(rows, seed=10) for rows in (0, 1, 2, 5, 13, 30)},
    "tiny prices": lambda: candles(price=1e-5, step=5e-8, seed=11),
    "high prices on a tiny grid": lambda: candles(price=100_000.0, step=0.02, seed=12, tick=0.01),
    "spike": spike,
    "larger spike": lambda: spike(ratio=1e8),
}
