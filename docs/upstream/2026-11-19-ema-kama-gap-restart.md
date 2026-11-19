# EMA and KAMA restart after gaps

EMA and KAMA accept keyword-only `gap_policy="restart"`. Each null, NaN,
positive infinity or negative infinity ends a finite run. The next finite
price starts a new run with its own seed. Gaps and warmup remain at their
original positions as Float64 NaN. Every result has one row per input.
The default `gap_policy="legacy"` continues the historical choices for
gaps, seed readiness, output names and backend routing.

## Seeds and routing

Indices in the table start at zero within a finite run.

| Configuration | Seed and first result |
| :--- | :--- |
| Recursive EMA, `presma=True` | SMA of `length` prices at `length - 1`, then recursive smoothing. Eligible TA-Lib EMA uses its configured lookback. |
| Recursive EMA, `presma=False` | First price, then recursive smoothing on the local route. |
| Adjusted EMA, `presma=True` | SMA of `length` prices at `length - 1`, then normalized exponential weights. |
| Adjusted EMA, `presma=False` | First price, then normalized exponential weights. |
| Native KAMA, including custom `fast` or `slow` | SMA at `length - 1`, then the existing efficiency-ratio calculation. |
| TA-Lib KAMA with `fast=2, slow=30` | For `length > 1`, starts from the preceding price and first publishes at `length` with zero configured unstable period. `length=1` outputs the first price at that setting. |

Adjusted EMA uses the local calculation for either `talib` request. For
`length=1`, each finite price is returned as it is. Legacy adjusted EMA
holds its latest value through a gap. TA-Lib KAMA's configured unstable
period applies separately to every restart run.

Restart lengths are positive integer row counts. First-price EMA accepts
lengths through `2**63 - 2`. An eligible TA-Lib expression validates the
period at construction, including for empty or short inputs. On the pinned
TA-Lib builds, the EMA route accepts 2 through 100,000 and the KAMA route
accepts 1 through 100,000. Local SMA-seeded EMA and local KAMA accept periods
whose decimal names fit the active Python integer conversion limit. A run
with insufficient observations for its selected lookback returns only NaNs.

## Names and offsets

Recursive EMA restart outputs use `EMA_<length>_gaprestart` for an SMA
seed and `EMA_<length>_presma0_gaprestart` for a first-price seed.
Adjusted output adds `_adjust1` immediately after the length. KAMA uses
`KAMA_<length>_<fast>_<slow>_gaprestart`. Backend choice and offset have no
effect on the name. Accessor aliases and Study entries accept the policy.

Offsets apply after restoring the original row positions. EMA pads with
Polars null. KAMA pads with Float64 NaN.

```python
import math

import polars as pl
import polars_ti as ti

prices = pl.DataFrame({"close": [1.0, 2.0, 4.0, 8.0, None, 4.0, 8.0, 16.0, 32.0]})
scores = prices.select(
    ti.ema("close", length=3, adjust=True, gap_policy="restart"),
    ti.kama("close", length=3, talib=False, gap_policy="restart"),
)
ema = scores["EMA_3_adjust1_gaprestart"]
kama = scores["KAMA_3_2_30_gaprestart"]
assert ema[4:7].is_nan().all() and kama[4:7].is_nan().all()
assert math.isclose(ema[7], 28 / 3) and math.isclose(kama[7], 28 / 3)
assert math.isclose(ema[8], 220 / 9) and math.isclose(kama[8], 524 / 27)
```

```python
with_offsets = prices.select(
    ti.ema("close", 3, talib=False, offset=1, gap_policy="restart"),
    ti.kama("close", 3, talib=False, offset=1, gap_policy="restart"),
)
assert with_offsets["EMA_3_gaprestart"][0] is None
assert math.isnan(with_offsets["KAMA_3_2_30_gaprestart"][0])
```

Both KAMA routes default to fast and slow periods of 2 and 30, with the
different initial states shown above. Alternate KAMA seeds and drift and
previous-bars TTM remain deferred pending a consumer requirement.
