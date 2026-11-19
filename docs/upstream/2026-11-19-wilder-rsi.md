# Seeded Wilder RSI

`rsi("close", length=3, wilder=True)` seeds the average gain and loss
from the first three price changes, using four consecutive finite closes.
After the seed, each average is `(length - 1) / length` times its prior value
plus the new gain or loss divided by `length`. The result is
`scalar * average_gain / (average_gain + average_loss)`. With gain alone
the result is `scalar`, and with loss alone it is zero. When both averages
are exactly zero, the result is `scalar / 2`. With `length > 1`, a flat move
keeps the previous ratio while both averages decay. At `length=1`, a flat
move resets both averages to zero.

Wilder RSI needs a positive integer `length` and case-insensitive
`mamode="rma"`. The finite scale is a real number converted to Float64.
Python and NumPy integer and floating scalars are supported, including
zero and negative scales. Adjacent changes in signed and unsigned 8- to
64-bit integer prices retain their exact integer values. Floating, Decimal
and 128-bit integer prices are converted to Float64 before their exact
adjacent changes are formed.

The seed and a bounded initial part of each run round the exact score once,
to nearest Float64 with ties to even. The subsequent recurrence uses
bounded state. Before final rounding, its score error is smaller than
1/32 of the smallest positive Float64 value. Near a subnormal rounding
midpoint, the output can round to the adjacent Float64 value, including
signed zero. For example, at length two and the smallest positive Float64
scale, `[0, 0, 1] + [1] * 2500 + [3, 2]` ends at positive zero. The exact
score rounds to the first positive subnormal. A negative scale
gives the corresponding negative signs.

Null, NaN and either infinity end the current run. A gap and the warmup of
each run produce Float64 NaN. The result keeps one row per input. An offset
shifts the calculated result and pads it with Polars nulls.

With either `talib` request, `wilder=True` uses the same local calculation.
Omitting `wilder` or setting it to `False` keeps the existing RSI options,
routing and `RSI_<length>` name. At length three on the oscillating example
below, the legacy native route first publishes after one change and reads
about 85.36585 at index 3. Direct TA-Lib first publishes at index 3 with about
83.33333. On a flat run, the legacy native route yields NaN and direct TA-Lib
yields zero after warmup.

Opt-in outputs use `RSI_<length>_wilder`. A nondefault scale adds
`_scalar<value>` so that `scalar=10` and `scalar=10.0` both produce
`RSI_3_wilder_scalar10` at length three. Offset and backend request do not
enter the name.

```python
import math

import polars as pl
import polars_ti as ti

prices = pl.DataFrame({"close": [10, 12, 11, 14, 14, 13, 16]})
scores = prices.select(ti.rsi("close", length=3, wilder=True)).to_series()
assert scores.name == "RSI_3_wilder"
assert scores[:3].is_nan().all()
for score, expected in zip(scores[3:], [250 / 3, 250 / 3, 2000 / 33, 12100 / 147]):
    assert math.isclose(score, expected)
```

```python
flat = pl.DataFrame({"close": [4, 4, 4, 4]})
seeded = flat.select(ti.rsi("close", 3, 10, wilder=True)).to_series()
assert seeded.name == "RSI_3_wilder_scalar10"
assert seeded[:3].is_nan().all()
assert seeded[3] == 5.0
```

QQE still uses legacy RSI internally, and StochRSI uses its existing RSI
calculation. A Study can opt in on an RSI entry and give its output column
to a later entry that accepts a price or signal input.
