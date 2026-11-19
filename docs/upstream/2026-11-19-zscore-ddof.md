# Z-score degrees of freedom

`zscore(..., ddof=0)` uses population standard deviation by default.
Pass `ddof=1` for sample standard deviation. The standard deviation is the
square root of the sum of squared deviations from the window mean divided by
`length - ddof`. The score divides the last price's deviation from that mean
by the standard deviation times `std`. On closes `[1, 2, 3]` with a three-row
window and `std=1`, the first population score is `sqrt(3/2)` and the first
sample score is `1`.

`ddof` is keyword-only and accepts integer degrees from 0 through 255.
Valid windows with `ddof >= length` yield NaN. Positive degrees use exact
sliding moments of the ingested Float64 prices before rounding the score.
This preserves tiny, nonzero deviations even when a window contains prices
of very different magnitudes.

Warmup, flat windows, and windows containing null, NaN or either infinity
produce Float64 NaN. The score can resume at the first complete consecutive
finite window. Offsets apply afterward and pad with Polars null. On a
nonflat defined window, a zero `std` raises `ZeroDivisionError`, a NaN
`std` yields NaN, and either infinite `std` yields signed zero.

The fourth positional argument is still `offset`. The population name
is `ZS_<length>`, with the optional existing `_std<multiplier>` token.
A positive degree adds `_ddof<n>` after that token. For example,
`ZS_3_std2` and `ZS_3_std2_ddof1` can be selected or appended together.

```python
import math

import polars as pl
import polars_ti as ti

prices = pl.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]})
scores = prices.select(
    ti.zscore("close", length=3),
    ti.zscore("close", length=3, ddof=1),
    ti.zscore("close", 3, 2.0, 1, ddof=1),
)
assert math.isclose(scores["ZS_3"][2], math.sqrt(3 / 2))
assert scores["ZS_3_ddof1"][2] == 1.0
assert scores["ZS_3_std2_ddof1"][0] is None
assert scores["ZS_3_std2_ddof1"][3] == 0.5
```
