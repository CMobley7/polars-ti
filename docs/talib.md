# TA-Lib & native paths

Polars-TI runs fully **without TA-Lib** — every indicator has a native
Polars/Numba implementation. TA-Lib is optional and used for speed/parity where
it has an equivalent.

```bash
uv sync --locked --extra talib   # from the source checkout; optional
```

## The `talib=` flag

Most indicators accept a `talib=` keyword (see the **TA-Lib** column in the
[indicator list](indicators.md)):

```python
from polars_ti.momentum import rsi

df.select(rsi("close", length=14, talib=True))    # TA-Lib path (if installed)
df.select(rsi("close", length=14, talib=False))   # native Polars/Numba path
```

- `talib=True` (default) uses TA-Lib **when it is installed**; if TA-Lib is
  absent it transparently falls back to the native path.
- `alma`, `cti`, `donchian`, `hma`, `ichimoku`, `kurtosis` and `skew` default to
  `talib=None`: TA-Lib for every setting that [it covers](#what-ta-lib-affects), the
  native path for the others. With TA-Lib installed, an explicit `talib=True` is a
  `ValueError` for a setting that TA-Lib does not cover.
- `talib=False` selects the native route on indicators that accept the flag and propagates through all composed indicators (including `bbands`, `aberration`, `halftrend`, `inertia`, `dx`, `kvo`, `cdl_pattern`, `vortex`, `ttm_trend`, `wb_tsv`, `squeeze`, `squeeze_pro`, `dsp`, `eri`, `stc`, `ao`, `coppock`, `kst`, `rmi`, `vwmacd`, `alligator`, `avsl`, `ui`, `eom`, `pvi`, `vhm`, `vwap`, `vwma`), making zero TA-Lib C calls when `talib=False` even when TA-Lib is installed.

At the study level the flag applies to all indicators at once:

```python
df.ti.study(ti.AllStudy, talib=False)   # request native routes
```

## Design rule: native = pandas-ta, talib = TA-Lib

When an indicator can be computed two ways, Polars-TI follows a deliberate rule:

- **`talib=True`** reproduces **TA-Lib** output.
- **`talib=False`** reproduces **pandas-ta's native** semantics.

For most indicators the two modes now agree — the native paths were aligned to
TA-Lib wherever pandas-ta's own native path was buggy. Seeding still depends on
the indicator and options: EMA defaults to an SMA seed, while RMA defaults to
`presma=False` and uses an SMA seed only with `presma=True`. `STDDEV`/`VAR` use
population `ddof=0`; DM/ADX/CMO use Wilder sum-smoothing. A few still differ by design because pandas-ta's native
reference genuinely differs from TA-Lib — most notably **`KAMA`**: pandas-ta had
*only* a native KAMA, so `talib=False` reproduces it while `talib=True` returns
TA-Lib's KAMA (different internal fast/slow constants). The full list is in
[Differences §4c](differences-from-pandas-ta.md#4c-native-vs-ta-lib-paths-talib-flag).

## What TA-Lib affects

- **Candlestick patterns:** all ~60 `cdl_*` patterns now have **native**
  implementations, so they are included in the native study too; `talib=True`
  still uses TA-Lib's C implementation (~19× faster) as the fast path.
- **Indicators with a TA-Lib equivalent:** RSI, ATR, EMA, SMA, MACD, ADX, MFI,
  STDDEV, CMO, TRIX, LINEARREG, etc. — used under `talib=True`.
- **`alma`, `donchian`, `ha` and `ichimoku`** give the native values on both routes,
  within a relative 1e-9 for Float64 prices. TA-Lib covers lengths up to 100,000.
  `alma` also needs `sigma >= 0.01` and `0 <= dist_offset <= 1`; the lengths of
  `donchian` and `ichimoku` must be at least 2. The TA-Lib route of both returns
  Float64 lines for every price type, except the plain shifted close (Chikou).
- **`cti`, `hma`, `kurtosis` and `skew`** run the C function on every stretch between
  missing prices separately, so both routes leave the same rows missing. TA-Lib
  covers lengths from 2 (`cti`, `hma`), 3 (`skew`) or 4 (`kurtosis`) to 100,000
  (`kurtosis`: 10,000).
- **Other settings of these indicators** use the native route by default and are an
  error with `talib=True`. `ha` has no such setting. Lengths must be whole numbers on
  both routes.

### Accepted differences

These differences between the two routes are accepted and tested. All others count as errors.

| Indicator | Difference |
| :--- | :--- |
| `hma` | TA-Lib keeps running sums. After an extreme price they hold its rounding error. Rows that then differ by more than 1e-9 relative stay within 20 rounding units (4.4e-15) of the largest earlier price. A jump of 100,000 times leaves a relative error below 1e-9. |
| `skew`, `kurtosis` | Last digits, where TA-Lib is closer to exact arithmetic. Seen on high prices with small moves and on moves below 0.001%. |
| `skew` | Constant prices give 0 with TA-Lib and NaN natively. `kurtosis` is missing on both routes. |

`ma("hma", ...)` and every `mamode="hma"` use the native average on both routes.
Indicators smooth price differences and volume with it, where that error can be larger
than the values themselves.

Three more differences are known but not accepted yet.

- `cti`: TA-Lib keeps running sums, which leave a small error. In quiet markets, where
  the price stands still for a long time and then moves a little, it reached 6e-10 at
  lengths up to 14, 7e-9 at 56 and 3e-8 at 224. After a fall to a hundredth of the price
  it reached 2e-9 at length 7. These are the largest errors observed, not a proven limit.
  The native values are exact to about 1e-14 there. When an earlier jump, or the price
  itself, is several hundred million times larger than the moves inside the window, the
  native route is the inexact one. Invented prices of this kind gave errors from 1e-8 to
  5.5e-6, while TA-Lib stayed exact to better than 1e-13.
- `hma` with an infinite price: native prints infinity on some rows that are missing
  with TA-Lib.
- `donchian` and `ichimoku` with Float32 prices: native rounds the middle lines to
  Float32, a relative difference of up to about 1e-7. TA-Lib returns the exact middle in
  Float64. The upper and lower bands are equal.

### Indicators that stay native although TA-Lib has a similar function

A route is added only where TA-Lib gives the native values and missing rows on
every kind of data, apart from the accepted differences.
`tests/test_talib_route_equivalence.py` holds one failing row for each indicator below.

| Indicator | Difference |
| :--- | :--- |
| `cmf`, `emv`, `marketfi` | bars without volume: TA-Lib gives 0, native infinity or NaN |
| `cvi`, `er`, `imi`, `massi`, `vhf` | flat prices: TA-Lib gives a number, native NaN |
| `ui` | a rolling peak of zero: TA-Lib gives 0, native NaN or infinity; Float32 prices: native computes in Float32 |
| `er`, `qstick`, `dpo` | TA-Lib keeps running sums, so an extreme bar leaves an error in later rows |
| `median` | windows that hold a NaN input |
| `mcgd`, `pvt`, `wad`, `nvi` | other first rows; TA-Lib NVI also has no length |
| `rma`, `cksp` | other seed; with `presma=True` or `tvmode=True` other values after a gap |
| `cg`, `fisher`, `kdj`, `ssf`, centered `dpo` | another formula or start |

## CI coverage

CI runs the full test suite on **Python 3.12, 3.13 and 3.14**, each with
**the Polars 2.1.0 minimum and the locked release**, and **TA-Lib installed and absent**.
The locked release resolves to 2.2.0 while `pyproject.toml` keeps `>=2.1.0,<3`.
See [compatibility](compatibility.md) and [development](development.md#ci-matrix).
You can reproduce the no-TA-Lib path locally even with TA-Lib installed:

```bash
POLARS_TI_SIMULATE_NO_TALIB=1 uv run pytest tests/ -q
```
