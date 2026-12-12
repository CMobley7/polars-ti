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

## CI coverage

CI runs the full test suite on **Python 3.12, 3.13 and 3.14**, each with
**the Polars 2.1.0 minimum and the locked release**, and **TA-Lib installed and absent**.
The locked release resolves to 2.2.0 while `pyproject.toml` keeps `>=2.1.0,<3`.
See [compatibility](compatibility.md) and [development](development.md#ci-matrix).
You can reproduce the no-TA-Lib path locally even with TA-Lib installed:

```bash
POLARS_TI_SIMULATE_NO_TALIB=1 uv run pytest tests/ -q
```
