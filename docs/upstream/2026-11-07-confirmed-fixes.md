# Confirmed November 2026 upstream fixes

This change follows the [November 6 audit](2026-11-06-commit-review.md) of
pandas-ta-classic through `ee71ae7b044d54ef0e628d82192dfd3c00e4ccc3`. Independent
checks against definitions and the installed TA-Lib (Python wrapper 0.8.0,
C library 0.8.1) narrowed the audit to the fixes below. Historical fixtures and
[audit measurements](2026-11-06-probe-evidence.json) describe the pre-fix
behavior and remain useful as such. The parity tests use independent expected
values for the affected columns.

| Area | Result and migration impact |
| --- | --- |
| FOSC and DPO | FOSC measures error against the prior bar's forecast and starts one bar later. Causal DPO subtracts the current SMA from the delayed close; `centered=False` and `lookahead=False` select the same expression. Default centered DPO is that expression shifted backward. |
| NVI, PVT and KST | NVI compounds fractional returns on lower volume. PVT accumulates fractional returns times volume and retains its undefined first bar. KST uses the weighted sum of percentage ROC averages; its line and signal are scaled down by 100. |
| STC and EBSW | Each STC stochastic stage requires a complete window. A flat range holds the previous fraction, and smoothing starts at the first complete fraction. EBSW initializes its recurrence at bar 11 from the actual prior close; its first `length` rows and zero-power results are undefined. Its explicit legacy coefficient option still works. |
| VFI | Uses log-change population volatility over 30 bars, a volatility-scaled cutoff, signed capped volume, the previous bar's average volume as denominator, and the selected three-bar smoothing. Nonpositive or missing typical prices do not create volume contributions. |
| PSAR | Seeds the extreme from the second valid bar, excludes the seed bar from the next stop guard, and reverses on a touch. Stop, AF and reversal fields follow the same state. `af0` initializes AF and `af` increments it. A supplied close still seeds the local recurrence and determines its long/short split. The optional C SAR path is used when it can represent the seed and step and its stops agree with the native state. |
| Supertrend | Ratchets and releases both final bands independently; the direction warmup follows the available ATR. Retains the existing previous-band transition rule and native ATR options. With ordinary bands the corrected values agree with C SUPERTREND on the test corpus. C compares the current active final band and can differ when bands cross (e.g. with small multipliers). |
| Fisher and MSW | Nonflat Fisher normalizes by the true range; exactly flat windows and the initial seed retain their conventions. MSW uses the correct phase of a nonzero DFT vector, including the imaginary-axis limit. It retains the historical flat-window convention and the rolling DFT, with recomputation when an expired outlier would dominate the surviving spread. The corrected nonflat phase intentionally differs from Tulip's absolute-threshold behavior. A zero first harmonic has no defined phase; near-zero vectors are sensitive to rounding even in nonflat windows. |
| Leading missing rows | HA, OBV/AOBV, RSX, EBSW, PSAR, Supertrend, MFI, PSL and KVO start at valid required inputs. The output stays row aligned and offsets apply after warmup. Each OBV backend retains its own seed. |
| Candles and signals | Candle thresholds use C's sequential seed and arithmetic order; native Doji uses signed ranges and guards its current OHLC. Crossings require finite adjacent observations; `tsignals` treats float NaN as null. Existing equality and gap-transition conventions remain. |
| Flat ranges and FWMA | Flat BOP and MARKETFI with positive volume report exact zero. MASSI remains undefined when its EMA denominator is zero. FWMA normalizes Fibonacci weights before they can overflow, including lengths 1475 and 1500. |
| Study and MA dispatch | Malformed Study entries and study-wide keys accepted by none of its indicators honor `errors="raise"`, `"warn"` or `"ignore"`. APO falls back to the common MA dispatcher when TA-Lib cannot express a supported mode. PPO uses that dispatcher for supported native modes beyond SMA/EMA; modes available only through TA-Lib require that backend. |
| Custom imports | Resolve the actual source and reject conflicting names before execution. Load fresh code and its eager sibling imports as one generation, validate all modules, and then register the batch. Failure raises `ImportError`, retains prior registrations and restores loader-owned module entries and paths. Successfully registered categories remain importable for delayed sibling imports. Arbitrary effects of executing trusted custom code are outside the rollback contract. |

Direct `vfi(close, volume, length, coef, vcoef, mamode, offset)` calls keep their
positional order. Pass `high=` and `low=` together for HLC3; omit both to use
close as the typical-price proxy. `df.ti.vfi()` uses the default high and low
columns when both exist, and the proxy when neither exists. Supplying or finding
only one member raises an error. Explicit column names must exist.

The initial audit's TTM Trend recommendation compares a different definition;
the documented current-inclusive local formula and warmup are unchanged. It also
mentioned a Doji `naive` option absent from the local API. The PSAR findings
extended beyond the clamp and touch: the prior code also seeded the extreme from
the wrong bar and ignored `af` when `af0` was explicit.

Separate compatibility decisions include interior-gap compression, flag and
warmup representation, Float64 promotion, naming, general validation changes,
KAMA and RSI conventions, EMA adjustment, new BBANDS/Z-score options, new
indicators, and dependency expansion. Hilbert's undefined tail after an
interior gap remains as documented in the [September review](2026-09-release-review.md).
