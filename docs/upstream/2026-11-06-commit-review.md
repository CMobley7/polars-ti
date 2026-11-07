# pandas-ta-classic adoption review November 2026

See the [independently confirmed fixes and errata](2026-11-07-confirmed-fixes.md)
for what was adopted and which recommendations remain separate decisions.

Polars-TI should incorporate further correctness fixes from pandas-ta-classic. The highest-priority changes correct **FOSC, causal DPO, NVI, PVT, KST, STC, VFI, EBSW, PSAR and Supertrend**, followed by missing-data handling, candle thresholds, signal comparisons and long Fibonacci weights. Several other upstream changes are API conventions that need a deliberate compatibility decision.

**No new indicator modules were added upstream during this range.** The useful additions are corrections, stronger contracts, tests and a few expanded parameter capabilities. Existing indicators missing from Polars-TI, such as CPR and MACDEXT, are an older parity backlog.

## Scope and evidence

- Upstream: [starting commit f8a9788f](https://github.com/xgboosted/pandas-ta-classic/commit/f8a9788f390309722de2ae64318587576b221cde), July 13, **2026**, through [main at ee71ae7b](https://github.com/xgboosted/pandas-ta-classic/commit/ee71ae7b044d54ef0e628d82192dfd3c00e4ccc3), October 31, 2026, as available on November 6 in America/New_York.
- Local implementation: `07187c6a50d5a3b2c29d226bf591410e5dada9ed`, including the September upstream fixes and subsequent kernel, compatibility and packaging work.
- **812 commits including the starting commit; 811 after it.** This includes 477 non-merge commits and 335 merges. Of the non-merge commits, 255 touch runtime-package paths, including documentation and stubs. All merges were checked with `git show --remerge-diff`: 36 have resolution differences, 14 touching runtime paths.
- The range is based on Git ancestry, not author-date filtering. Some branch commits have author dates before July 13 but entered the reviewed history later.
- [Complete commit ledger](2026-11-06-commit-ledger.csv): one row per SHA, with author/committer dates, disposition, assessment, source URL, changed paths and candidate local files. Merge paths identify resolution differences; ordinary merge rows refer to their separately listed constituent commits. Candidate local paths are basename matches to aid navigation, not claims of identical implementations.
- [Probe evidence](2026-11-06-probe-evidence.json): environment, scope, baseline results and individual numerical/contract measurements. A differing probe is interpreted below; a difference alone does not establish a defect.

The full existing suite passed: **3,416 passed, 56 skipped**, in 48.07 seconds. This is a baseline check; the audit reproduces cases that the existing suite does not reject. Production code, permanent tests, dependencies and golden fixtures were not changed.

Probes used the existing Python 3.14.7, Polars 1.44.2, NumPy 2.5.3, Numba 0.67.0 and pandas 2.3.3 environment. The pinned classic source archive was imported with its generated version metadata supplied; its declared pandas floor is newer, so these runs establish the specific measured comparisons, not that its complete supported test matrix passes here. Definition transcriptions and direct installed C oracles provide separate checks for the principal formula findings.

The source-tree comparison adds only `_keywords.py` and `py.typed` under the upstream runtime package, and removes the data-fetching modules. Neither addition is an indicator.

## F01 Correct indicator formulas

These affect ordinary finite input, not just unusual boundaries. Fixing them requires explicit numerical migration notes and independent expected values.

| Indicator | Current local behavior | Change to adopt | Evidence and source |
| --- | --- | --- | --- |
| FOSC | Compares close with the same bar's TSF. | Compare with **the previous bar's TSF**, the forecast made for this bar. | Direct installed TA-Lib FOSC disagrees on all 687 currently published bars of the 700-row corpus, including one premature warm-up value. [07344088](https://github.com/xgboosted/pandas-ta-classic/commit/07344088dad08f30265fd07f2457398ddae4bb43). |
| DPO with `lookahead=False` or `centered=False` | `close - SMA.shift(t)`. | `close.shift(t) - SMA`; the centered form moves that result back by `t`. | Direct TA-Lib DPO confirms the causal formula; the probe differs in 681 cells, with 11 mask differences. The default centered formula already has the correct algebra. [07344088](https://github.com/xgboosted/pandas-ta-classic/commit/07344088dad08f30265fd07f2457398ddae4bb43). |
| NVI | Adds percentage ROC to the initial index when volume falls. | Compound by `1 + fractional_return` on qualifying bars. | Close `[100,110,121,133.1]` with falling volume should give `[1000,1100,1210,1331]`; local output is `[1000,1010,1020,1030]`. Direct TA-Lib NVI also confirms the discrepancy. [07344088](https://github.com/xgboosted/pandas-ta-classic/commit/07344088dad08f30265fd07f2457398ddae4bb43). |
| PVT | Accumulates volume times ROC with `scalar=100`. | Use fractional ROC, `scalar=1`. | On the short example, expected contributions accumulate to `[30,50,60]`; local values are `[3000,5000,6000]`. Direct TA-Lib confirms the scale error and additionally seeds its first bar at zero, whereas both local and current classic leave it undefined. Treat that seed separately. [07344088](https://github.com/xgboosted/pandas-ta-classic/commit/07344088dad08f30265fd07f2457398ddae4bb43). |
| KST | Multiplies the weighted sum of percentage ROC averages by another 100. | Remove the extra multiplication. | All 656 defined KST-line values differ by a factor of 100 from the source transcription; the signal inherits it. [d64db6ad](https://github.com/xgboosted/pandas-ta-classic/commit/d64db6ade73fe9888f62288c130d7886fe692396). |
| STC | Recomputes its first stochastic only when the rolling MACD **minimum** is positive; computes partial windows and substitutes range 1 for a flat range. | Gate on a positive **range**, preserve state through a degenerate range, and require the intended stochastic lookback before publishing. | Source transcription disagrees on 636 line cells, including 18 mask differences; maximum common-value error is almost 100. [d64db6ad](https://github.com/xgboosted/pandas-ta-classic/commit/d64db6ade73fe9888f62288c130d7886fe692396), [08cb4dc3](https://github.com/xgboosted/pandas-ta-classic/commit/08cb4dc31a7c56dc69324838bdb9c8c397cc4b46). |
| VFI | Uses close in place of HLC3, `coef * close` as its cutoff, volume times price change as flow, and an average of average volume as denominator. | Use HLC3; volatility cutoff `coef * stdev(log_change,30) * close`; signed capped volume; prior-bar average volume as denominator; selected 3-bar smoothing. Add high/low to the function and accessor contract. | Every one of the 439 finite local values is zero on the deterministic corpus; the source transcription varies, with maximum difference about 18.04. [d135bee2](https://github.com/xgboosted/pandas-ta-classic/commit/d135bee27a37c4cd4775392db4f04dd7b53fbde3). |
| TTM Trend | Includes the current HL2 bar and reports `-1` before its average exists. | Average the **previous** `length` HL2 observations; leave undefined comparisons missing. | Source transcription differs on 52 cells, including six warm-up cells, on 700 rows. [d64db6ad](https://github.com/xgboosted/pandas-ta-classic/commit/d64db6ade73fe9888f62288c130d7886fe692396), [3539d0c5](https://github.com/xgboosted/pandas-ta-classic/commit/3539d0c57a1d54df313e2b88100d26a16f86aa45). |
| EBSW | Default coefficients already use radians, but the recurrence starts at bar `length` with previous close zero. It also publishes an initialization seed. | Follow the cited recurrence from bar 11 using the actual preceding close, while keeping the selected public lookback mask. | With the same first-40-bar publication mask, the source transcription differs on 137 cells, including one mask cell. This is **not** a request to re-fix radians on the already corrected default path. [2985d38b](https://github.com/xgboosted/pandas-ta-classic/commit/2985d38bce0cc15ca0f869606addf7f76c7160c2). |

Local PVI already compounds correctly and passes the independent short identity. Its `length=255` controls a signal moving average and its default seed is 100; classic's PVI API uses `length` for ROC and a different default seed. Preserve the local signal feature and document the differences rather than replacing it with the upstream function wholesale.

## F02 Correct PSAR boundaries and Supertrend bands

**PSAR:** local `_nb_psar` still clamps bar 2 against bar 0 as well as bar 1, and reverses only on `>`/`<`. Upstream [6ba21666](https://github.com/xgboosted/pandas-ta-classic/commit/6ba21666e713946a02d7bc9dd4b33e37364a637f) excludes the seed bar from bar 2's clamp and reverses on a touch, `>=`/`<=`. Local combined native stops differ from installed TA-Lib SAR on six of 699 defined observations; current classic agrees within floating-point noise. Correct the native stop, acceleration and reversal outputs together. Substituting a TA-Lib stop while retaining inconsistent native metadata would leave the result internally contradictory.

**Supertrend:** local code ratchets only the currently active band. Upstream [453cbba9](https://github.com/xgboosted/pandas-ta-classic/commit/453cbba99a7dede73fb43e62faa582a164f20bd0) ratchets both final bands with their independent reset conditions. An isolated identical-band-input comparison differs on 58 of 493 defined stops. A separate valid-OHLC corpus, seed 990, `length=7, multiplier=1`, differs from direct TA-Lib SUPERTREND on 11 settled stops, with maximum absolute error about 2.64. The ordinary default corpus's direction series happens to agree after warm-up; that does not verify stop levels.

Local TRIMA already uses the correct even-length windows. CKSP's book/TradingView defaults are coherent locally, and the explicit TradingView mode agrees with the independent source transcription. Neither needs the corresponding upstream formula repair.

## F03 Restore price scale invariance

Adopt [4a7e4f10](https://github.com/xgboosted/pandas-ta-classic/commit/4a7e4f10a44afec39f10fd12fc0e578906e15ae0).

- Fisher still floors the HL2 range at an absolute `0.001`. Multiplying all OHLC prices by `1e-6` changes 1,381 output cells; maximum oscillator difference is about 11.65. Use exact nonflat ranges and a scale-relative flat-window test.
- MSW still branches on `abs(real_part) > 0.001`, and its zero-real-part fallback is `±pi` rather than the `±pi/2` limit. The same rescaling changes 1,388 cells, with differences approaching 2 on a sine output bounded by ±1.

Keep the local rolling-DFT optimization. Its uncertainty/recomputation conditions also reference the old threshold and must be updated with the phase rule. Replacing it with upstream's window dot products would discard previous performance work unnecessarily.

## F04 Extend missing-data handling beyond the September fixes

The September prefix adapter deliberately removes only leading missing rows. Later upstream work adds recovery through interior gaps: [5ee6e190](https://github.com/xgboosted/pandas-ta-classic/commit/5ee6e190db01159431f59fd89c563e4a70853826), [d939bbcb](https://github.com/xgboosted/pandas-ta-classic/commit/d939bbcbbb8a1b4f1e224521645a637507415d8e), [2b79caf2](https://github.com/xgboosted/pandas-ta-classic/commit/2b79caf2a205dc26d409e32679ff2c927d16ff46), [ca7f6637](https://github.com/xgboosted/pandas-ta-classic/commit/ca7f663790d151ab157dd9daa50b558bd13dfa5c), and subsequent missing-row masks.

Confirmed remaining local cases:

| Input | Local result |
| --- | --- |
| One fully missing row at position 350 | Fisher, JMA, native KAMA, HWMA, LRSI, SSF, VIDYA and EBSW have **no finite output anywhere after row 500**. MACD recovers in this probe and should not receive an unnecessary rewrite. |
| Seventeen missing rows prepended | HA loses three of its four complete output columns; OBV becomes entirely missing; AOBV, RSX, EBSW and KVO differ substantially; PSAR and Supertrend have boundary/mask differences. |
| Missing prefix before native MFI | Thirteen premature values survive instead of a fresh complete lookback. Ordinary finite-input MFI already begins at the correct bar. |
| Missing prefix before PSL | Missing differences become zero before rolling, producing eleven premature values. Aroon and QQE pass this particular prefix probe. |
| Interior missing candle | Shortline, Longline and Hammer lose later detections; Doji also differs from computation over observed bars. Engulfing passes the selected probe. |

Adopt explicit recovery and missing-row masks, but first settle the meaning of a period after a gap. Classic often computes over observed bars, equivalent to dropping missing rows and restoring their positions. A rolling window over elapsed rows has different semantics. Keep the existing documented Hilbert behavior—undefined state from an interior gap onward—until that public contract is deliberately changed; it is not an undiscovered implementation accident.

Distinguish null from floating NaN throughout. Most NumPy adapters see both as NaN, while expression comparisons and casts can behave differently.

## F05 Match candle thresholds exactly

Adopt the arithmetic fixes in [ad8ebe5b](https://github.com/xgboosted/pandas-ta-classic/commit/ad8ebe5b47e8e41957a9e8edc0805d25e777490e) and [9c7e85f5](https://github.com/xgboosted/pandas-ta-classic/commit/9c7e85f51c825795a4bafd6cd3f0202c4f0e12b7).

The local candle framework precomputes `factor / (period * divisor)` and multiplies that by the running total. TA-Lib instead computes `factor * (total / period) / divisor`, with sequential initialization. Algebraic equality does not preserve the final bit at a detection threshold.

Three crafted upstream threshold examples, checked against the installed C implementation, reproduce incorrect local classifications for **Longlegged Doji, Shortline and Doji**. The change is material despite passing ordinary SPY fixtures: output moves by a whole detection unit, 100.

Doji additionally needs tests for the signed high-low range, `naive` warm-up boundary, flat candles, and infinite rows. Combine this with F04's observed-bar policy if adopted. The shared compiled candle-average rewrite is a possible native speed improvement, but its performance should be measured locally. Existing TA-Lib dispatch remains the established acceleration path.

## F06 Repair signal missingness and NaN comparisons

The cross helpers need finite-input guards. `cross([0, NaN], [1,1])` currently reports a bullish cross on the NaN. This is a direct consequence of Polars NaN ordering and is independent of the crossing convention. Upstream's signal changes are included in [453cbba9](https://github.com/xgboosted/pandas-ta-classic/commit/453cbba99a7dede73fb43e62faa582a164f20bd0).

Classic now defines crossing as previously at-or-below and currently strictly above, with the mirrored bearish rule. Local helpers expose an explicit `equal` argument and default to allowing a touch. Preserve that choice unless changing it intentionally; fixing NaN handling does not require silently changing equality semantics.

Adopt the gap handling principle of [9474d39f](https://github.com/xgboosted/pandas-ta-classic/commit/9474d39f5a6304331fba30d816313cbd077b7028). Local `tsignals` raises `InvalidOperationError` when a float trend contains NaN. A null trend survives as an undefined trend rather than the previous position. Local `xsignals` also needs an observed-value crossing check so a threshold crossing through a gap is not lost. Define whether missing trends hold the position and ensure the gap itself emits no trade.

## F07 Publish unknown values as unknown

Upstream added broad warm-up and missing-row contracts in [d494e083](https://github.com/xgboosted/pandas-ta-classic/commit/d494e08380c1e2a3e5161f466c30987fa309ae42), [08cb4dc3](https://github.com/xgboosted/pandas-ta-classic/commit/08cb4dc31a7c56dc69324838bdb9c8c397cc4b46), [35d36e97](https://github.com/xgboosted/pandas-ta-classic/commit/35d36e973fcf24943c19d1e37a96d72d071ba781), [e3d59cb1](https://github.com/xgboosted/pandas-ta-classic/commit/e3d59cb1864ecbc48bbed4065d5d739c647ce6bf), and [c3bf715b](https://github.com/xgboosted/pandas-ta-classic/commit/c3bf715b27412ec0185e4d41a9a8bc0db955d1de).

Remaining local examples include Squeeze/Squeeze Pro reporting `NO=1` before the bands exist, Thermo flags reading zero before their comparison average exists, RSX publishing 50 placeholders, LRSI publishing its initial 0/0 placeholder, and Fisher/EBSW exposing recursion seeds. STC masks the outer MA lookback but still publishes before the nested stochastic lookbacks complete. TTM warm-up is part of F01.

Increasing/decreasing, SMC Sweep and run flags currently conflate unavailable input with a false condition. Changing these to nullable results is a useful API decision, especially for model features. Polars can preserve nullable integer/boolean types; classic's change to float64 flags need not be copied.

Local Supertrend and QQE already avoid the particular leading zero-valued fields discussed upstream, and WAD already starts undefined. QQE differs from a Wilder-based source transcription on native input, but the established native RSI convention also differs; that probe does not independently justify a new QQE formula change.

## F08 Replace epsilon side effects with explicit definitions

The degenerate-input changes are a sequence, including [c0f8e9f4](https://github.com/xgboosted/pandas-ta-classic/commit/c0f8e9f439332fe8d4f11582f98abadd1e3cc067), [b4a3df9a](https://github.com/xgboosted/pandas-ta-classic/commit/b4a3df9a533843bee16b32675d3f582d72023807), [a0cde388](https://github.com/xgboosted/pandas-ta-classic/commit/a0cde388f3f5662944f23a56aaa79b8aee9addee), [466f2507](https://github.com/xgboosted/pandas-ta-classic/commit/466f2507169fbdc6890a5d09bf5f426b104e36fd), [ed74a4bf](https://github.com/xgboosted/pandas-ta-classic/commit/ed74a4bfee4555d41293b6f5eb594c8a9ffccdd8), and [5eb2d6d6](https://github.com/xgboosted/pandas-ta-classic/commit/5eb2d6d61ffad70e1a6800fcb2a49d2b1c8cc0a2). Evaluate the final behavior rather than replaying intermediate guards.

Unambiguous local corrections:

- Native **BOP returns 1 on perfectly flat OHLC**, because epsilon is inserted into both numerator and denominator. It should report no buying or selling pressure; installed TA-Lib gives zero.
- **MASSI returns 25 on an entirely zero-range series**, its default rolling length, because epsilon/epsilon looks like an ordinary ratio of one.
- **MARKETFI reports a tiny positive movement** on flat bars rather than exact zero. Similar range arithmetic sites in ACCBANDS, PDIST and EMV/EOM deserve explicit zero-range regressions.

Other changes require a published convention. Native CMO, ER, RSI, Williams %R, Stochastic, StochRSI, Chop, VHF, RVI and MFI all return missing on the fully flat probe. Classic selects zero for many cases and now selects RSI's neutral midpoint. Zero, missing, and a mathematically real nonzero/zero infinity are different outcomes; avoid one generic rule for every ratio.

StochRSI needs particular attention: the local code suppresses only exact zero range, and makes that case missing. Tiny rounding residue after movement can instead be expanded into a large false oscillator. A tolerance on RSI's fixed 0–100 scale is appropriate; the same absolute tolerance on price variance would erase legitimate small-scale inputs.

Local true range and Keltner width already reach exact zero. Keep the public `non_zero_range` helper compatible if needed while removing inappropriate uses. Do not delete it merely because classic did.

## F09 Stabilize long Fibonacci weights

[28b2f5f2](https://github.com/xgboosted/pandas-ta-classic/commit/28b2f5f2d1b7b9e65ff31a92480e206b1a992ee4) addresses integer overflow upstream. Local Fibonacci uses floating Binet powers, so the exact implementation differs, but the boundary defect remains: **FWMA on constant ones produces all-missing output at length 1475 and 1500**. Length 91 works locally and should not be reported as a local failure.

Use overflow-safe normalized weights, or exact integer construction with normalization before conversion, while preserving the local FIR optimization and short-input allocation guards. The defining regression is that any complete window of a constant finite series returns the constant at large supported lengths.

## F10 Decide and enforce numeric input promotion

Upstream [d17ae036](https://github.com/xgboosted/pandas-ta-classic/commit/d17ae03699dba46c99fc3d18d015a776dbc67294) and [e2f7f0af](https://github.com/xgboosted/pandas-ta-classic/commit/e2f7f0af58e06b93d11f6590ce4c8f62d22fb827) standardize computation on float64, including nullable and float32 input.

Most local kernels already cast arrays, but expression-only paths do not. HL2, OHLC4 and native BOP preserve Float32 and differ from computation on the **same quantized inputs promoted to Float64**. On the probe, OHLC4 differs on 551 of 700 cells, by up to approximately `9.54e-6`.

Adopting a common Float64 compute contract would make native and accelerated paths more consistent. Test nullable integers, booleans, large integers and Float32 explicitly; conversion cannot recover precision already absent from a Float32 input or represent every integer beyond `2**53` exactly.

## F11 Tighten validation and Study contracts

The numeric, boolean, string and keyword sweeps introduce useful principles: reject malformed explicit input, name the public function and parameter, and avoid silent substitutions. Local `v_pos_int` prevents the previously identified kernel crashes, but does not establish a package-wide validation contract.

Confirmed examples:

- `ma("typo", ...)` silently computes EMA.
- Reversed MACD fast/slow periods are silently swapped. Classic now rejects them in its 19 relevant APIs; choosing rejection locally is an intentional API change.
- Malformed Study entries can print errors during construction or be skipped by execution, even under `errors="raise"`.
- Study-wide keywords are filtered per indicator, so a typo unused by every entry can disappear. Validate the union of accepted keys while still allowing intentionally shared options to reach only applicable indicators.
- `v_expr` can return `None` for invalid required input instead of raising at the API boundary.
- `total_time` uses calendar seconds correctly already, but silently interprets an unknown unit as years.

Relevant commits include [1826ec8d](https://github.com/xgboosted/pandas-ta-classic/commit/1826ec8debe669ede1c555230e091bd6797a0410), [6738c007](https://github.com/xgboosted/pandas-ta-classic/commit/6738c007aa2beecbaf7ef4b935d79fcd73b2ad94), [1107d063](https://github.com/xgboosted/pandas-ta-classic/commit/1107d0632350556cc9b5a5f49c103a79a222904f), [2d7f071e](https://github.com/xgboosted/pandas-ta-classic/commit/2d7f071ee5f30ec9c4911284af4206685272ecf1), and [aa65a5eb](https://github.com/xgboosted/pandas-ta-classic/commit/aa65a5eb43e4ed7dbc017403966b27394821f0f3).

Keep strict local signatures instead of copying classic's extensive `**kwargs` keyword registry. Extend existing validators compositionally. This audit did not run invalid periods through unchecked kernels, since reproducing another process crash is unnecessary to establish the missing validation coverage.

## F12 Honor parameters and distinguish outputs

**Dispatch:** [36413787](https://github.com/xgboosted/pandas-ta-classic/commit/36413787632016e4845f8bc753f7bb5eba308e69) and [62b228b7](https://github.com/xgboosted/pandas-ta-classic/commit/62b228b7e2508b7b911020858d4b7b076eb6178c) strengthen parameter forwarding. Local APO with `mamode="hma"` works natively but raises on its default TA-Lib path. PPO's native path silently treats every non-SMA mode as EMA, while the accelerated HMA call raises. Use the common MA dispatcher or reject unsupported choices consistently, and fall back natively when the selected backend cannot express an otherwise supported choice.

Many earlier parameter fixes already exist locally: scalar rescaling, ddof fallback, descending WMA, KAMA fast/slow fallback, ADX lensig fallback, and true-range drift fallback. Avoid redoing those.

**Names:** [15d135e0](https://github.com/xgboosted/pandas-ta-classic/commit/15d135e03eda79f2293c6d85b22d66399c6c6d7f) is worth adapting. Local Zscore calls with different `std` both produce `ZS_30`, and centered/causal DPO both produce `DPO_20`. Appending the second result overwrites the first; selecting both together can fail with duplicate names. Retain established default names, but encode relevant nondefault parameters or require explicit aliases. Check outer struct names as well as field names and generated study columns.

Squeeze already honors its momentum MA and `use_tr`; QStick already uses `ma`. However, local BBANDS has no `mamode`, so Squeeze's Bollinger calculation stays SMA even when its Keltner basis/momentum use another mode. Extending BBANDS and threading the same choice is a capability improvement, rather than an excuse to remove working local options.

EMA `adjust` is explicitly documented as unused locally and is ignored by both paths. Upstream supports it as a real option. Decide whether to implement or retire it; merely adding a TA-Lib fallback cannot fix an option the native kernel also ignores.

## F13 Make custom imports recoverable and atomic

Adopt the intent of [4fae9acc](https://github.com/xgboosted/pandas-ta-classic/commit/4fae9acc5431a742eff346ed7266ad0f37b43dad), [5f8fd881](https://github.com/xgboosted/pandas-ta-classic/commit/5f8fd8812b340b08a4f4a8953811e7188fafbee9), [62306f0c](https://github.com/xgboosted/pandas-ta-classic/commit/62306f0c6fa9796214165b84d9d2fe5a3062650e), and [d2bb62ef](https://github.com/xgboosted/pandas-ta-classic/commit/d2bb62ef3d45a054d081a1208c92a55a7763bff4).

Isolated subprocess probes confirm that local `import_dir` can overwrite `ti.sma` and its accessor. A later broken module raises `SystemExit(1)` and leaves an earlier module bound. This is relevant to notebooks and long-running processes even when all custom code is trusted.

Resolve files explicitly, reject existing library/accessor names, load into fresh module objects, validate the whole batch, then bind it. On failure, restore registry, module and accessor state and raise a specific import error. The guarantee covers loader-owned state, not arbitrary side effects executed by custom code.

Classic later removes `load_indicator_module` as dead code. It is still called locally; deleting it without replacing that call is incorrect.

## F14 Optional capabilities and compatibility decisions

| Upstream change | Recommendation for Polars-TI |
| --- | --- |
| KAMA hides its seed and supports drift greater than one. | Local native KAMA deliberately uses an SMA seed; classic/TA-Lib use the previous close. No local drift parameter exists. Hide an exposed initialization value if desired, but treat recurrence parity and adding drift as separate compatibility work. |
| Zscore adds `ddof`. | Useful optional capability. Keep the local population default and existing positional offset; add it by keyword. Local `cdl_z` already handles ddof and full-history causality correctly. The ledger includes the merge commit that fixes the positional ordering upstream. |
| Candle Inside changes ±1 to ±100; candle/flag outputs become float64. | Convention change, not a new pattern. Keep Polars nullable integer/bool output where useful; document any scaling migration. |
| Default arguments become `None`. | No need to reproduce this pandas API style. Preserve explicit local defaults and distinguish omitted values from invalid inputs where appropriate. |
| Nonpositive prices are masked across many APIs. | Do not port blanket positivity filtering. Signed prices, spreads and chained detrended inputs can be intentional. Establish domains per formula; a logarithm has a different domain from an additive indicator. McGinley behavior near zero deserves its own stability test. |
| Data fetching, constants, aliases and accessor properties are removed. | Mostly pandas-specific cleanup. Remove local functionality only when independently justified; existing supported aliases do not become bugs because classic removes them. |
| Python 3.15 and new dependency floors. | Optional follow-up. Preserve the current 3.12–3.14 contract and confirm compiled dependency/wheel support before expanding it. Do not copy all upstream latest-version floors. |
| New executor stages and custom-worker restrictions. | Local studies are already serial, ordered, and able to read earlier outputs. Thread/process scheduling is a separate architecture feature, not an indicator-correctness port. |

No new dependencies are needed for the confirmed formula regressions. The installed Python TA-Lib wrapper is **0.8.0**, linked to C TA-Lib **0.8.1**; it already exposes FOSC, DPO, NVI, PVI, PVT and SUPERTREND as additional oracles. Record both versions in test evidence, because wrapper and C-library version numbers are distinct.

For a later feature expansion outside this classic commit range, [C TA-Lib 0.8.3](https://github.com/TA-Lib/ta-lib/releases/tag/v0.8.3) adds native oracle/acceleration possibilities for several existing indicators and genuinely absent candidates such as FRAMA, DOSC, IBS, PSO, WaveTrend, Rogers–Satchell volatility and Swing/Accumulative Swing Index. Check Python-wrapper exposure and native fallback scope before selecting any. The release also changes entirely-flat RSI to 50; classic [6dac3bba](https://github.com/xgboosted/pandas-ta-classic/commit/6dac3bbafeffa0178ac599145aaca26d3783d80a) follows it. That convention needs a version-aware local decision, not a fixture update that conceals a change.

## F15 Improve the permanent review tests

The most valuable upstream testing additions are reusable contracts, not their pandas plumbing:

1. Compare **all output masks as well as values** against independent oracles; intersecting only finite rows hides premature, missing and all-null output.
2. Cover each registered indicator and meaningful option path with prefix padding, an interior gap, all-missing input, empty/short input, flat blocks, zero volume, tick prices, positive rescaling and justified price-shift invariants.
3. Assert offsets are one shift of the final result. If fill becomes a supported API, require it to change only undefined final cells, never intermediate seeds or observed values.
4. Test parameter effectiveness, strict invalid-option behavior and output-name uniqueness. Explicitly exempt parameters whose role is backend selection or output representation.
5. Run representative recursive kernels with JIT enabled and disabled, and test installed wheels. Local packaging already has regression coverage; zip-import support is optional.
6. Retain frozen fixtures, but add definition-level examples and independent C/source oracles. A fixture captured from the original pandas implementation can preserve its mistakes.

The local mypy configuration requests strict checking but suppresses errors throughout the runtime package. Upstream's removal of suppressions is a useful quality direction; replacing local public-interface annotations incrementally would make that gate informative. A passing suppressed gate does not establish runtime type safety.

## Changes already covered by local work

The [September review](2026-09-release-review.md) and current implementation already cover the important original prefix fixes, Wilder ADX-family initialization, Hilbert lookbacks, causal full-history candle normalization, required MAVP periods, `tal_ma`, `linear_regression`, `combination`/`multichoose`, and tsignals drift correction. TRIMA windows, WMA/FWMA direction, CKSP modes, several TA-Lib parameter overrides, short-window allocation guards and the wheel subpackage fix also exist locally.

Pandas DatetimeIndex mutation, accessor `attrs`, Copy-on-Write, duplicate label alignment, worker payloads, lazy namespace reconstruction and pandas-specific return-shape migrations do not have direct Polars patches. The ledger records those dispositions separately from applicable numerical changes.

## Suggested implementation order

First establish failing independent regressions for F01–F03, BOP and the three candle threshold cases, then repair them as one cohesive correctness changeset. Include versioned output documentation and inspect downstream feature consumers because several corrections alter ordinary values or timing.

Next settle the missing-bar and unknown-flag contracts and implement F04–F07 consistently, with native/TA-Lib differences explicitly documented. Follow with long-weight stability, strict validation, parameter names/dispatch, custom-import rollback and numeric promotion. Optional API additions and Python/dependency expansion can be selected independently.

The report, ledger and JSON evidence are the only new tracked-file candidates. Scratch source snapshots and probe scripts remain under `.tmp/upstream-2026-11-06/`; they are not permanent tests or changes to the package. Nothing has been committed or pushed.
