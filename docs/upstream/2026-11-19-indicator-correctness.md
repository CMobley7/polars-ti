# November 2026 indicator correctness and migration

The November 7 note records the earlier upstream audit and its compatibility
decisions. This pass corrects integer price arithmetic, observation flags,
parameter-dependent names and opt-in adjusted EMA. Historical parity fixtures
still describe the releases from which they were captured.
[November 7 confirmed fixes](2026-11-07-confirmed-fixes.md)

## Integer price arithmetic

The affected operations widen signed and unsigned 8–64-bit prices before
adding, subtracting, taking a magnitude or applying a small integer weight.
This includes expressions that mix signed and unsigned types and the integral
portion of mixed integer and floating formulas. Rolling extrema and price
ordering use the original integer values. Native Float32 and Float64 arithmetic
keeps its existing precision on floating inputs. Native MOM now returns a real
difference for any integer dtype. Other corrected outputs keep their established
real types. Supported native Decimal calls retain their existing arithmetic and
schema, including differences in the historical price averages' divisor types.

| Reproduced input and output | Previous | Corrected |
| --- | ---: | ---: |
| Int8 HL2 and MEDPRICE with high and low both 100 | −28 | 100 |
| Int8 HLC3 and TYPPRICE with all three prices 100 | 14.6667 | 100 |
| Int8 OHLC4, AVGPRICE and WCP with all prices 100 | −28 | 100 |
| UInt8 BOP with open/high 255 and low/close 0 | +1/255 | −1 |
| Int8 MOM(1) and SLOPE(1) when close goes from 127 to −128 | +1 | −255 |
| Int8 true range with high 127, low −128 and previous close in range | 1 | 255 |
| Int8 MARKETFI on the same range with unit volume | −1 | 255 |
| Mixed Int64/UInt64 HL2 with prices −2⁶³ and 2⁶³+1 | 0 | 0.5 |
| Mixed Int64/UInt64 HLC3 with close −1 added to those prices | −1/3 | 0 |
| UInt64 MOM on a one-unit decline above 2⁶³ | wrap or rounded zero | −1 |
| LazyBear Squeeze on Int8 high [63, 66, 67, 68], low [61, 60, 61, 62], close [62, 64, 66, 66], length 2 | 64.75 | 0.75 |

The direct scope is HL2, MEDPRICE, HLC3, TYPPRICE, OHLC4, AVGPRICE, MIDPOINT,
MIDPRICE and WCP. It also includes MOM, SLOPE, true range, BOP, MARKETFI,
high-minus-low KC and LazyBear's rolling midpoint. VFI and EMV use the
corrected native typical price and midpoint. AD, CMF, PDIST, ACCBANDS,
Vortex, RWI, RVGI, MASSI and CVI widen their relevant price terms before the
existing accumulation or smoothing. The expression helpers `non_zero_range`,
`high_low_range` and `real_body` widen their differences and keep the per-bar
epsilon for an exactly flat bar.

Native ATR, NATR, CHOP, Supertrend and KC inherit corrected true range directly
or through ATR. AO, EOM and Supertrend inherit the midpoint. TTM uses the
midpoint on its floating path and exact ordering on its integral path. CCI,
VWAP, KVO and Aberration inherit the typical price. BRAR and EOM also use the
corrected expression range helper, and native ADOSC inherits AD. On the
six-bar repeating audit corpus, native ATR(3) at index 3 changes from 86 to
116 and native VWAP at index 1 changes from −1/3 to 42⅓. Native Ichimoku's
MIDPRICE calls also inherit the correction. Its ITS at index 8 on the separate
high-positive Int8 corpus changes from −15.5 to 112.5 while its delayed close
keeps the source dtype. The midpoint MA in the dispatcher gives 122.5 in
place of −5.5 on the three-bar Int8 test.

The exact guarantee ends at 64-bit source prices. On the native route,
Int128 and UInt128 operands retain their original arithmetic and possible
overflow. For those types, MOM
still converts the result to its real output type after subtraction. Exact TTM
ordering covers only the supported 8–64-bit integer types. All-null columns
with no declared price dtype retain the Polars expression's historical Null
planning behavior. Use a concrete input dtype when the collected schema matters.

### TA-Lib paths and gaps

When TA-Lib is requested, the affected price operations with an eligible
Int64 or UInt64 term select their exact route from the declared source dtype,
even for small values. Polars usually infers Int64 for a Python integer
column. The corrected route returns the established accelerated Float64
output and preserves the backend's warmup and gaps. Small last-bit
differences can result from changing where rounding occurs. Narrower integer
and floating inputs use the corresponding normal C route when the function's
options permit it. WCP and MIDPRICE accept integer and Float32 inputs on that
route and declare Float64 for eager and lazy execution. Their C offset pads
with NaN, while their native offset pads with null.

Native true range requires a valid previous close. The accelerated route
still falls back to high minus low when the previous close is missing after
startup. The observation flags described below separately reject those rows.
The TA-Lib variants of AD and ACCBANDS keep their own accumulation, gap and
flat-price conventions when their price terms use exact arithmetic.

### Scope of the catalog check

A reproducible AllStudy comparison uses 300 rows of a repeated six-bar Int8
OHLC corpus with Int64 unit volume, then changes only OHLC to Float64. Each
configuration has the same 288 ordered indicator columns and 418 ordered
scalar/struct fields on both inputs. Seven indicators require other inputs or
specifications on this corpus. The table records the jointly finite residual
counts after the original November 19 pass. The comparison is specific to
this corpus and the indicated routing.

| Study routing | Previously differing outers including masks | Remaining finite outers / fields | Availability-only outers |
| --- | ---: | ---: | ---: |
| No TA-Lib installed | 85 | 37 / 48 | 2 |
| TA-Lib installed, default Study | 78 | 36 / 46 | 2 |
| TA-Lib installed, explicit `talib=True` | 42 | 25 / 35 | 2 |

CHOP and AlphaTrend inherit corrected ATR terms and still have discrepancies
from their independent rolling-extrema subtraction and RSI delta respectively.
CHOP and the TSV ratio have NaN-mask differences on 286 and 273 rows
respectively. The scalar/struct null bitmaps agree within each routing. The
delayed Ichimoku close, Donchian extrema, Drawdown, Thermo, SMC imbalance
fields, PVOL and TSV retain nine input-dependent schema pairs. HalfTrend's
numeric ATR fields now agree and its string direction field continues to
agree. Native OBV retains Int64 on the finite unit-volume corpus and
explicitly accelerated OBV returns Float64.

The same sweep reproduced independent differences in ZLMA, QStick, ROC and
ROCP and their callers, IMI, ER, WILLR, UO, PSL, Drawdown, Thermo, RSI and its
callers, PVR, OBV and its derived fields, EFI, increasing and decreasing,
inverse Fisher, RMI, TSI and SMI, SMC, Ulcer Index, VHF, and TSV. These have
separate formula, ordering, accumulation, or schema decisions. The legacy
Series range helper keeps its batch-wide epsilon rule. Native Doji, HA and
pivots already convert prices before their own arithmetic. Volume products
and sign-only updates are separate source leads where they lack a reproduced
case on the checked corpus.

### November 19 follow-up on ROC and its consumers

Native ROC and ROCP subtract eligible signed and unsigned 8- to 64-bit
prices in Int128 before converting the difference for division. ROC scales
the integer-price ratio after division. For example, UInt8 closes `[200, 100]`
give `[null, -50.0]` in `ROC_1` and `[null, -0.5]` in `ROCP_1`. Floating,
Decimal and excluded 128-bit inputs retain the historical native operators.

The accelerated routes also preserve one-unit changes in Int64 and UInt64
prices. They retain TA-Lib's warmup and zero-denominator conventions, and
ROC applies the historical `scalar / 100.0` rescale. Other accelerated
dtypes still use the installed TA-Lib calculation. A final offset pads
either return with Polars nulls.

PVT, KST and Coppock inherit the corrected rates. NVI now compares original
integer volumes on adjacent bars. Its eligible integer close factor divides
the current close by its lag directly. On Int64 closes `[2**62, 1]` and
falling volumes `[2, 1]`, this retains the factor and gives `1000 / 2**62`
in the second row. The checked CRSI discrepancy comes from its independent
calculation and remains in the catalog.

| Study routing | Finite outer / field residuals before | Finite outer / field residuals after |
| --- | ---: | ---: |
| No TA-Lib installed | 37 / 48 | 32 / 42 |
| TA-Lib installed, default Study | 36 / 46 | 32 / 42 |
| TA-Lib installed, explicit `talib=True` | 25 / 35 | 23 / 33 |

All configurations clear the `COPC_11_14_10` and `PVT` residuals. Both
default routes clear `ROC_10` and `ROCP_10`. The true-native route also
clears both fields of `KST_10_15_20_30_10_10_10_15_9`. NVI already agreed
on the unit-volume corpus. The same ordered 288 columns and 418 fields,
seven missing specifications, nine dtype pairs, and two NaN-mask-only
paths verify the scope of the comparison.

### November 19 follow-up on price movement and direction

IMI, ER and VHF retain exact integer movement through their window sums.
CHOP takes the logarithm after subtracting the original rolling extrema.
UI widens the peak drawdown on eligible integer inputs and keeps the
multiply, divide and square order, including underflow at tiny scales. At
finite scales with magnitude above 2⁴⁰⁰, it can normalize by a power of two
to recover an overflowing result while preserving finite results from the
ordinary order. The Everget variant keeps its extra division and its
backend's availability. Inverse Fisher centers the integer input before
division. Small finite remapped arguments use a stable transform, with the
historical exponential behavior at zero, large values and nonfinite values.

Increasing, decreasing, PSL and PVR compare original eligible integer
values. Strict percentage tests compare against the exact binary64 factor.
The run signals inherit those direction comparisons. For example, the move
from 127 to −128 on Int8 is a decrease, including when the underlying
fixed-width difference would appear positive.

QStick and ZLMA form exact terms from 8- through 32-bit integer prices for
all 17 registered moving averages. With eligible 64-bit prices, SMA,
MIDPOINT, EMA, WMA, SWMA and TRIMA also keep the terms through the reduction.
The wide EMA keeps an independent bounded rational register, so a rounded
public value cannot erase a later cancellation. The established backend
seeds, masks and period validation apply. Wide derived terms for DEMA,
FWMA, HMA, LINREG, PWMA, RMA, SINWMA, SSF, T3, TEMA and VIDYA remain on their
historical paths pending a review of those eleven modes.

| Study routing | Finite outer / field residuals after ROC | Finite outer / field residuals after movement |
| --- | ---: | ---: |
| No TA-Lib installed | 32 / 42 | 20 / 30 |
| TA-Lib installed, default Study | 32 / 42 | 20 / 30 |
| TA-Lib installed, explicit `talib=True` | 23 / 33 | 11 / 21 |

All routes clear the twelve scalar residuals for ZLMA, QStick, IMI, ER,
VHF, UI, both Inverse Fisher outputs, increasing, decreasing, PSL and PVR.
CHOP's 286-row NaN-mask disparity clears. The TSV ratio retains its
NaN-mask difference. The comparison retains the ordered outputs, nine
dtype pairs and seven missing specifications recorded above.

### November 19 follow-up on WILLR and UO

Williams %R keeps eligible integer price differences before division. For
example, a high of 2⁶²+5, a low of zero and a close one tick below the high
produce a nonzero result of −100/(2⁶²+5). The native path retains its IEEE
results on flat or nonfinite inputs and remains unbounded for malformed bars.
TA-Lib clips to [−100, 0] and treats a width at or below 10⁻¹⁴ times the sum
of the absolute extrema as flat. With a low of 2⁶³ and a close at that low,
an integer width of 184467 gives +0 in that route and a width of 184468
gives −100. An ordinary nonflat close at the high gives native +0 and
TA-Lib −0.

Ultimate Oscillator keeps the source of each current and lagged price term
through the buying-pressure and true-range calculations. Its native
lookbacks and weights retain their specified order. The default TA-Lib
route assigns weights 4, 2 and 1 from the shortest lookback to the longest
and starts after the longest lookback's complete lagged bars. In an active
TA-Lib window, a missing high or low can suppress that window's
contribution, and a missing close can leave its pressure unavailable. A
run in which both terms are zero resets each window as it fills. The
native and TA-Lib routes retain their own gap and warmup behavior.

On the original Polars 1.41.1 endpoint, a computed expression could declare
Decimal and collect as Float64. The mixed Decimal range overflow identified
in November was subsequently corrected for native WILLR. When the close has
Decimal dtype and the ordinary integer rolling extrema wrap on subtraction,
WILLR obtains the width from their signed Int128 difference. It applies the
original division and subtraction result types and then scales by 100. For
example, a high of 127 and low of −128 in Int8 give width 255. A Decimal
quotient keeps its native quantization on the supported runtime. An
already representable width uses the historical calculation.

| Study routing | Finite outer / field residuals after movement | Finite outer / field residuals after WILLR and UO |
| --- | ---: | ---: |
| No TA-Lib installed | 20 / 30 | 18 / 28 |
| TA-Lib installed, default Study | 20 / 30 | 18 / 28 |
| TA-Lib installed, explicit `talib=True` | 11 / 21 | 11 / 21 |

The default routes clear exactly `WILLR_14` and `UO_7_14_28`. The sole
TSV ratio NaN discrepancy, all nine dtype pairs, seven missing
specifications and the ordered 288 outputs and 418 fields still match the
reviewed inventory.

### November 19 follow-up on legacy RSI and momentum smoothers

Legacy RSI and RMI split eligible integer changes into signed lanes before
converting them for smoothing. On Int8 closes `[127, -128, 127, 126]`,
native `RSI_2` gives 0 on the first decline and `200 / 3` on the reversal.
For RMI with finite positive smoothed gains and losses, the gain share
retains small results such as `100 / 2**63` for a two-bar SMA on
`[2**63 - 1, 0, 1]`.

Native RMI with `mamode="midpoint"` retains the historical final subtraction
to preserve the Float32 standalone result and the Float64 grouped or
shifted result. A two-bar native MIDPOINT on `[2**63 - 1, 0, 1]` therefore
still returns +0 where the mathematical gain share is `100 / 2**63`.
Accelerated MIDPOINT at length 2 retains that positive result. Both
MIDPOINT paths use widened integer changes.

The compiled RSI route on Int64 and UInt64 seeds from a full window of
exact changes. It honors TA-Lib's unstable period, missing-input behavior,
period validation and `scalar / 100` rescale. The native legacy RSI fills
unavailable changes with zero in both lanes. QQE's native RSI stage uses a
NaN gain and zero loss after an unavailable adjacent pair, as in its
historical Float64 ingestion. StochRSI uses its own native seed and
preserves a score of 100 when native average loss is zero. On integer prices,
an observed zero move retains the native RSI score while both decayed states
stay positive. A zero RSI range leaves the stochastic result undefined.

TSI and SMI use exact signed and absolute changes for the first EMA's SMA
seed. With closes `[0, 2**63 - 1, 1]`, and slow, fast and signal periods
2, 1 and 1, the first TSI is `100 / (2 * 2**63 - 3)`. The subsequent
EMA steps and signal use the selected real-valued smoothers. Finite
integer RSI, RMI, TSI and SMI ratios retain representable results at
binary64 scaling boundaries.

CRSI compares eligible integer prices directly for its −1, 0 or +1 streak
and ranks their exact fractional returns. Ties count as equal and missing
historical slots remain in the lookback denominator. A previous price of
zero raises before rank output, even when the current price is missing.
AlphaTrend's RSI-source branch and QQE inherit the corrected integer
direction while retaining their band and lag calculations.

| Study routing | Finite outer / field residuals after WILLR and UO | Finite outer / field residuals after RSI and momentum |
| --- | ---: | ---: |
| No TA-Lib installed | 18 / 28 | 11 / 18 |
| TA-Lib installed, default Study | 18 / 28 | 11 / 18 |
| TA-Lib installed, explicit `talib=True` | 11 / 21 | 6 / 13 |

All configurations clear both AlphaTrend fields, RMI, both TSI fields and
all three SMI fields. The default routes also clear RSI and CRSI. The
ordered output names, nine dtype pairs and sole TSV ratio NaN disparity
still apply to this corpus.

### Integer volume accumulators and products

OBV compares supported integer closes before conversion and accumulates
integral volume without fixed-width wrap. Native OBV still starts at zero
after its first jointly finite observation. Its public result and AOBV's
rolling minimum and maximum are Int64 for 8-bit, 16-bit and signed 32-bit
volumes on the tested UInt32-index builds, and Int128 for UInt32 and 64-bit
volumes. The C route starts at the first eligible volume and retains Float64
publication, C ordered comparisons and its existing missing-data rules. AOBV
uses the unrounded levels for its eligible moving averages. On closes
`[0, 1, 0]` and volumes `[0, 2**62, 2**63-1]`, the final SMA(2) and SMA(3)
are `0.5` and `1/3` on either backend.

EFI retains exact integer price changes and volume products through its
scoped averages, including the EMA seed and later updates.

**WB_TSV bounded integer fix.** Named integer columns and aliases of
column references use exact differences, products and window sums for
eligible SMA and MIDPOINT calls, including when either operand is a
group key. The price widens before both lagged differences. The raw field
keeps its historical dtype and an admitted real-C MIDPOINT receives the
completed integer sum as an exact Float64. On Int8 closes
`[127, -128, 127]` and Int8 volumes `[10, 8, 9]`, window 1 gives
`[null, -2040, 2295]` and period 2 gives a final signal of `127.5`
and ratio of `18.0` with either mode.

The bounds use the declared signed or unsigned 8-, 16-, 32- or 64-bit
operand ranges. The mode must be a built-in string selecting SMA or
MIDPOINT case-insensitively. Length `L` and signal period `S` must be
built-in integers in `[1, 100000]`, with a built-in integer drift in the
signed 32-bit range. Let `P` be the declared price span times the maximum
absolute declared volume, and `T = L × P`. The historical raw dtype
must be Int32 or Int64. The bounds are `T ≤ max(raw dtype)`,
`(L + 1) × P ≤ 2⁶³ − 1`, and `(S + 1) × T ≤ 2⁵³` for SMA or
`2 × T ≤ 2⁵³` for MIDPOINT. Int16/Int16 at `L = 18, S = 10`
qualifies. For UInt16/Int8 with `S = 2`, `L = 256` fits the Int32 raw
type and `L = 257` exceeds it.

Polars can render a different expression or failed plan for a missing
column, Object price, Binary volume, or unsupported String arithmetic.
The exception type, first failure phase, missing name or failing
operation and ordered operand types, and caller exception precedence
are preserved.

**December 2 release performance decision.** The release accepts the cost of
bounded integer correctness on both backends. In the primary benchmark,
native MIDPOINT on 100,000 Int16 rows exceeded the latency budget with
named and aliased inputs on Polars 2.1.0 and 2.2.0. On a quiet host with
Polars 2.2.0 and its default 24-thread pool, the named call rose from
44 ms to 55 ms. Reducing the native MIDPOINT overhead remains a follow-up.

With TA-Lib, all 12 scored MIDPOINT workloads met their budgets. On
100,000 rows in 1,000 groups, median end-to-end latency fell from
7.4–8.1 seconds to 113–159 ms across the two Polars versions and process
sets. Grouped SMA met its budget on both backends. The four 100,000-row
TA-Lib SMA comparisons with named and aliased inputs were inconclusive
against their budgets. One native SMA comparison was also inconclusive
(Polars 2.1.0, 100,000 rows, aliased inputs).

**Open bug — WB_TSV overflow and cancellation outside those bounds.**
Calls with an inline operand, including an aliased inline expression,
and calls with other modes, option types, or declarations retain
historical arithmetic. Int16 price with UInt16 volume exceeds the Int32
bound at length 1. All 64-bit operand declarations exceed one or more
bounds, including Int64 volume in the integer Study fixture. For Int64
closes `[0, 1, 0]` and volumes `[0, 2**62, 2**62 - 1]`, window 1
gives exact raw terms, and the final SMA(2) is `0.0` against the exact
`0.5` on both backends. MIDPOINT(2) already returns `0.5` on both.
A UInt64 price at its upper rail still encounters the existing strict
UInt64-to-Int64 conversion error. In the Int8 rail example, passing
`pl.col("close").shift(0)` inline or adding a typed Int8 zero to the
inline volume still yields `[null, 8, -9]`.

Stage row-aligned operands in `with_columns` before passing them by
name. For the narrow types above, this example computes the lag and
the indicator within each symbol group, in the existing row order.

```python
prepared = prices.with_columns(
    pl.col("close").shift(1).over("symbol").alias("lagged_close"),
)
fields = ti.wb_tsv("lagged_close", "volume", length=18, signal=10)
result = prepared.with_columns(field.over("symbol") for field in fields)
```

A global scalar aggregation broadcasts one value in `with_columns`.
Use the intended group for a statistic that repeats within each group.
If the calculation requires one row per group, construct that frame first.

PVOL selects a schema-wide product type from both declared operand ranges and
the signed option. Int8 closes and volumes can yield Int16 products. An
unsigned UInt64-by-UInt64 product uses UInt128. A bidirectionally signed
product of those same domains publishes Float64 after exact magnitude and
direction are known. Eligible integer closes paired with real volume retain
their exact movement or direction up to the existing real arithmetic
boundary. An original Int128, UInt128, Decimal or untyped Null operand keeps
the existing route. To feed a migrated Int128 or UInt128 column to a NumPy
consumer, check the required value bounds before explicitly casting it.

SMA, MIDPOINT, EMA, WMA, TRIMA and SWMA use exact integer source reductions
before Float64 publication. EMA retains additional state precision between
publications. DEMA, FWMA, HMA, LINREG, PWMA, RMA, SINWMA, SSF, T3, TEMA and
VIDYA consume corrected integer observations when the full derived range fits
exactly in Float64. Above that bound, they retain their historical upstream
calculation and moving average. AOBV still publishes the corrected levels
and extrema while grading its flags against the returned averages.

| Study routing | Finite outer / field residuals after RSI and momentum | Finite outer / field residuals after the four volume fixes |
| --- | --- | --- |
| TA-Lib absent | 11 / 18 | 5 / 12 |
| TA-Lib installed, default audit request | 11 / 18 | 5 / 12 |
| TA-Lib installed, explicit `talib=True` | 6 / 13 | 5 / 12 |

All routes clear 287 formerly differing rows in `EFI_13`. The native OBV
route also clears 299 rows each in `OBV`, `OBV_min_2` and `OBV_max_2`,
297 in `OBVe_4` and 289 in `OBVe_12`. The 12 remaining finite leaves
include 282 differing rows in raw `TSV_18_10` and 273 in signal
`TSVs_18_10`, plus DRAWDOWN, SMC and THERMO. The sole NaN-mask
difference is `TSVr_18_10` with 273 promoted-only rows. True-null and
infinity masks match on both sides.

The nine heterogeneous dtype pairs remain confined to the established
leaves. Integer-close PVOL now uses Int128. Raw TSV retains Int64 on the
integer side, and both fields use Float64 on the promoted side. Native OBV
and its extrema use Int128 on both Study frames. Actual C OBV and its
extrema use Float64 on both.

### Native AOBV RMA price direction

Native AOBV with `mamode="rma"` uses a signed Int128 difference for its
private direction stream when the original closes and volumes are supported
integers. The difference preserves the order of adjacent 8–64-bit closes.
With Int64 closes `[-2**63, 0, 0, 0]` and volumes `[0, 1, 1, 1]`, the native
levels are `[0, 1, 1, 1]`. With periods 2 and 3 and a run length of 2, both
averages follow their positive first-observation RMA recurrence, and LR is
`[0, 0, 1, 1]`. On the signed full-range fall, SR is `[0, 0, 1, 1]`.
Adjacent UInt64 closes at and above `2**63` also collect across the tested
Polars engines. This path includes requests for TA-Lib when the binding is absent.

- **Unsigned private volume.** For UInt32 or UInt64 volumes `[9, 7, 9, 3]`
  and signed closes `[0, 1, 0, -1]`, public OBV is `[0, 7, -2, -5]`.
  The private product coerces the falling sign to null, including on a
  falling bar with zero volume. The private levels are `[0, 7, null, null]`,
  so both averages carry their previous state and the final SR is zero.
- **Signed private accumulation.** Closes `[0, 1, 2, 1, 0]` with Int64 volume
  `[1, 2**63-1, 2**63-1, 2**63-1, 2**63-1]` wrap the private cumulative
  input despite exact price direction. The final LR/SR pair is `(1, 0)`.
  The same binary64 recurrence on the exact public levels yields `(0, 1)`.
  The unsigned product gap and signed accumulation wrap require a separate
  volume-arithmetic change with its own availability and range checks.
- **C private price conversion.** With TA-Lib 0.8.0 linked to C 0.8.1,
  Int64 closes `[2**63-3, 2**63-2, 2**63-1, 2**63-2]` and volumes
  `[0, 7, 9, 3]` publish Float64 OBV `[0, 7, 16, 13]`. In the private
  wide-volume fallback, those prices round to the same double. Direct
  C OBV supplies four zeros to both RMAs, and both flags stay zero.
- **Binary64 recurrence.** For `N = 2**62`, closes `[0, 1, 0]` and volumes
  `[0, N, 3*N//2-1]` give exact levels `[0, N, 1-N//2]`. The final exact
  rational RMA(2) is `1/2`. Converting the final level to binary64 loses
  the unit, so the published RMA(2) and its run-length comparison tie at
  zero. The existing binary64 seed and recurrence govern the flags.

### Drawdown, SMC and THERMO

DRAWDOWN subtracts the original closing price from its running peak in a
wider signed type. The `DD` field now uses the unsigned partner of the
closing price's integer width. Int8 closes `[127, -128, null, 126]` give
`[0, 255, null, 1]`. The real percentage and logarithm retain a one-unit
drawdown above `2**53`. Zero peaks and nonpositive logarithm inputs keep
their previous IEEE outcomes.

THERMO calculates each integer price's absolute move before comparing the
high and low legs. Its raw field uses the unsigned partner of the wider of
the two original integer types. Its MA keeps the selected backend's output
type, and each flag keeps its Int64 or Boolean option. A missing high leg
still leaves the raw value missing. A missing low leg can leave a usable
high result.

SMC publishes exact signed `SMCbi` and `SMCti` values in the smallest
signed type that fits the declared high/low interval. An Int8 pair uses
Int16, and a wide signed/unsigned pair can require Int128. Both percentages
remain real. Imbalance flags compare the exact amount with the threshold,
including cases where the percentage rounds to `1.0`. SMC keeps its
established offset and fill order. Its high-volatility input keeps the
binary64 epsilon increment that actually survives for each integer range.
SMC evaluates expression-valued volatility multipliers in the caller's
query, including column, aggregate, and literal expressions. These use the
existing real comparison with the published moving average. Finite scalar
multipliers on the retained path use their exact numeric ratio.

On wide eligible inputs, SMA, MIDPOINT, WMA, SWMA and TRIMA use exact
ready-window values for publication and comparisons. EMA retains a bounded
state and checks the sign before grading a strict threshold. It reuses the
certified sign across constant runs and can replay a finite prefix for a
crafted near-tie. Native and C startup, gaps and availability still follow
the selected average. DEMA, FWMA, HMA, PWMA, RMA, SINWMA, SSF, T3, TEMA
and VIDYA use corrected observations at their existing real boundary.
Sub-ULP threshold distinctions on these ten optional modes remain open.
Each retained MA computes its state once per aligned input, then uses it
for both the real publication and any strict flags. Polars declarations
that remain unresolved until data collection use the historical expression.
An extracted field with a resolved integer type is eligible even if a
sibling field's declaration is unresolved.

Across the locked and floor Polars installations and all six Study routes,
the ten remaining DRAWDOWN, SMC and THERMO finite discrepancies are cleared.
The two remaining finite fields are `TSV_18_10` (282 rows) and `TSVs_18_10`
(273 rows). `TSVr_18_10` remains the only NaN-mask difference, with 273
promoted-only NaNs at the same positions as the parent. True-null and
signed-infinity masks agree. The nine dtype pairs include the four new
published types `DD` and `thermo` as UInt8 and `SMCbi` and `SMCti` as Int16
on the Int8 corpus. The other five dtype pairs, all 288 added columns and
418 comparable fields remain as audited. This catalog result covers the
tested integer corpus. Original Int128/UInt128 operands retain their
existing behavior, and the verified mixed-Decimal range overflow discussed
above is still open.

## Nullable observations

TTM Trend returns an Int32 scalar. A complete current-inclusive high/low
window and a finite current close produce +1 strictly above the average or
−1 on equality or below. Warmup, unavailable observations and shifted
padding are null. A missing earlier close does not interrupt the high/low
window. Previously unavailable bars could report −1 in TTM or NO in Squeeze.
With length 2, the example
`high=[10,10,14,14,14,NaN,14,14]`,
`low=[10,10,14,14,14,14,14,14]`,
`close=[10,10,11,NaN,null,18,18,18]` yields
`[null,-1,-1,null,null,null,null,1]`.

Squeeze and Squeeze Pro flags have nullable Int64 output when `asint=True`
and nullable Boolean output otherwise. A flag becomes available after the
required close and range seed windows and is known only on a valid current
bar with finite bounds. With true range it also requires the previous close.
Squeeze Pro grades each ON flag against its corresponding channel. OFF and NO
use the wide channel. Equality and straddling count as NO on a known row.
The outer names and ordered fields remain stable. Momentum is Float64 with
NaN warmup and NaN offset padding. It can be unavailable on a known flag row.

The masks below use twelve bars with high 11, low 9 and close 10 and BB and KC
lengths 3. Each 1 represents an observed ON row and each 0 represents null.
A gap can leave a C band unavailable for the rest of the input. For a seeded
native EMA, a carried finite band can classify as soon as the current bar
meets the observation rules.

| Range and missing input | Native SMA | Native EMA | TA-Lib installed |
| --- | --- | --- | --- |
| High/low, clean | 001111111111 | 001111111111 | 001111111111 |
| True range, clean | 000111111111 | 000111111111 | 000111111111 |
| Either range, high missing at 2 | 000001111111 | 000001111111 | 000000000000 |
| High/low, high missing at 7 | 001111100011 | 001111101111 | 001111100000 |
| True range, high missing at 7 | 000111100011 | 000111101111 | 000111100000 |
| Either range, high missing at 2 and 7 | 000001100011 | 000001101111 | 000000000000 |
| True range, close missing at 7 | 000111100001 | 000111100011 | 000111100000 |

## Parameter-dependent names

| Configuration | Previous name | Current name |
| --- | --- | --- |
| Z-score length 30, std=1 | `ZS_30` | `ZS_30` |
| Z-score std=2 or 2.0 | `ZS_30` | `ZS_30_std2` |
| Z-score std=2.0000001 or 2.0000002 | `ZS_30` | `ZS_30_std2.0000001` or `ZS_30_std2.0000002` |
| Default centered DPO length 20 | `DPO_20` | `DPO_20` |
| DPO with `centered=False` or `lookahead=False` | `DPO_20` | `DPO_20_centered0` |
| Recursive EMA length 10, either seed | `EMA_10` | `EMA_10` |
| Adjusted EMA length 10, SMA seed | `EMA_10` | `EMA_10_adjust1` |
| Adjusted EMA length 10, first-price seed | `EMA_10` | `EMA_10_adjust1_presma0` |

Z-score uses shortest round-trip float text so distinct accepted binary64
multipliers retain their distinct names. pandas-ta-classic's six-digit
formatter can assign both nearby multipliers `ZS_30_std2`. Its DPO token for
causal output agrees with the local name. Centered and causal DPO can coexist
in the same select or study. To keep one legacy causal name, use
`ti.dpo("close", lookahead=False).alias("DPO_20")` or pass
`col_names="DPO_20"` to the DataFrame accessor or Study entry. Recursive EMA
keeps the existing name for both seed settings.

## Adjusted EMA

`ema(..., adjust=True)` now normalizes geometric weights on a Float64 series
of finite observations. It uses Polars for either TA-Lib request. With
`presma=False` the first finite price is the first observation. With
`presma=True` the first full consecutive window forms one SMA observation,
and earlier prices are withheld. With length 3, `[1,2,4,8]` gives
`[1,5/3,3,17/3]` for the first-price seed or
`[NaN,NaN,7/3,55/9]` for the SMA seed. Previously the flag produced the
recursive result. At length one, every finite row returns its price exactly.

Ordinary adjusted EMA uses Polars weighting. Exceptional magnitudes and
cancellation can trigger a bounded replay from the seed, preserving earlier
outputs. A complete SMA seed retains the mean of the actual binary64 prices
for that replay, including residual values below the rounded seed.

Null, NaN and either infinity count as missing. After the seed, a missing bar
carries the last computed EMA and contributes no weight. Inserting a gap
between 4 and 8 in the example leaves the final value unchanged and repeats
the value at 4 on the gap. A series too short for an SMA seed, or with no
complete seed window, yields NaN in all numeric cells. An offset adds null
padding after the calculation. pandas-ta-classic uses absolute row positions
with pandas EWM, masks missing outputs, and allows missing values inside its
first SMA seed. Its gap-free weighting agrees with the local formula.
[Pinned classic EMA source](https://github.com/xgboosted/pandas-ta-classic/blob/ee71ae7b044d54ef0e628d82192dfd3c00e4ccc3/pandas_ta_classic/overlap/ema.py)


### November 22, 2026 — Wide integer LINREG thresholds

For THERMO long and short and SMC high volatility, an exact scalar ratio
compares the final integer observation against the least-squares endpoint.
This applies to complete windows of length at least two when high and low
are declared 8–64-bit integers and at least one is Int64 or UInt64. The
selected native or TA-Lib average still determines availability. THERMO
publishes that average with its original Float64 values and missing masks.
SMC incorporates the four integer ranges that retain its binary64 epsilon.

For example, with length 3 and factor 1, the last observation in
`[2**62, 2**62, 2**62 + 1]` exceeds the fitted endpoint by `1/6`. SMC
high volatility and THERMO short report true even though the genuine
average rounds to the same Float64 value as the observation. A falling
pulse yields the corresponding THERMO long signal. Expression-valued SMC
factors and narrow-price LINREG still compare with the real average.

### November 25, 2026 — Native integer RMI with MIDPOINT

For native MIDPOINT with a supported period above one and evaluated
8–64-bit signed or unsigned integer prices, RMI uses exact lagged
differences to score complete mixed-direction windows. The effective scale
keeps the exact value of a built-in Python `int` or `bool`. It uses the
binary64 value of a built-in Python `float`, NumPy `float64`, or
`Fraction` scale. The score is the effective scale times the largest
gain divided by the sum of the largest gain and largest loss magnitude,
rounded once to binary64. The correction requires a finite, nonzero
effective scale. Other accepted scalar types keep the historical
calculation.

For Int64 prices `[2**63 - 1, 0, 1]`, period 2, momentum 1 and scale 100,
native RMI now returns two nulls followed by `0x1.9000000000000p-57`.
Cancellation previously yielded zero. A period object accepted only
through a custom `__index__` continues through the historical calculation.
