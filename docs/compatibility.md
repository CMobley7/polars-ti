# Supported versions

| Component | Supported range | Reproducible development version |
| :--- | :--- | :--- |
| Python | 3.12, 3.13, 3.14 | 3.14.7 in `.python-version` |
| Polars | >=2.1.0,<3 | 2.2.0 in `uv.lock` |
| NumPy | 2.5.5 | 2.5.5 |
| Numba | 0.68.1 | 0.68.1 |
| SciPy | 1.18.1 | 1.18.1 |
| TA-Lib (optional) | 0.8.4 | Python module 0.8.4, C 0.8.4 in the tested Linux wheels |

Upgrading the development environment does not require users to adopt its exact
Python or Polars version. `pyproject.toml` declares the supported range;
`uv.lock` records exact versions for reproducible development. Use
`uv sync --locked` to reproduce the lock. The default interpreter is 3.14.7;
select another supported minor with `uv sync --python 3.12 --locked` and use
the same `--python` selection on later uv commands.

## Why Python 3.12–3.14?

The current NumPy and SciPy releases require Python 3.12 or later, and the
selected numerical stack supports Python 3.14. Keeping Python 3.11 would require
older dependency versions and another validated configuration. Python 3.15 is
outside this tested range and is excluded in the package metadata.
See the [NumPy release metadata](https://pypi.org/pypi/numpy/2.5.5/json),
[SciPy release notes](https://docs.scipy.org/doc/scipy/release/1.18.0-notes.html),
and [Numba support table](https://numba.readthedocs.io/en/stable/user/installing.html#version-support-information).

## Why Polars 2.1.0 and later 2.x releases?

The native Williams %R correction relies on the tested Polars 2.x expression
behavior for Decimal division and its result dtype. Earlier 1.x engines differ
on computed Decimal expressions. Polars 1.44.2 passed the focused WILLR
arithmetic checks, but full native AOBV on a reduced UInt128 volume can panic
in its single-worker streaming engine. Polars 2.0.0 can panic on grouped
Unknown expressions in the auto and streaming engines even in a plain
Polars query. The minimum supported release is 2.1.0.

Applications using Polars 1.x must upgrade Polars to adopt this Polars-TI
release. They can keep their previous Polars-TI release and lock to continue
using Polars 1.x. The examples below retain the historical endpoint versions
where their behavior helps explain a migration.

CI tests Polars 2.1.0 and 2.2.0 on Python 3.12, 3.13 and 3.14, each
with TA-Lib installed and absent. The 12 combinations check the imported
Polars runtime and TA-Lib binding state. Locked full extras run on each Python.

## Polars 2.2 query behavior

Native AOBV RMA treats a falling price as a gap in its private UInt32 or
UInt64 accumulation, including a fall with zero volume. With prices
`[0, 1, 0, -1]` and UInt32 volumes `[9, 7, 9, 3]`, the public OBV
levels are `[0, 7, -2, -5]` and the period-two RMA is
`[0.0, 3.5, 3.5, 3.5]`. Untyped literals `2**63` and `2**64 - 1`
resolve to UInt64 and collect with the same results as explicitly typed
literals on both endpoints. For UInt128 volume, native OBV and AOBV retain
the historical unsigned falling gap. Native BOP with a narrow integer body,
integer scale and Float32 range retains one final rounding to Float32.

Polars 2.2.0 plans a declared Null divided by a numeric literal with a
concrete floating dtype. The resulting AOBV raw and extrema, EFI, HLC3,
ROCP, and grouped SMC/THERMO fields follow their respective expression
types. Computed-Null SMA BBANDS collects with the typed reference's values
and masks in the auto and streaming engines. The Unknown/Int16 BBANDS
boundary below still applies.

On the six-row mixed-width THERMO fixture below, untyped Unknown-high
with Int8 low collects on 2.2.0 with 3, 4, 8 and 24 workers. Raw THERMO
is Int16 and the full struct matches in-memory. With 1 or 2 workers the
same upstream partition mismatch persists. Unknown-low collects as Int8
on 2.2.0 in the tested auto and streaming pools, including the two-worker
case that previously panicked. Values, masks, offsets and flags agree with
the independent movement and in-memory reference on this fixture.

## Polars 2.1 query behavior

Native AOBV with Int8 close and a UInt128 volume reduced by `first()`
plans and returns UInt128 for raw OBV and its rolling extrema. For close
`[1, 2, 1, 3, None, 2]` and a reduced volume `V = 2**80 + 1`, raw OBV
is `[0, V, None, 2*V, 2*V, 2*V]`. The corrected carrier retains four
values that were null in the Int64 raw projection on Polars 1.44.2's
in-memory engine. The negative unsigned contribution retains its null at
row 2, and accumulation resumes in the next row.

On Polars 2.1.0, native AOBV can collect the one-observation query
`pl.lit(1)` with `pl.col("volume").first() / 2.0` on a declared Null
volume column. The same repair applies to a direct `first`, `last`,
`min`, or `max` reduction followed by division by an adaptive scalar
numeric literal, including a signed quotient or the corresponding positional
column. The raw and extrema leaves plan as Int32 and materialize as Float64.
For EMA periods 2 and 3, the full row at offset zero has three nulls, two
NaNs, and two zero flags. A valid nonzero shift of that one observation
produces seven true nulls. On 1.41.1 the untyped raw and extrema materialize
as Int32. On 2.1.0 with a UInt128 volume, native MIDPOINT still uses a signed
Int128 input for its averages. Raw and extrema preserve their UInt128 values.

Grouped AOBV retains Polars-specific restrictions. The scalar Null-volume
query can fail to form a grouped list from its planned Int32 and physical
Float64 output. Default or explicit streaming `.over("g", mapping_strategy="join")`
or `"explode"` can also fail on 2.1.0 where 1.44.2 streaming worked. Casting
the source volume to Float64 before the reduction can make the raw and
extrema projections collect. Use `group_by("g").agg(...)` for one result per
group. A full EMA window can impose a separate group-length constraint
even with typed volume. In some isolated flat cases, selecting an original
row column alongside the result and dropping it after collection recovers
the historical broadcast length. Cast before arithmetic or reduction when
the caller's expression itself cannot collect on 2.1.0. An in-memory query
also preserves certain historical paths, including the recorded projected
Null carrier cases.

On Polars 2.1.0, native MIDPOINT builds the two run flags from one
difference per emitted moving average when `run_length` is a plain
Python integer. This reduces repeated dtype resolution when collecting
all seven fields. A caller's `pipe_with_dtype` resolver must be
side-effect-free. The number of repeated calls on the same resolved
expression and dtype can vary when Polars plans or collects a projection.

Opaque UInt128 volume expressions implemented with `map_batches` can
cause Polars to report
`POLARS_MAX_BLOCKING_THREAD_COUNT reached (512)` during default or explicit
streaming collection of full native MIDPOINT AOBV. The bounded controls
completed with the expected results. Those observations do not establish
deadlock freedom for arbitrary UDF graphs. In the recorded cases,
collecting in-memory, materializing the volume first, or selecting raw
OBV alone avoided the warning.

EFI retains the historical non-exact moving-average input for a UInt64
close and supported integer volume. Prices above Int64's maximum are
treated as missing before forming the price difference. The default,
streaming, and in-memory routes on 2.1.0 retain the old default values and
missing-value patterns for these inputs.

Polars 2.1.0 default and streaming collection can change values after an
extreme Float64 transient in native UO, including nullable Int128/UInt128
inputs that use its floating path. On UO's recorded queries, explicit
in-memory collection reproduces the historical floating results, including
their rounding error. CHOP, VORTEX, and TTM_TREND now use compensated
rolling-window summation (`rolling_window_sum`) with true division for
floating TTM_TREND means, eliminating expired-spike carry-over and agreeing
across `auto`, `streaming`, and `in-memory` on both Polars 2.1.0 and 2.2.0.

Native BBANDS with `talib=False` forwards `talib=False` to its inner SMA
centre on nullable 128-bit prices while keeping default `talib=True` on its
existing center route; it retains the endpoint's rolling standard deviation. On
the tested extreme
unsigned input, 1.41.1 publishes a true-null percent-band span where
1.44.2 and 2.1.0 publish values. Squeeze and Squeeze Pro can also change
their band-containment flags on the same input. That difference already
exists between 1.41.1 and 1.44.2 and remains under in-memory collection on
2.1.0. The previous Polars-TI release and its Polars 1.41.1 environment reproduce that result.

On Polars 2.1.0, native SMA BBANDS with a computed Null price such as
`pl.col("price") / 2.0` can raise a Float64/Null schema error on auto or
streaming. A declared Unknown price that produces Int16, Float32, or
UInt64 can fail at the same rolling boundary. Selecting the bare input
succeeds. On the computed-Null and Unknown/Int16 fixtures, Polars 1.41.1
and 1.44.2 collect on all three engines. The 2.1.0 in-memory engine
reproduces all five historical fields, including their types and masks.
For streaming, cast the Null column to Float64 before dividing. For
Unknown, declare the physical input type before calling BBANDS or
materialize the producer in-memory first. Direct Null is a working
control. Preserve the producer's precision when casting. On the tested
Float32 input, casting to Float64 changes the final lower band from
`-0.03999984264373779` to `-0.040000081062316895`.

Flat native SMC and THERMO can fail on Polars 2.1.0 auto and streaming
when passed `pl.col("high").first()` on a declared Unknown column that
produces Int16. The bare reduction, the full structs, the SMC percentage
and raw THERMO all report `failed to materialize unknown type` on
the recorded mixed-width fixture. The 1.41.1 and 1.44.2 default engines
collect it, and explicit streaming already fails on those versions.
On 2.1.0 use `engine="in-memory"` for the historical output, or cast
before reducing, as in `pl.col("high").cast(pl.Int16).first()`. Casting
after reducing still fails on auto and streaming. Declaring the type
first or materializing in-memory before reducing preserves the tested
values, masks and SMC percentage. The typed alternatives publish
`SMCbi` and `SMCti` as Int32 instead of Int16 and raw `thermo` as
UInt16 instead of Int16.

Flat native THERMO can encounter a partition-dependent schema panic when
an unreduced Unknown column that produces Int16 is paired with an Int8
column. On the six-row fixture, the 2.1.0 auto and streaming engines
report an Int8/Int16 mismatch with one or two workers. With 3, 4, 8 or 24
workers, they collect with Int16 raw `thermo` in both operand orders and
retain the tested values, null masks and other struct field types. These
observations cover `length=2`, offsets 0 and ±1, the raw field and the full
struct. The raw field plans as Unknown. Explicit streaming on the tested
1.x releases also panics on this fixture.

On 2.1.0, collect this THERMO query with `engine="in-memory"` for the
1.44.2 default values, masks and physical types. Unknown-high produces
Int16 and Unknown-low produces Int8. On 1.41.1, both orders produce
Int16 with the default and in-memory engines.

Native HLC3 on small mixed-dtype frames can differ by one ULP between
in-memory and streaming collection. On one signed Float32 fixture,
eager and in-memory give `85.66667175292969`, while streaming with
one-row partitions gives `85.66666412353516`. Explicit streaming already
shows this rounding on the tested 1.x releases. The 2.1.0 default engine
can expose it as well. Use `engine="in-memory"` to reproduce eager and
the tested 1.x default rounding on these fixtures.

Legacy KAMA restores nullable and empty Int128 and UInt128 conversions
in both the TA-Lib and native callbacks. With `gap_policy="restart"`,
those input shapes can still raise `InvalidOperationError` on Polars 2.1.0
because it cannot convert 128-bit integers directly to NumPy. For a
floating-point restart input, cast close to Float64 in the calling
expression.

## Optional dependencies

The optional extra installs TA-Lib 0.8.4. On the CPython 3.12–3.14 manylinux x86-64 wheels, the module reports 0.8.4 and the extension statically links C 0.8.4. PyPI publishes wheels and a source distribution for this release; the source distribution is not tested here.

Moving from TA-Lib 0.8.3.post1 to 0.8.4 changes these results of the existing routes. In the comparison of all other indicators every value and missing row was identical.

- `cci` moves in its last digits: by less than 1e-6 in the tested data, most on high prices with small moves and after an extreme bar.
- `uo` no longer loses its value after a bar about 1e12 times larger than its neighbours.
- `bbands`, `stoch`, `stochf`, `apo` and `ppo` reject periods above 10,000 with `TA_BAD_PARAM`. The native route still accepts them.
- `cdl_ladderbottom`, `cdl_identical3crows`, `cdl_gapsidesidewhite` and `cdl_mathold` no longer report a pattern when a single price of one of its candles is missing. Complete candles and candles without any price give the same result as before.

Accelerated RSI now publishes 50 on a flat price run after warm-up. It also publishes 50 after an interior gap poisons the legacy C recurrence. A strategy that entered below 30 can therefore lose an entry it previously took. QQE and StochRSI consume the new RSI values. The optional Wilder mode and native RSI retain their existing behavior. The new EMA recurrence and directional indicators can change last bits. Setting TA-Lib's automatic stabilization changes the first published row according to the function and period. For length 3, the four- and eight-digit settings first publish EMA at rows 17 and 31, RSI at 33 and 60, and KAMA at 103 and 203, counting from zero on finite data.

The direct Python binding now returns an empty result for empty arrays after argument conversion, before C validates the period range. Polars-TI preserves the selected C error for an invalid period on its explicit price-validation paths. This includes EMA, SMA, WMA, TRIMA, MIDPOINT and their matching ZLMA routes across wide and ordinary prices. Legacy KAMA, DEMA, TEMA, T3 and directly dispatched LINEARREG delegate the empty input to the installed wrapper. Such an empty result can therefore succeed at period 100001 even though one observed bar still raises the selected C error. ZLMA with an unrecognized MA name, including kama, resolves to EMA and keeps its period check. Accelerated MAVP now accepts min_period and max_period up to 10,000. Callers that require a longer accelerated window need the previous binding to reproduce it. SMA callers can explicitly request the native route with talib=False. Accelerated SMA/WMA/TRIMA PPO now returns zero once a formerly fractional slow window contains only zeros. The package continues to compute integer price changes before conversion on its exact wide-price routes.

A core-only installation may retain the previously installed optional TA-Lib 0.8.0 wheel. With its C 0.8.1 library selected, wide RSI keeps the former zero score for flat or poisoned input, private seeded integer EMA keeps its former recurrence, and configured unstable periods remain fixed counts. Installing the current optional extra selects the new release.

The locked full extras select pandas 3.1.1 and vectorbt 1.2.1. Vectorbt 1.2.1
requires pandas >=3.0.3,<4. The core install remains pandas-free.

See [development](development.md#ci-matrix) for exact reproduction commands and
[getting started](getting-started.md#install) for installation from source.
