# Causal current-window MAD correction

The candidate replaces only `utils._order_stats.rolling_mad`'s future-block
coordinate reduction. MAD and MD still calculate the mean absolute deviation
around the current trailing arithmetic mean. Native CCI inherits its denominator
through the existing MAD composition. Public signatures/names, full-window
leading undefined values and CCI's near-zero rule remain unchanged. TA-Lib CCI
is a separate path.

Engine `2d014b456922699144ce64e8a2b02961e5465f96` chooses sorted coordinates and an
anchor using future observations within a block. MAD56/MD56 row730 changes from
`0x4017b3584ffc4b2f` to `0x4017b3584ffc4b30` when the deterministic input is cut
from768 to767 rows. Native CCI56 also changes at row167 on prefix168. Historical
numerical artifacts remain immutable evidence of their original source; the
correction intentionally changes some values and last bits.

The corrected kernel uniformly uses a current-window power-of-two scale and the
first scaled observation as an anchor. It compensates the mean offset and then
the absolute deviations in those centered coordinates, without rounding a large
absolute mean before computing small dispersion. Scaling also prevents finite
intermediate overflow and subnormal loss. Constants and signed-zero windows
produce positive zero. Any nonfinite input makes its window undefined; later
finite windows recover. Every reduction visits only current trailing samples in
chronological order. `variable_mean`, its tree helpers, MAVP and `_rolling.py`
remain unchanged.

This implementation has **O(n × window)** normal time and O(n) output storage.
The supervised results below disclose a material large-window regression.
Whole M04 costs remain a separate gate; no model feasibility or campaign
extrapolation follows from these bounded engine jobs.

## Exactness, accuracy and default-cache upgrade evidence

The permanent `tests/test_mad_prefix.py` covers every cut of bounded synthetic
corpora, selected4096-row cuts, future poisoning, dtype/null/NaN/signed-zero bits,
public/top-level/accessor routes, MAD=MD, native CCI and JIT/interpreted behavior.
Its mathematical oracle retains an unrounded800-digit Decimal mean through the
deviations and rounds only the final expected MAD to Float64. Selected extreme,
subnormal and seven-value references are independently checked by exact
Fractions. Original accuracy tolerances remain unchanged. Positive/negative
near-constant levels, nextafter variation, smallest subnormals, finite overflow,
constants and nonfinite recovery have permanent cases.

The original `E1-red.log` remains unchanged:25 failures/56 passes, comprising16
prefix failures,4 finite-overflow cases and5 tiny-spread reference/centering
cases. Earlier rounded-center and source-specific-cache greens are provisional
historical diagnostics. Neither fsum-centered nor once-rounded Decimal means
certify true mathematical MAD accuracy; both can lose important small dispersion.
R5's independent oracle and centered arithmetic resolve that deficit.

Numba caches imported machine code without tracking every callee's source. The
existing `statistics.mad.nb_mad` dispatcher now explicitly uses `cache=False`;
it retains in-process JIT compilation and its signature, while bypassing stale
linked disk artifacts. The corrected kernel keeps its own disk cache. No caller
cache is deleted, and no special cache environment is required for correctness.
Compilation cost once per process/signature is measured separately below.

The actual-package upgrade regression copies the exact old package to one
retained disposable absolute path, with `NUMBA_CACHE_DIR` unset throughout:

1. Warm old MAD/MD/native CCI and preserve the known prefix failures/cache hashes.
2. Replace only the kernel: direct kernel passes, while unchanged cached public
   callers still fail. This deliberately stale hybrid is a negative control.
3. Install the final caller: all tested prefix identities pass, MAD=MD, the caller
   reports `NullCache`, and old caller cache artifacts remain byte-identical.

The permanent hermetic cache test exercises the actual caller source with a tiny
sentinel dependency; it supplements the actual-package proof. Audit evidence is
under the sibling ML repository's M04 author/engine directory. Full engine gates,
compatibility matrix, resource measurements and independent reviews remain
required before root's dependency commit. A dirty source digest is never called
a new committed revision.

## Operator CLI and measurement scenarios

All modes require an explicit new output path and exact candidate source digest.
No command overwrites historical evidence. Grid/large require a distinct isolated
Git checkout of exactly the defective2d014b4 source, rather than the older rolling
audit archive. Each source is copied into a fresh disposable package directory;
old/new imports are checked against their complete digests. The parent records
actual input Git HEAD and dirty source paths separately from source identity.

After root assigns the freeze and process-tree resource supervisor:

```bash
python -m scripts.rolling_kernel_audit.causal_mad \
  --baseline-root /absolute/path/to/isolated-2d014b4 \
  --expected-current-source-sha256 EXACT_ASSIGNED_SOURCE_SHA256 \
  --suite grid --output /absolute/path/to/new-grid-report.json
python -m scripts.rolling_kernel_audit.causal_mad \
  --baseline-root /absolute/path/to/isolated-2d014b4 \
  --expected-current-source-sha256 EXACT_ASSIGNED_SOURCE_SHA256 \
  --suite large --output /absolute/path/to/new-large-report.json
python -m scripts.rolling_kernel_audit.causal_mad \
  --baseline-root /absolute/path/to/exact-2d014b4-package-root \
  --expected-current-source-sha256 EXACT_ASSIGNED_SOURCE_SHA256 \
  --suite upgrade --output /absolute/path/to/new-upgrade-report.json
```

Upgrade also accepts a source-only snapshot with the exact pinned complete
package digest. Its `.sources` sibling directory is created exclusively and
retained with the staged package, default cache artifacts and three stage JSON
records. It is a768-row correctness regression, not a timing benchmark.

For **each** old/new source, grid/large automatically execute these separate fresh
processes using the same disposable in-tree default cache, with
`NUMBA_CACHE_DIR` unset:

- `startup_probes.fully_cold_default_cache`: the directory initially has no JIT
  artifacts. Measure the first native MAD64/7 call, then a warmed repeated call.
  A direct kernel invocation after those timings ensures its disk artifact exists.
- `startup_probes.fresh_process_kernel_cache_available`: another fresh process
  measures first public MAD64/7 with the kernel disk artifact already available,
  then a warmed public call. The corrected caller still recompiles in memory;
  its `NullCache` identity is recorded. The old caller may reuse its disk cache.
- A third fresh process measures warmed kernel and native MAD/MD/CCI expressions
  over the declared workloads. Its initial kernel/public call fields describe
  that already populated disk cache and are not called fully cold timings.

The grid uses768/4096 rows at7/14/28/56; the separate larger public-window suite
uses16384 rows at40/480/960/2048, with three repetitions. Reports retain raw
samples, absolute seconds, old/new ratios, finite-output counts and sixteen
true-statistic oracle windows per workload. They record raw absolute/relative
errors, input/oracle/source hashes and an exact-Fraction reference check on the
first sampled window. Rounded-center values are labeled diagnostics only.

Every launch has a600-second total ceiling,4 GiB observed process-tree RSS and
2 GiB projected temporary/value storage. Polars/Numba threads are capped at12,
BLAS at1, and these scenarios use real JIT. The script's direct-child RSS samples
are diagnostic: the operator's approved supervisor enforces whole-process-tree
RSS and total time, including all startup and upgrade children. No GPU, acquired
data, model, holdout or ledger interface exists. Old then new run sequentially
on a shared host. Whole M04 pipeline/report costs belong to its separate audit.
Return unacceptable measured costs for a planner decision; never thin the grid
or restore a noncausal fast path.

## Recorded GRID/LARGE measurements and pending disposition

The old source is commit `2d014b456922699144ce64e8a2b02961e5465f96`, package
SHA-256 `39505b52b197319a5c1b5ba7214c6519eff56d59515c5aad3ce9aead5d4cdda4`.
The uncommitted corrected package is
`751937e3fb88e5ce0df90c2a669195244a85771ba505b3ee100f42831a3cd7a3`;
its recorded HEAD remains the old commit. Both jobs used Python3.14.7,
Numba0.67.0, NumPy2.5.3, Polars1.44.2 and SciPy1.18.1 with real JIT, affinity0–11,
the reviewed final audit/test002 overlays and unchanged production package.

Times are milliseconds, medians of three retained warmed repeats. Native
combined means three **separate** frame.select calls for MAD, MD and native
CCI (`talib=False`), not a single indicator or the whole M04 pipeline.
Ratios are current/old; a ratio above1 means slower.

| Rows | Window | Kernel old → current ms | Ratio | Native combined old → current ms | Ratio |
|---:|---:|---:|---:|---:|---:|
|768|7|0.136 → 0.033|0.246×|1.102 → 1.083|0.983×|
|768|14|0.212 → 0.052|0.246×|1.454 → 0.742|0.510×|
|768|28|0.270 → 0.097|0.359×|1.939 → 1.013|0.522×|
|768|56|0.310 → 0.254|0.821×|2.295 → 2.309|1.006×|
|4096|7|0.666 → 0.696|1.046×|3.771 → 6.892|1.828×|
|4096|14|1.090 → 1.400|1.284×|5.524 → 8.885|1.608×|
|4096|28|1.486 → 1.940|1.305×|7.266 → 10.064|1.385×|
|4096|56|1.810 → 1.637|0.905×|8.190 → 7.073|0.864×|
|16384|40|6.440 → 2.770|0.430×|28.084 → 26.415|0.941×|
|16384|480|9.669 → 26.236|2.713×|40.819 → 106.605|2.612×|
|16384|960|10.626 → 50.468|4.749×|109.189 → 203.145|1.860×|
|16384|2048|10.667 → 98.754|9.258×|44.360 → 398.823|8.991×|

Three GRID kernel cells and four GRID native combined cells regress. Sample
variation is substantial in some cells, including current16384/40 kernel and
old16384/960 native combined; this single serial run establishes neither a
stable crossover nor confidence intervals or universal ratios. The largest
window's material slowdown is retained without a favorable-result rerun.

GRID/LARGE supervisor elapsed14.658620/17.429669s and sampled peak process-tree
RSS574754816/575094784 bytes, within600s and4294967296 bytes. Conservative
projected temporary bytes1577058304/1644167168 remain below2147483648.
Post-job retained allocated bytes44871680/44867584 are not transient peaks.
Both jobs exited0 with no observed surviving processes and passed source and
environment preservation. RSS sums live process-tree samples at intervals of
at most20ms plus accounting time; unobserved peaks remain possible.

Current GRID128 and LARGE64 sampled true-MAD comparisons pass unchanged
rtol2e-12/atol1e-18, with8/4 exact-Fraction crosschecks. Maximum absolute/relative
errors are8.881784197001252e-16/3.70668387968414e-16 and
1.7763568394002505e-15/1.6866492991639912e-16 respectively. Benchmark native
values/masks/dtypes were not retained: separate source-bound native, prefix,
JIT/interpreted and default-upgrade gates establish those properties.

The first native MAD64/7 timer begins after imports and frame setup, with no
engine Numba artifacts. Dependency Python bytecode/filesystem caches are shared,
and current may benefit because old runs first. GRID/LARGE current first-call
observations0.414758/0.363584s versus old2.671754/2.495682s are not symmetric
dependency-cold or end-to-end startup speedup evidence. In a fresh process with
kernel cache available, current0.176143/0.146150s exceeds old0.133224/0.100938s.
Retain this cost observation alongside the cache=False caller correction; the
whole difference is not attributed solely to recompilation. These jobs do not
measure the separate ML execution witness, full indicator generation/reporting,
lags, asset expansion, fitting or inference.

Immutable evidence is under the sibling ML repository's
`data/m10-v1/m04-14-continuation/`: GRID result
`operator/engine-bench-r1/grid-result.json` SHA-256
`a6cdcb3ff2ad09ccf4e49472e17cd313bb4d5ff1f53299787b1d526fc4a96501`;
LARGE `large-result.json`
`514659f556a3a953a099241554c8cc66f1c11cbbf96d3564689d567f217ba5a0`.
`m04/planner/r7/measured-comparison.json` retains every sample and arithmetic,
SHA-256 `07eda6ef611fcc3ddacd2f1e7c0122ad6e52266715319763b2f7cc17480d34ad`.
Original planner r7 proposes correctness-first retention of these measured
costs under the unchanged envelopes, conditionally accepted by root and pending
the original panel/synthesis/final checks. No speed floor, numerical tolerance,
window, cap, budget or campaign contract was changed. This is not engine/M04
closure or an assertion of study feasibility.
