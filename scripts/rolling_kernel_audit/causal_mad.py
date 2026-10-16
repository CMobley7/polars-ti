"""Bounded old/new MAD kernel and native-expression measurements on synthetic data.

Requires an isolated checkout of exactly 2d014b4 and an explicit new output file.
Each engine runs in a separate source-bound subprocess with its own JIT cache.
"""

import argparse
from collections.abc import Mapping
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

import polars_ti as ti
from polars_ti.momentum.cci import cci
from polars_ti.statistics.mad import mad
from polars_ti.statistics.md import md
from polars_ti.utils._order_stats import rolling_mad

type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]


_BASE_REVISION = "2d014b456922699144ce64e8a2b02961e5465f96"
_BASE_SOURCE = "39505b52b197319a5c1b5ba7214c6519eff56d59515c5aad3ce9aead5d4cdda4"
_MAX_RSS = 4 * 1024**3
_MAX_SECONDS = 600


def validate_workload(rows: int, window: int, repetitions: int) -> int:
    """Reject work outside the reviewed grid/large-window memory and repeat bounds."""
    if not 1 <= rows <= 16384 or not 1 <= window <= 2048 or not 1 <= repetitions <= 3:
        raise ValueError("approved envelope requires rows<=16384, window<=2048, repetitions<=3")
    projected = rows * 8 * 32 + window * 8 * 8
    if projected > 2 * 1024**3:
        raise ValueError("projected temporary storage exceeds 2 GiB")
    return projected


def reserve_output(destination: Path, report: Mapping[str, object]) -> None:
    """Create a new explicit artifact atomically; never overwrite historical evidence."""
    with destination.open("x") as handle:
        json.dump(report, handle, separators=(",", ":"), sort_keys=True, allow_nan=False)
        handle.write("\n")


def _json_value(value: object) -> JSONValue:
    """Validate a child-process JSON boundary before interpreting nested fields."""
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("child report keys must be strings")
            result[key] = _json_value(item)
        return result
    raise ValueError("child report contains a non-JSON value")


def _mapping(value: JSONValue) -> dict[str, JSONValue]:
    if not isinstance(value, dict):
        raise ValueError("child report field must be an object")
    return value


def _sequence(value: JSONValue) -> list[JSONValue]:
    if not isinstance(value, list):
        raise ValueError("child report field must be a list")
    return value


def _number(value: JSONValue) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("child report field must be numeric")
    return float(value)


def _read_record(raw: str) -> dict[str, JSONValue]:
    return _mapping(_json_value(json.loads(raw)))


def _source_digest(package: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def true_mad(values: NDArray[np.float64]) -> float:
    """Round only the final high-precision mathematical MAD to Float64."""
    with localcontext() as context:
        context.prec = 800
        exact = [Decimal.from_float(float(value)) for value in values]
        mean = sum(exact, Decimal(0)) / len(exact)
        return float(sum(abs(value - mean) for value in exact) / len(exact))


def _synthetic(rows: int) -> NDArray[np.float64]:
    indices: NDArray[np.float64] = np.arange(rows, dtype=np.float64)
    return (
        100.0
        + 0.02 * indices
        + 12.0 * np.sin(indices / 19.0)
        + 4.0 * np.sin(indices / 3.7)
        + 10.0 * ((indices // 61) % 2)
    )


def _worker(suite: Literal["grid", "large"], expected_source: str) -> dict[str, object]:
    package = Path(ti.__file__).resolve().parent
    source = _source_digest(package)
    if source != expected_source:
        raise ValueError("worker imported an unexpected engine source")
    revision = os.environ["M04_AUDIT_PARENT_GIT_HEAD"]
    workloads = (
        [(rows, window) for rows in (768, 4096) for window in (7, 14, 28, 56)]
        if suite == "grid"
        else [(16384, window) for window in (40, 480, 960, 2048)]
    )
    started = time.perf_counter()
    rolling_mad(_synthetic(64), 7)
    first_call = time.perf_counter() - started
    initial = _synthetic(64)
    initial_frame = pl.DataFrame({"close": initial, "high": initial + 0.3, "low": initial - 0.3})
    started = time.perf_counter()
    initial_frame.select(
        mad("close", length=7), md("close", length=7), cci("high", "low", "close", length=7, talib=False)
    )
    first_public_call = time.perf_counter() - started
    records = []
    for rows, window in workloads:
        projected = validate_workload(rows, window, 3)
        values = _synthetic(rows)
        frame = pl.DataFrame({"close": values, "high": values + 0.3, "low": values - 0.3})
        kernel_samples = []
        expression_samples = []
        for _repeat in range(3):
            started = time.perf_counter()
            result = rolling_mad(values, window)
            kernel_samples.append(time.perf_counter() - started)
            started = time.perf_counter()
            for expression in (
                mad("close", length=window),
                md("close", length=window),
                cci("high", "low", "close", length=window, talib=False),
            ):
                frame.select(expression)
            expression_samples.append(time.perf_counter() - started)
        sampled = np.unique(np.linspace(window - 1, rows - 1, 16, dtype=int))
        oracle_samples = []
        deviations = []
        for index in sampled:
            segment = values[index - window + 1 : index + 1]
            started = time.perf_counter()
            mean = math.fsum(float(value) for value in segment) / window
            rounded_center_diagnostic = math.fsum(abs(float(value) - mean) for value in segment) / window
            expected = true_mad(segment)
            oracle_samples.append(time.perf_counter() - started)
            rational_verified = False
            if index == sampled[0]:
                rational = [Fraction.from_float(float(value)) for value in segment]
                rational_mean = sum(rational, Fraction(0)) / window
                rational_expected = float(sum(abs(value - rational_mean) for value in rational) / window)
                if rational_expected != expected:
                    raise ArithmeticError("Decimal and exact-Fraction final rounding differ")
                rational_verified = True
            actual = float(result[index])
            deviations.append(
                {
                    "row": int(index),
                    "expected": expected,
                    "rounded_center_diagnostic": rounded_center_diagnostic,
                    "exact_fraction_reference_verified": rational_verified,
                    "actual": actual,
                    "absolute": abs(actual - expected),
                    "relative": abs(actual - expected) / abs(expected) if expected else abs(actual),
                }
            )
        records.append(
            {
                "rows": rows,
                "window": window,
                "projected_bytes": projected,
                "kernel_samples_seconds": kernel_samples,
                "kernel_median_seconds": float(np.median(kernel_samples)),
                "native_mad_md_cci_expression_samples_seconds": expression_samples,
                "sampled_oracle_seconds": oracle_samples,
                "oracle_scope": "16 true-statistic current trailing windows; unrounded Decimal mean/deviation",
                "input_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                "oracle_source_sha256": hashlib.sha256(inspect.getsource(true_mad).encode()).hexdigest(),
                "deviations": deviations,
                "finite_outputs": int(np.isfinite(result).sum()),
            }
        )
    return {
        "engine_revision": revision,
        "engine_source_sha256": source,
        "first_kernel_call_seconds": first_call,
        "first_public_native_call_seconds": first_public_call,
        "python": sys.version,
        "source_tracked_changes": json.loads(os.environ["M04_AUDIT_PARENT_CHANGES"]),
        "revision_role": "Git HEAD; dirty candidate source is identified separately by source_sha256",
        "first_call_state": "fresh process after two isolated default-cache startup probes",
        "numba_disable_jit": os.environ.get("NUMBA_DISABLE_JIT", "0"),
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "numba", "polars", "scipy")},
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "workloads": records,
    }


def _startup_probe(expected_source: str) -> dict[str, object]:
    """Time a fresh native public call using only the disposable default disk cache."""
    package = Path(ti.__file__).resolve().parent
    if _source_digest(package) != expected_source or "NUMBA_CACHE_DIR" in os.environ:
        raise ValueError("startup probe requires its exact source and default cache")
    frame = pl.DataFrame({"close": _synthetic(64)})
    started = time.perf_counter()
    frame.select(mad("close", length=7))
    first_public = time.perf_counter() - started
    started = time.perf_counter()
    frame.select(mad("close", length=7))
    warm_public = time.perf_counter() - started
    # Ensure the next fresh process has the kernel disk artifact, independently
    # of how this Numba release caches a callee compiled through another dispatcher.
    rolling_mad(frame["close"].to_numpy(), 7)
    from polars_ti.statistics.mad import nb_mad

    artifacts = sorted(package.rglob("_order_stats.rolling_mad*.nbc"))
    if not artifacts:
        raise RuntimeError("kernel cache artifact was not made available")
    return {
        "engine_source_sha256": expected_source,
        "engine_path": str(package),
        "default_cache_environment": True,
        "rows": 64,
        "window": 7,
        "first_native_mad_call_seconds": first_public,
        "warm_native_mad_call_seconds": warm_public,
        "caller_cache_class": type(getattr(nb_mad, "_cache")).__name__,
        "kernel_cache_artifacts": {
            str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts
        },
    }


def _run_worker(
    root: Path, source: str, suite: str, temporary: Path, label: str, deadline: float
) -> dict[str, JSONValue]:
    isolated = temporary / label / "source"
    isolated.mkdir(parents=True)
    shutil.copytree(root / "polars_ti", isolated / "polars_ti", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    environment = dict(
        os.environ,
        PYTHONPATH=str(isolated),
        POLARS_MAX_THREADS="12",
        NUMBA_NUM_THREADS="12",
        OPENBLAS_NUM_THREADS="1",
        M04_AUDIT_PARENT_GIT_HEAD=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        M04_AUDIT_PARENT_CHANGES=json.dumps(
            subprocess.check_output(["git", "diff", "--name-only", "--", "polars_ti"], cwd=root, text=True).splitlines()
        ),
    )
    environment.pop("NUMBA_CACHE_DIR", None)
    environment.pop("NUMBA_DISABLE_JIT", None)

    def run_case(mode: str, case: str) -> dict[str, JSONValue]:
        output = temporary / f"{label}-{case}.json"
        with (temporary / f"{label}-{case}.log").open("w+") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    mode,
                    "--suite",
                    suite,
                    "--output",
                    str(output),
                    "--expected-current-source-sha256",
                    source,
                ],
                cwd=isolated,
                env=environment,
                stdout=log,
                stderr=log,
            )
            peak = 0
            try:
                while process.poll() is None:
                    status = Path(f"/proc/{process.pid}/status")
                    if status.exists():
                        for line in status.read_text().splitlines():
                            if line.startswith("VmRSS:"):
                                peak = max(peak, int(line.split()[1]) * 1024)
                    if peak > _MAX_RSS or time.monotonic() > deadline:
                        raise RuntimeError("MAD benchmark exceeded approved measured RSS/wall envelope")
                    time.sleep(0.1)
                if process.returncode:
                    log.seek(0)
                    raise RuntimeError(f"{label}/{case} benchmark failed: {log.read()[-6000:]}")
                result = _read_record(output.read_text())
                result["sampled_direct_child_peak_rss_bytes"] = peak
                return result
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    cold = run_case("--startup-worker", "fully-cold")
    cached = run_case("--startup-worker", "kernel-cache-available")
    report = run_case("--worker", "warm-workloads")
    report["startup_probes"] = {"fully_cold_default_cache": cold, "fresh_process_kernel_cache_available": cached}
    report["cache_environment"] = (
        "NUMBA_CACHE_DIR unset; isolated in-tree default cache shared by the three fresh processes"
    )
    return report


def _upgrade_stage_probe() -> dict[str, object]:
    """Run inside the disposable actual package with its default Numba cache."""
    import hashlib
    import os
    from pathlib import Path

    import numpy as np
    import polars as pl

    import polars_ti as engine
    from polars_ti.statistics.mad import nb_mad
    from polars_ti.utils._order_stats import rolling_mad

    indices: NDArray[np.float64] = np.arange(768, dtype=np.float64)
    close = (
        100.0
        + 0.02 * indices
        + 12.0 * np.sin(indices / 19.0)
        + 4.0 * np.sin(indices / 3.7)
        + 10.0 * ((indices // 61) % 2)
    )
    opens = np.r_[close[0] - 0.5, close[:-1]]
    frame = pl.DataFrame(
        {"close": close, "high": np.maximum(opens, close) + 0.3, "low": np.minimum(opens, close) - 0.3}
    )
    identities = {}
    native_values = {}
    for name in ("mad", "md", "cci"):
        expression = (
            getattr(engine, name)("high", "low", "close", length=56, talib=False)
            if name == "cci"
            else getattr(engine, name)("close", length=56)
        )
        full = frame.select(expression)
        counts = {}
        for cut in (84, 168, 767):
            prefix = frame.head(cut).select(expression)
            assert prefix.schema == full.schema
            assert prefix.to_series().null_count() == full.head(cut).to_series().null_count()
            counts[str(cut)] = int(
                np.count_nonzero(
                    prefix.to_series().to_numpy().view(np.uint64)
                    != full.head(cut).to_series().to_numpy().view(np.uint64)
                )
            )
        identities[name] = counts
        native_values[name] = full.to_series().to_numpy()
    direct = rolling_mad(close, 56)
    direct_prefix = rolling_mad(close[:767], 56)
    identities["kernel"] = {"767": int(np.count_nonzero(direct[:767].view(np.uint64) != direct_prefix.view(np.uint64)))}
    package = Path(engine.__file__).resolve().parent
    digest = hashlib.sha256()
    for source in sorted(package.rglob("*.py")):
        digest.update(str(source.relative_to(package)).encode())
        digest.update(b"\0")
        digest.update(source.read_bytes())
    caches = {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((package / "statistics/__pycache__").glob("mad.nb_mad*.nb*"))
    }
    return {
        "engine_path": str(package),
        "engine_source_sha256": digest.hexdigest(),
        "default_cache_environment": "NUMBA_CACHE_DIR" not in os.environ,
        "input_sha256": hashlib.sha256(close.tobytes()).hexdigest(),
        "mismatch_counts": identities,
        "mad_md_bits_equal": bool(
            np.array_equal(native_values["mad"].view(np.uint64), native_values["md"].view(np.uint64))
        ),
        "caller_cache_class": type(getattr(nb_mad, "_cache")).__name__,
        "caller_cache_artifacts": caches,
    }


def upgrade_proof(baseline: Path, current: Path, destination: Path) -> dict[str, object]:
    """Prove old→stale hybrid→final upgrade in one retained disposable package path."""
    if _source_digest(baseline / "polars_ti") != _BASE_SOURCE:
        raise ValueError("actual upgrade proof requires exactly the old pinned package source")
    destination.mkdir(exist_ok=False)
    source_root = destination / "package"
    shutil.copytree(
        baseline / "polars_ti", source_root / "polars_ti", ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    snippet = (
        "import json\n" + inspect.getsource(_upgrade_stage_probe) + "\nprint(json.dumps(_upgrade_stage_probe()))\n"
    )
    environment = dict(
        os.environ,
        PYTHONPATH=str(source_root),
        POLARS_MAX_THREADS="12",
        NUMBA_NUM_THREADS="12",
        OPENBLAS_NUM_THREADS="1",
    )
    environment.pop("NUMBA_CACHE_DIR", None)
    environment.pop("NUMBA_DISABLE_JIT", None)

    def stage(name: str) -> dict[str, JSONValue]:
        process = subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=source_root,
            env=environment,
            text=True,
            capture_output=True,
            check=True,
            timeout=120,
        )
        result = _read_record(process.stdout)
        reserve_output(destination / f"{name}.json", result)
        return result

    old = stage("old")
    assert old["engine_source_sha256"] == _BASE_SOURCE
    assert old["caller_cache_artifacts"] and old["caller_cache_class"] == "FunctionCache"
    assert any(_mapping(_mapping(old["mismatch_counts"])[name])["767"] for name in ("mad", "md"))
    old_wrapper = source_root / "polars_ti/statistics/mad.py"
    wrapper_identity = (hashlib.sha256(old_wrapper.read_bytes()).hexdigest(), old_wrapper.stat().st_mtime_ns)
    shutil.copyfile(current / "polars_ti/utils/_order_stats.py", source_root / "polars_ti/utils/_order_stats.py")
    hybrid = stage("hybrid")
    assert wrapper_identity == (hashlib.sha256(old_wrapper.read_bytes()).hexdigest(), old_wrapper.stat().st_mtime_ns)
    assert _mapping(_mapping(hybrid["mismatch_counts"])["kernel"])["767"] == 0
    assert any(_mapping(_mapping(hybrid["mismatch_counts"])[name])["767"] for name in ("mad", "md"))
    shutil.copyfile(current / "polars_ti/statistics/mad.py", old_wrapper)
    final = stage("final")
    assert final["engine_source_sha256"] == _source_digest(current / "polars_ti")
    assert final["caller_cache_class"] == "NullCache" and final["mad_md_bits_equal"]
    assert all(
        count == 0 for counts in _mapping(final["mismatch_counts"]).values() for count in _mapping(counts).values()
    )
    assert all(
        _mapping(final["caller_cache_artifacts"]).get(path) == digest
        for path, digest in _mapping(old["caller_cache_artifacts"]).items()
    )
    return {
        "schema_version": 1,
        "kind": "actual_default_cache_upgrade_regression",
        "old": old,
        "hybrid_negative_control": hybrid,
        "final": final,
        "old_caller_cache_bytes_preserved": True,
        "same_disposable_package_path": str(source_root),
        "real_jit": True,
        "scope": "768-row synthetic regression; no performance claim or campaign data",
    }


def main() -> None:
    """Measure only an explicitly selected approved suite, with an immutable baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--expected-current-source-sha256", required=True)
    parser.add_argument("--suite", required=True, choices=("grid", "large", "upgrade"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--startup-worker", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.output.exists():
        raise FileExistsError(arguments.output)
    if arguments.startup_worker:
        reserve_output(arguments.output, _startup_probe(arguments.expected_current_source_sha256))
        return
    if arguments.worker:
        reserve_output(arguments.output, _worker(arguments.suite, arguments.expected_current_source_sha256))
        return
    if arguments.baseline_root is None:
        parser.error("an isolated --baseline-root is required")
    baseline = arguments.baseline_root.resolve()
    current = Path(ti.__file__).resolve().parent.parent
    if baseline == current:
        raise ValueError("baseline must be a distinct isolated checkout")
    if _source_digest(current / "polars_ti") != arguments.expected_current_source_sha256:
        raise ValueError("current source differs from the assigned snapshot")
    if arguments.suite == "upgrade":
        report = upgrade_proof(baseline, current, arguments.output.with_suffix(".sources"))
        reserve_output(arguments.output, report)
        return
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=baseline, text=True).strip()
    if revision != _BASE_REVISION or _source_digest(baseline / "polars_ti") != _BASE_SOURCE:
        raise ValueError("baseline is not the pinned defective 2d014b4 source")
    if _source_digest(current / "polars_ti") != arguments.expected_current_source_sha256:
        raise ValueError("current source differs from the assigned snapshot")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="causal-mad-audit-") as name:
        temporary = Path(name)
        old = _run_worker(baseline, _BASE_SOURCE, arguments.suite, temporary, "old", started + _MAX_SECONDS)
        new = _run_worker(
            current, arguments.expected_current_source_sha256, arguments.suite, temporary, "new", started + _MAX_SECONDS
        )
    if old["versions"] != new["versions"]:
        raise ValueError("old/new runtime versions differ")
    comparisons = []
    for before_item, after_item in zip(_sequence(old["workloads"]), _sequence(new["workloads"]), strict=True):
        before, after = _mapping(before_item), _mapping(after_item)
        if (before["rows"], before["window"]) != (after["rows"], after["window"]):
            raise ValueError("old/new workloads differ")
        comparisons.append(
            {
                "rows": after["rows"],
                "window": after["window"],
                "new_over_old_kernel_time": _number(after["kernel_median_seconds"])
                / _number(before["kernel_median_seconds"]),
            }
        )
    reserve_output(
        arguments.output,
        {
            "schema_version": 1,
            "suite": arguments.suite,
            "old": old,
            "new": new,
            "comparisons": comparisons,
            "new_normal_complexity": "O(n*window)",
            "old_new_execution_order": "old then new in separate processes",
            "wall_seconds": time.monotonic() - started,
            "max_wall_seconds": _MAX_SECONDS,
            "max_rss_bytes": _MAX_RSS,
            "predictive_or_campaign_evidence": False,
        },
    )


if __name__ == "__main__":
    main()
