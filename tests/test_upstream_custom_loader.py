"""Custom indicator registration and recoverability in isolated interpreters."""

import subprocess
import sys
from pathlib import Path

import pytest

PREAMBLE = """
import os
import sys
from pathlib import Path
import polars_ti as ti
from polars_ti.custom import import_dir, load_indicator_module
root = Path(sys.argv[1])
category = root / "momentum"
category.mkdir()
def source(name, value):
    return f"def {name}(): return {value}\\ndef {name}_method(self): return {value}\\n"
def write(name, content):
    target = category / f"{name}.py"
    target.write_text(content)
    return target
"""


def run_probe(directory: Path, program: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-c", PREAMBLE + program, str(directory)], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize(
    "failure", ["raise RuntimeError('broken')", "def bad(: pass", "def b_nov_bad(): pass", "raise SystemExit(9)"]
)
def test_custom_batch_failure_rolls_back(tmp_path: Path, failure: str) -> None:
    run_probe(
        tmp_path,
        f"""
write("a_nov_good", source("a_nov_good", 1))
path = write("b_nov_bad", {failure!r})
original_path = sys.path.copy()
original_members = ti.Category["momentum"].copy()
try:
    import_dir(root, verbose=False)
except ImportError as error:
    assert str(path) in str(error) and "b_nov_bad" in str(error)
    assert error.__cause__ is not None
else:
    raise AssertionError("bad module was silently accepted")
assert sys.path == original_path
assert ti.Category["momentum"] == original_members
assert not hasattr(ti, "a_nov_good") and not hasattr(ti.TechnicalIndicators, "a_nov_good")
assert "a_nov_good" not in sys.modules and "b_nov_bad" not in sys.modules
""",
    )


@pytest.mark.parametrize("collision", ["sma", "reverse", "_df"])
def test_custom_preflight_rejects_collisions(tmp_path: Path, collision: str) -> None:
    run_probe(
        tmp_path,
        f"""
write("a_nov_good", "raise AssertionError('must preflight before executing')")
path = write({collision!r}, source({collision!r}, 1))
old_sma, old_reverse = ti.sma, ti.TechnicalIndicators.reverse
try:
    import_dir(root, verbose=False)
except ImportError as error:
    assert str(path) in str(error)
else:
    raise AssertionError("collision accepted")
assert ti.sma is old_sma and ti.TechnicalIndicators.reverse is old_reverse
assert not hasattr(ti, "a_nov_good")
""",
    )


def test_custom_fresh_same_size_reload_and_failed_reload(tmp_path: Path) -> None:
    run_probe(
        tmp_path,
        """
name = "nov_refresh"
path = write(name, source(name, 1))
write("nov_second", source("nov_second", 3))
original_path = sys.path.copy()
import_dir(root, verbose=False)
assert ti.nov_refresh() == 1 and ti.nov_second() == 3
registered_path = sys.path.copy()
before = path.stat()
path.write_text(source(name, 2))
os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
import_dir(root, verbose=False)
assert ti.nov_refresh() == 2
assert ti.TechnicalIndicators.nov_refresh(None) == 2
assert ti.Category["momentum"].count(name) == 1
original = ti.nov_refresh
original_module = sys.modules[original.__module__]
path.write_text("raise RuntimeError('bad reload')")
try:
    import_dir(root, verbose=False)
except ImportError as error:
    assert isinstance(error.__cause__, RuntimeError)
else:
    raise AssertionError("bad reload was accepted")
assert ti.nov_refresh is original and ti.nov_refresh() == 2
assert sys.modules[original.__module__] is original_module
assert sys.path == registered_path
try:
    load_indicator_module("nov_never_imports")
except ImportError as error:
    assert "nov_never_imports" in str(error)
else:
    raise AssertionError("missing module did not raise")
""",
    )


def test_custom_rejects_duplicate_and_unrelated_same_name(tmp_path: Path) -> None:
    run_probe(
        tmp_path,
        """
name = "nov_duplicate"
write(name, source(name, 1))
other = root / "trend"
other.mkdir()
copy = other / f"{name}.py"
copy.write_text(source(name, 2))
try:
    import_dir(root, verbose=False)
except ImportError as error:
    assert "duplicate" in str(error)
else:
    raise AssertionError("duplicate accepted")
assert not hasattr(ti, name)
copy.unlink()
import_dir(root, verbose=False)
assert ti.nov_duplicate() == 1
second_root = root / "new"
second_category = second_root / "momentum"
second_category.mkdir(parents=True)
(second_category / f"{name}.py").write_text(source(name, 2))
try:
    import_dir(second_root, verbose=False)
except ImportError as error:
    assert "nov_duplicate" in str(error)
else:
    raise AssertionError("unrelated same-name module accepted")
assert ti.nov_duplicate() == 1
""",
    )


def test_success_preserves_delayed_sibling_imports(tmp_path: Path) -> None:
    run_probe(
        tmp_path,
        """
helper = category / "nov_loader_helper"
helper.mkdir()
(helper / "__init__.py").write_text("VALUE = 17")
write("nov_delayed", "def nov_delayed():\\n    from nov_loader_helper import VALUE\\n    return VALUE\\ndef nov_delayed_method(self): return nov_delayed()\\n")
import_dir(root, verbose=False)
assert ti.nov_delayed() == 17
""",
    )


def test_custom_rejects_discoverable_unrelated_short_name(tmp_path: Path) -> None:
    run_probe(
        tmp_path,
        """
name = "nov_shadowed"
source_file = write(name, source(name, 1))
other = root / "unrelated"
other.mkdir()
(other / f"{name}.py").write_text("raise AssertionError('must not execute unrelated module')")
sys.path.insert(0, str(other))
original_path = sys.path.copy()
try:
    import_dir(root, verbose=False)
except ImportError as error:
    assert str(source_file) in str(error)
else:
    raise AssertionError("shadowed short name was accepted")
assert name not in sys.modules and not hasattr(ti, name)
assert sys.path == original_path
""",
    )


def test_transitive_eager_sibling_reload_uses_one_fresh_generation(tmp_path: Path) -> None:
    run_probe(
        tmp_path,
        """
consumer, bridge, provider = "a_nov_consumer", "b_nov_bridge", "c_nov_provider"
write(consumer, "import b_nov_bridge as bridge\\nimport c_nov_provider as provider\\ndef a_nov_consumer(): return bridge.b_nov_bridge() + provider.c_nov_provider()\\ndef a_nov_consumer_method(self): return a_nov_consumer()\\n")
write(bridge, "from c_nov_provider import c_nov_provider\\ndef b_nov_bridge(): return c_nov_provider()\\ndef b_nov_bridge_method(self): return b_nov_bridge()\\n")
counter = root / "provider-runs.txt"
def provider_source(value):
    return f"with open({str(counter)!r}, 'a') as stream: stream.write('x')\\n" + source(provider, value)
path = write(provider, provider_source(1))
initial_meta_path = sys.meta_path.copy()
import_dir(root, verbose=False)
assert ti.a_nov_consumer() == 2
before = path.stat()
path.write_text(provider_source(2))
assert path.stat().st_size == before.st_size
os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
import_dir(root, verbose=False)
assert ti.a_nov_consumer() == 4 and ti.b_nov_bridge() == ti.c_nov_provider() == 2
assert ti.b_nov_bridge.__globals__[provider] is ti.c_nov_provider
assert ti.a_nov_consumer.__globals__["provider"] is sys.modules[provider]
assert counter.read_text() == "xx"
assert sys.meta_path == initial_meta_path
names = (consumer, bridge, provider)
registered = tuple(getattr(ti, name) for name in names)
accessors = tuple(getattr(ti.TechnicalIndicators, name) for name in names)
modules = tuple(sys.modules[name] for name in names)
registry = ti.Category["momentum"].copy()
search_path = sys.path.copy()
path.write_text(provider_source(3))
failed = write("z_nov_broken", "raise RuntimeError('failed after the siblings loaded')")
try:
    import_dir(root, verbose=False)
except ImportError as error:
    assert error.path == str(failed) and isinstance(error.__cause__, RuntimeError)
else:
    raise AssertionError("failing batch was published")
assert tuple(getattr(ti, name) for name in names) == registered
assert tuple(getattr(ti.TechnicalIndicators, name) for name in names) == accessors
assert tuple(sys.modules[name] for name in names) == modules
assert ti.a_nov_consumer() == 4
assert ti.Category["momentum"] == registry
assert sys.path == search_path and sys.meta_path == initial_meta_path
assert "z_nov_broken" not in sys.modules
""",
    )
