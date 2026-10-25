"""Keep source package discovery complete without importing the numerical engine."""

import tomllib
import unittest
from fnmatch import fnmatchcase
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


class PackageDiscoveryTests(unittest.TestCase):
    """Check the build backend's inclusion contract against real source packages."""

    def test_build_includes_every_engine_source_package(self) -> None:
        """Every regular engine package must be eligible for distribution."""
        configuration: object = tomllib.loads((_ROOT / "pyproject.toml").read_text())
        for key in ("tool", "setuptools", "packages", "find", "include"):
            assert isinstance(configuration, dict)
            configuration = configuration[key]
        assert isinstance(configuration, list)
        patterns: list[str] = []
        for pattern in configuration:
            assert isinstance(pattern, str)
            patterns.append(pattern)
        expected = {
            ".".join(path.parent.relative_to(_ROOT).parts) for path in (_ROOT / "polars_ti").rglob("__init__.py")
        }
        self.assertIn("polars_ti", expected)
        included = {package for package in expected if any(fnmatchcase(package, pattern) for pattern in patterns)}
        self.assertEqual(included, expected, "ENGINE_SUBPACKAGE_DISCOVERY_REQUIRED")


if __name__ == "__main__":
    unittest.main()
