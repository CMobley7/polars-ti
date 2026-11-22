"""Version predicates for workarounds specific to Polars engine releases."""

from re import match

import polars as pl

_VERSION_PARTS = match(r"^(\d+)\.(\d+)", pl.__version__)
if _VERSION_PARTS is None:
    raise ValueError(f"Cannot parse Polars version {pl.__version__!r}")
POLARS_MAJOR_MINOR = (int(_VERSION_PARTS[1]), int(_VERSION_PARTS[2]))
POLARS_2 = POLARS_MAJOR_MINOR >= (2, 0)
POLARS_21 = POLARS_MAJOR_MINOR >= (2, 1)
