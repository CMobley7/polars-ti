# -*- coding: utf-8 -*-
import builtins
import keyword
import os
import sys
from collections.abc import Mapping, Sequence
from importlib import import_module
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, SourceFileLoader
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from os.path import abspath, basename, exists, join
from pathlib import Path
from types import CodeType, FunctionType, ModuleType

import polars_ti

_custom_origins: dict[str, tuple[Path, str]] = {}


class _FreshSourceLoader(SourceFileLoader):
    """Read custom source without accepting timestamp-based bytecode caches."""

    def get_code(self, fullname: str) -> CodeType:
        """Compile the current file even after a same-size, same-mtime edit."""
        filename = self.get_filename(fullname)
        return self.source_to_code(self.get_data(filename), filename)

    def exec_module(self, module: ModuleType) -> None:
        """Execute a fresh module, reporting its source when an import fails."""
        try:
            super().exec_module(module)
        except (Exception, SystemExit) as error:
            name = module.__name__
            raise ImportError(
                f"Cannot load custom indicator '{name}' from '{self.path}': {error}", name=name, path=self.path
            ) from error


def _source_spec(name: str, source: Path) -> ModuleSpec | None:
    """Resolve a preflighted source path with the fresh-source loader."""
    return spec_from_file_location(name, source, loader=_FreshSourceLoader(name, str(source)))


class _BatchFinder(MetaPathFinder):
    """Resolve eager sibling imports against the same custom batch generation."""

    def __init__(self, sources: Mapping[str, tuple[Path, str]]) -> None:
        self._sources = sources

    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        """Return a spec only for the preflighted names in this batch."""
        origin = self._sources.get(fullname)
        return _source_spec(fullname, origin[0]) if origin is not None else None


def bind(name: str, f: FunctionType, method: FunctionType | None = None) -> None:
    """
    Helper function to bind the function and class method defined in a custom
    indicator module to the active polars_ti instance.

    Args:
        name: The name of the indicator within polars_ti.
        f: The indicator function.
        method: The corresponding accessor method.
    """
    setattr(polars_ti, name, f)
    setattr(polars_ti.TechnicalIndicators, name, method)


def create_dir(path: str, create_categories: bool = True, verbose: bool = True):
    """
    Helper function to setup a suitable folder structure for working with
    custom indicators. You only need to call this once whenever you want to
    setup a new custom indicators folder.

    Args:
        path (str): Full path to where you want your indicator tree
        create_categories (bool): If True create category sub-folders
        verbose (bool): If True print verbose output of results
    """

    # ensure that the passed directory exists / is readable
    if not exists(path):
        os.makedirs(path)
        if verbose:
            print(f"[i] Created main directory '{path}'.")

    # optionally add any missing category subdirectories
    if create_categories:
        for sd in [*polars_ti.Category]:
            d = abspath(join(path, sd))
            if not exists(d):
                os.makedirs(d)
                if verbose:
                    dirname = basename(d)
                    print(f"[i] Created an empty sub-directory '{dirname}'.")


def get_module_functions(module: ModuleType) -> dict[str, FunctionType]:
    """
     Helper function to get the functions of an imported module
     as a dictionary.

    Args:
        module: python module

    Returns:
        dict: module functions mapping
        {
            "func1_name": func1,
            "func2_name": func2,...
        }
    """
    module_functions = {}

    for name, item in vars(module).items():
        if isinstance(item, FunctionType):
            module_functions[name] = item

    return module_functions


def import_dir(path: str | Path, verbose: bool = True) -> None:
    """
    Import a directory of custom indicators into polars_ti

    Args:
        path (str): Full path to your indicator tree
        verbose (bool): If True print successful registrations.

    Raises:
        ImportError: If a file cannot be loaded or its name conflicts with an
            existing registration. The batch is not registered on failure.

    This method allows you to experiment and develop your own technical
    indicators in a separate local directory of your choice but
    use them seamlessly together with the existing polars_ti functions just
    like if they were part of polars_ti.

    If you at some late point would like to push them into the polars_ti
    library you can do so very easily by following the step by step
    instruction here https://github.com/CMobley7/polars-ti/issues/355.

    A brief example of usage:

    1. Loading the 'ti' module:
    >>> import polars as pl
    >>> import polars_ti as ti

    2. Create an empty directory on your machine where you want to work with
    your indicators. Invoke polars_ti.custom.import_dir once to pre-populate
    it with sub-folders for all available indicator categories, e.g.:

    >>> import os
    >>> from os.path import abspath, join, expanduser
    >>> from polars_ti.custom import create_dir, import_dir
    >>> ti_dir = abspath(join(expanduser("~"), "my_indicators"))
    >>> create_dir(ti_dir)

    3. You can now create your own custom indicator e.g. by copying existing
    ones from polars_ti core module and modifying them.

    IMPORTANT: Each custom indicator should have a unique name and have both
    a) a function named exactly as the module, e.g. 'ni' if the module is ni.py
    b) a matching method used by TechnicalIndicators named as the module but
    ending with '_method'. E.g. 'ni_method'

    In essence these modules should look exactly like the standard indicators
    available in categories under the polars_ti-folder. The only difference
    will be an addition of a matching class method.

    For an example of the correct structure, look at the example ni.py in the
    examples folder.

    The ni.py indicator is a trend indicator so therefore we drop it into the
    sub-folder named trend. Thus we have a folder structure like this:

    ~/my_indicators/
    │
    ├── candles/
    .
    .
    └── trend/
    .      └── ni.py
    .
    └── volume/

    4. We can now dynamically load all our custom indicators located in our
    designated indicators directory like this:

    >>> import_dir(ti_dir)

    If your custom indicator(s) loaded successfully then it should behave exactly
    like all other native indicators in polars_ti, including help functions.
    """
    root = Path(path).resolve()
    if not root.is_dir():
        raise ImportError(f"Custom indicator directory does not exist: '{root}'", path=str(root))

    sources: dict[str, tuple[Path, str]] = {}
    for category in sorted(root.iterdir()):
        if category.name not in polars_ti.Category or not category.is_dir():
            continue
        for candidate in sorted(category.glob("*.py")):
            name = candidate.stem
            if name == "__init__":
                continue
            source = candidate.resolve()
            origin = (source, category.name)
            if name in sources:
                raise ImportError(
                    f"Custom indicator '{name}' at '{source}' has a duplicate name", name=name, path=str(source)
                )
            registered = _custom_origins.get(name)
            if registered != origin and (
                registered is not None
                or name.startswith("_")
                or not name.isidentifier()
                or keyword.iskeyword(name)
                or name in vars(builtins)
                or name in sys.stdlib_module_names
                or hasattr(polars_ti, name)
                or hasattr(polars_ti.TechnicalIndicators, name)
                or any(name in members for members in polars_ti.Category.values())
            ):
                raise ImportError(
                    f"Custom indicator '{name}' at '{source}' conflicts with an existing or reserved name",
                    name=name,
                    path=str(source),
                )
            if name in sys.modules:
                loaded_file = getattr(sys.modules[name], "__file__", None)
                if not isinstance(loaded_file, str) or Path(loaded_file).resolve() != source:
                    raise ImportError(
                        f"Custom indicator '{name}' at '{source}' conflicts with an imported module",
                        name=name,
                        path=str(source),
                    )
            else:
                try:
                    found = find_spec(name)
                except (ImportError, ValueError) as error:
                    raise ImportError(
                        f"Cannot resolve custom indicator name '{name}' at '{source}'", name=name, path=str(source)
                    ) from error
                if found is not None and (found.origin is None or Path(found.origin).resolve() != source):
                    raise ImportError(
                        f"Custom indicator '{name}' at '{source}' conflicts with a discoverable module",
                        name=name,
                        path=str(source),
                    )
            sources[name] = origin

    previous_modules = {name: sys.modules[name] for name in sources if name in sys.modules}
    original_path = sys.path.copy()
    finder = _BatchFinder(sources)
    staged: dict[str, tuple[FunctionType, FunctionType]] = {}
    loaded_all = False
    try:
        # Normal imports resolve transitive siblings once, including from-imports.
        # Remove the old generation only after every source passes preflight.
        for name in sources:
            sys.modules.pop(name, None)
        sys.meta_path.insert(0, finder)
        for directory in dict.fromkeys(str(source.parent) for source, _ in sources.values()):
            if directory not in sys.path:
                sys.path.append(directory)
        for name, (source, _) in sources.items():
            functions = get_module_functions(import_module(name))
            method_name = f"{name}_method"
            try:
                staged[name] = (functions[name], functions[method_name])
            except KeyError as error:
                raise ImportError(
                    f"Custom indicator '{name}' at '{source}' must define '{error.args[0]}' as a function",
                    name=name,
                    path=str(source),
                ) from error
        loaded_all = True
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
        if not loaded_all:
            sys.path[:] = original_path
            for name in sources:
                if name in previous_modules:
                    sys.modules[name] = previous_modules[name]
                else:
                    sys.modules.pop(name, None)

    for name, (function, method) in staged.items():
        source, category = sources[name]
        bind(name, function, method)
        if name not in polars_ti.Category[category]:
            polars_ti.Category[category].append(name)
        _custom_origins[name] = (source, category)
    if verbose:
        for source, category in sources.values():
            print(f"[i] Successfully imported the custom indicator '{source}' into category '{category}'.")


def load_indicator_module(name: str) -> dict[str, FunctionType]:
    """Load fresh indicator functions while preserving any failed prior import.

    Args:
        name: Import name of the indicator module.

    Returns:
        The functions defined or imported by the module.

    Raises:
        ImportError: If resolution or module execution fails.
    """
    previous = {name: sys.modules[name]} if name in sys.modules else {}
    loaded = False
    location = name
    try:
        spec = find_spec(name)
        if spec is None or spec.loader is None:
            raise ModuleNotFoundError(f"No loader found for '{name}'", name=name)
        location = spec.origin or location
        if isinstance(spec.loader, SourceFileLoader):
            spec = _source_spec(name, Path(spec.loader.path))
            if spec is None or spec.loader is None:
                raise ModuleNotFoundError(f"No source loader found for '{name}'", name=name)
        module = module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        functions = get_module_functions(module)
        loaded = True
        return functions
    except (Exception, SystemExit) as error:
        if isinstance(error, ImportError) and error.name == name and error.path == location:
            raise
        raise ImportError(
            f"Cannot load custom indicator '{name}' from '{location}': {error}", name=name, path=location
        ) from error
    finally:
        if not loaded:
            if name in previous:
                sys.modules[name] = previous[name]
            else:
                sys.modules.pop(name, None)
