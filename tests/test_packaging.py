"""The install has to survive leaving the source tree.

Two packaging faults are invisible during development and fatal afterwards: a
file the code reads at runtime that never reaches the wheel, and a dependency
the code imports that the metadata never declares. Both were present before
these checks existed. They are cheap to test and expensive to discover on
someone else's machine.
"""

from __future__ import annotations

import ast
import pathlib
import sys
import tomllib

import pytest

PROJECT = pathlib.Path(__file__).resolve().parent.parent
PYPROJECT = PROJECT / "pyproject.toml"
SOURCE = PROJECT / "src" / "ddfit"

IMPORT_NAMES = {
    "scikit-learn": "sklearn",
    "umap-learn": "umap",
}
"""Distributions whose import name differs from the name pip installs."""

INTERNAL = {"ddfit"}


def _requires_source_tree():
    """Skip when running against an installed package with no project files."""
    if not PYPROJECT.is_file() or not SOURCE.is_dir():
        pytest.skip("needs the source tree; not applicable to an installed package")


def imported_packages() -> set[str]:
    """Every third-party top-level module the package imports."""
    _requires_source_tree()
    stdlib = set(sys.stdlib_module_names)
    found: set[str] = set()
    for path in SOURCE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                # Relative imports have no module of their own to resolve.
                names = [node.module or ""] if node.level == 0 else []
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top and top not in stdlib and top not in INTERNAL:
                    found.add(top)
    return found


def declared_packages() -> tuple[set[str], set[str]]:
    """Return ``(core, optional)`` import names from the project metadata."""
    _requires_source_tree()
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]

    def to_import_names(requirements) -> set[str]:
        names = set()
        for entry in requirements:
            # "numpy>=2.0" -> "numpy"; skip self-referential extras.
            name = entry.split(">")[0].split("<")[0].split("=")[0].split("[")[0].strip()
            if name and name != "ddfit":
                names.add(IMPORT_NAMES.get(name, name))
        return names

    core = to_import_names(data.get("dependencies", []))
    optional = set()
    for group in data.get("optional-dependencies", {}).values():
        optional |= to_import_names(group)
    return core, optional


def test_every_import_is_declared():
    """An undeclared import is an install that cannot run.

    This is the failure the project being replaced shipped with: metadata
    saying ``dependencies = []`` while the code needed nine packages.
    """
    core, optional = declared_packages()
    undeclared = imported_packages() - core - optional
    assert not undeclared, (
        f"imported but not declared in pyproject.toml: {sorted(undeclared)}"
    )


def test_every_declared_dependency_is_imported():
    """A dependency nothing imports costs an install and misleads the reader.

    Five were declared and unused before this check: tqdm as a core
    requirement, and xgboost, shap, hdbscan and umap-learn as an analysis
    extra that no module referenced. ``sklearn.cluster.HDBSCAN`` made the
    standalone clustering package unnecessary and it is still gone; the other
    three came back only once :mod:`ddfit.analyse.sensitivity` and
    :mod:`ddfit.figures.embedding` actually imported them.
    """
    core, optional = declared_packages()
    imported = imported_packages()
    unused = (core | optional) - imported - {"pytest", "pyflakes"}
    assert not unused, (
        f"declared in pyproject.toml but never imported: {sorted(unused)}"
    )


def test_the_runtime_schema_file_is_beside_its_module():
    """The store builds its tables from this file, so a wheel must carry it.

    Resolved through the imported module rather than the project directory,
    so this passes only if the file sits where the installed package will
    look for it.
    """
    from ddfit.store.store import SCHEMA_PATH

    assert SCHEMA_PATH.is_file(), f"missing runtime data file: {SCHEMA_PATH}"
    assert "CREATE TABLE" in SCHEMA_PATH.read_text(encoding="utf-8").upper()


def test_the_console_script_target_exists():
    """``ddfit = "ddfit.cli:main"`` must name something callable."""
    from ddfit.cli import main

    assert callable(main)


def test_package_data_declares_the_schema_file():
    """Every non-Python file under the package must be claimed by the build.

    Otherwise it exists in a checkout, vanishes from the wheel, and the
    failure appears only on first use in an installed environment.
    """
    _requires_source_tree()
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    patterns = data["tool"]["setuptools"]["package-data"]
    claimed = {
        suffix
        for globs in patterns.values()
        for suffix in (pathlib.Path(g).suffix for g in globs)
    }

    for path in SOURCE.rglob("*"):
        if path.is_file() and path.suffix not in (".py", ".pyc"):
            assert path.suffix in claimed, (
                f"{path.relative_to(SOURCE)} would not be included in the wheel"
            )
