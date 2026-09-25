"""Consistency checks a study must pass before anything is simulated.

Two kinds, kept apart because they answer different questions. :func:`validate`
checks the parameter table against itself and runs again whenever roles are
changed, so a study re-constrained in a notebook is held to the same standard
as one read from disk. :func:`validate_paths` checks that the files a study
names exist, and runs only on load: changing which parameters are fitted cannot
make a solver appear or disappear, and re-checking for one would stop a stored
result being re-analysed on a machine with no SIMsalabim build.
"""

from __future__ import annotations

import ast

from ddfit.config.common import ConfigError, resolve_path
from ddfit.config.schema import ROLE_OFF, StudyConfig


def validate(config: StudyConfig) -> None:
    """Check the parameter table is internally consistent.

    Called on load and again whenever roles are changed, so a study that has
    been re-constrained in a notebook is held to the same standard as one
    read from disk. File existence is checked separately by
    :func:`validate_paths`.

    Parameters
    ----------
    config
        Assembled study configuration.

    Raises
    ------
    ConfigError
        On the first inconsistency found.
    """
    if config.dim == 0:
        held = ", ".join(p.key for p in config.fixed_params) or "none"
        raise ConfigError(
            "nothing left to fit: no parameter has role 'fit'. "
            f"Currently held constant: {held}. Free at least one parameter, "
            "in params.csv or with --free."
        )

    keys = {p.key for p in config.params}
    by_key = {p.key: p for p in config.params}
    for spec in config.params:
        if not spec.is_derived:
            continue
        referenced = _expr_names(spec.derive_expr)
        unknown = referenced - keys
        if unknown:
            raise ConfigError(
                f"{spec.key}: derive_expr references unknown parameter(s) "
                f"{sorted(unknown)}"
            )
        # An 'off' parameter is never written, so the solver uses whatever the
        # device file holds while the expression would use the CSV's default.
        # Those two agree only by luck, and the mismatch is silent, so it is
        # refused rather than warned about.
        silent = sorted(
            name
            for name in referenced
            if name != spec.key and by_key[name].role == ROLE_OFF
        )
        if silent:
            raise ConfigError(
                f"{spec.key}: derive_expr uses {silent}, which have role 'off' "
                "and are never sent to the solver, so the expression and the "
                "device file could disagree. Set them to 'fixed' instead."
            )


def validate_paths(config: StudyConfig) -> None:
    """Check that the files a study names are actually there.

    Separate from :func:`validate` because the two answer different
    questions. Changing which parameters are fitted cannot make a solver
    appear or disappear, and re-checking for one would stop a stored result
    being re-analysed on a machine that has no SIMsalabim build.

    Parameters
    ----------
    config
        Assembled study configuration.

    Raises
    ------
    ConfigError
        On the first missing file.
    """
    if not config.sim.data_dir.is_dir():
        raise ConfigError(f"data_dir does not exist: {config.sim.data_dir}")
    if not config.sim.simss_exe.is_file():
        raise ConfigError(f"simss.exe not found: {config.sim.simss_exe}")

    for rel, _weight, _label in config.jv.data_files:
        if not resolve_path(config.root, rel).is_file():
            raise ConfigError(f"JV data file not found: {rel}")

    if config.eqe.enabled and not config.eqe.csv_path:
        raise ConfigError("eqe.enabled is true but eqe.csv_path is empty")


def _expr_names(expr: str) -> set[str]:
    """Return the identifier names appearing in a derive expression."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ConfigError(f"invalid derive_expr {expr!r}: {exc}") from exc
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}

