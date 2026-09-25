"""Deciding what a study fits and what it takes as known.

The functions here back :meth:`ddfit.study.Study.fix`, ``free`` and
``reconstrain``. They live apart from the facade for the same reason the
search and the analysis do: the facade should read as a list of what a study
can do, not as the implementation of each.

Every operation returns a *new* study. A run is described by its assumptions
as much as by its data, so changing an assumption produces a different study
rather than mutating the one already in hand, and two of them can be compared
side by side in one session.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ddfit.config import overrides
from ddfit.space import ParameterSpace
from ddfit.store.store import suggest_store_path


def reconstrain(study, store: str | Path | None = None, **changes):
    """Build a study with changed parameter roles and a suitable cache.

    Parameters
    ----------
    study
        The study to derive from; it is not modified.
    store
        Cache file for the new study. When omitted, a path derived from the
        fitted parameters is used if the search space changed, and the
        original path if it did not.
    **changes
        ``fix``, ``free`` and ``off``, each a mapping of parameter name to
        value or None; see :func:`ddfit.config.overrides.apply`.

    Returns
    -------
    ddfit.study.Study

    Notes
    -----
    The cache is switched rather than shared because a trial's coordinates
    are stored as a bare vector whose meaning is the store's parameter list.
    Two search spaces in one file would leave rows whose columns denote
    different quantities, and the store refuses that outright; choosing a
    derived name here means the refusal is never reached in normal use.
    """
    from ddfit.study import Study

    updated = overrides.apply(study.config, **changes)
    space = ParameterSpace.from_config(updated)
    if store is None:
        store = (
            study.config.store_path
            if space.names == study.space.names
            else suggest_store_path(study.config.store_path, space.names)
        )
    return Study(updated, store_path=store)


def hold(study, role: str, names, values: dict, store):
    """Apply one kind of role change from positional names and keyword values.

    Parameters
    ----------
    study
        The study to derive from.
    role
        ``fix``, ``free`` or ``off``.
    names
        Positional arguments: bare names, ``"name=value"`` strings, lists of
        those, or mappings. :func:`ddfit.config.overrides.parse_holds` flattens
        whichever spelling the caller found natural.
    values
        Keyword arguments, parameter name to value. These win over ``names``
        when both mention a parameter, since a keyword is the more explicit
        of the two.
    store
        Cache file for the new study, or None to derive one.

    Returns
    -------
    ddfit.study.Study
    """
    holds = {**overrides.parse_holds(list(names)), **overrides.parse_holds(values)}
    return reconstrain(study, store=store, **{role: holds})


def fitted_frame(study) -> pd.DataFrame:
    """Tabulate the parameters being searched.

    Parameters
    ----------
    study
        Open study.

    Returns
    -------
    pandas.DataFrame
        Columns ``parameter``, ``min``, ``max``, ``scale``, ``default``,
        ``unit``.
    """
    return pd.DataFrame(
        [
            {
                "parameter": spec.key,
                "min": spec.lo,
                "max": spec.hi,
                "scale": "log" if spec.log else "linear",
                "default": spec.default,
                "unit": study.units.of(spec.key),
            }
            for spec in study.config.active_params
        ],
        columns=["parameter", "min", "max", "scale", "default", "unit"],
    )


def summary_text(study) -> str:
    """Describe a study in one line: what it fits, what it assumes, its cache.

    Parameters
    ----------
    study
        Open study.

    Returns
    -------
    str
    """
    held = len(study.config.fixed_params)
    suffix = f", {held} held constant" if held else ""
    return (
        f"<Study {study.config.name!r}: {study.space.dim} fitted{suffix}, "
        f"cache {study.store_path.name}>"
    )


def summary_html(study) -> str:
    """Render what a study fits and what it assumes, for a notebook.

    Parameters
    ----------
    study
        Open study.

    Returns
    -------
    str
        A small HTML fragment. Never raises: a repr that throws would make
        the object unusable in a notebook, so a study whose device files are
        missing falls back to the plain text form.
    """
    try:
        held = study.config.fixed_params
        rows = "".join(
            f"<tr><td style='padding:1px 10px 1px 0'><code>{spec.key}</code></td>"
            f"<td style='padding:1px 10px 1px 0'>{spec.default:.4e}</td>"
            f"<td style='padding:1px 0'>{_unit_of(study, spec.key)}</td></tr>"
            for spec in held
        )
        table = (
            f"<p style='margin:4px 0 2px'><b>Held constant ({len(held)})</b>, "
            f"not fitted:</p><table style='border:0'>{rows}</table>"
            if held
            else "<p style='margin:4px 0'>Nothing held constant; "
            "every listed parameter is fitted.</p>"
        )
        return (
            f"<div><b>Study</b> <code>{study.config.name}</code><br>"
            f"{study.space.dim} parameters fitted &middot; "
            f"cache <code>{study.store_path.name}</code>{table}</div>"
        )
    except Exception as exc:
        # A representation that throws would make the object unusable in the
        # one place it is most needed, so fall back rather than propagate.
        return f"<pre>Study (summary unavailable: {exc})</pre>"


def _unit_of(study, key: str) -> str:
    """Unit of one parameter, blank when unknown or dimensionless."""
    unit = study.units.of(key)
    return "" if unit == "dimensionless" else unit


def fixed_frame(study) -> pd.DataFrame:
    """Tabulate the parameters held constant.

    This is the table to paste into a report: it states what the fit was told
    rather than what it discovered.

    Parameters
    ----------
    study
        Open study.

    Returns
    -------
    pandas.DataFrame
        Columns ``parameter``, ``value``, ``writes``, ``unit``. Empty when
        nothing is held constant.
    """
    return pd.DataFrame(
        [
            {
                "parameter": spec.key,
                "value": spec.default,
                "writes": study.space.qualified_name(spec),
                "unit": study.units.of(spec.key),
            }
            for spec in study.config.fixed_params
        ],
        columns=["parameter", "value", "writes", "unit"],
    )
