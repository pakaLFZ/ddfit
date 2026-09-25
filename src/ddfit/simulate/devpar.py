"""Minimal reader and writer for SIMsalabim device parameter files.

The format is one ``key = value`` per line with an optional ``*`` comment,
grouped under ``**Section****`` banners. Only a reader is needed on the hot
path because parameters are overridden on the command line rather than by
rewriting files; the writer exists for staging a study's working directory
and for pinning values that are not being searched.

Avoiding pySIMsalabim here is deliberate. Its writer corrupts ``*`` inside
comments, which is what forced EQE sweeps to run single-threaded.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_ENTRY = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*=\s*)([^*\r\n]*)(.*)$")
_LAYER_KEY = re.compile(r"^l([0-9]+)$")


def read_values(path: str | Path) -> dict[str, str]:
    """Read every ``key = value`` pair from a parameter file.

    Parameters
    ----------
    path
        Path to a SIMsalabim ``.txt`` parameter file.

    Returns
    -------
    dict[str, str]
        Parameter name to raw value string, comments and units stripped.
        Later duplicates win, matching SIMsalabim's own last-wins parsing.
    """
    values: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("*"):
            continue
        match = _ENTRY.match(line)
        if match:
            values[match.group(2)] = match.group(4).strip()
    return values


def read_comments(path: str | Path) -> dict[str, str]:
    """Read the trailing comment of every ``key = value`` line.

    SIMsalabim documents each parameter's unit in its comment, for example
    ``mu_n = 2.4e-7 * m^2/Vs, zero field mobility``. Reading them means the
    units in a report come from the device files themselves and cannot drift
    away from what is being simulated.

    Parameters
    ----------
    path
        Path to a SIMsalabim ``.txt`` parameter file.

    Returns
    -------
    dict[str, str]
        Parameter name to comment text, with the leading ``*`` stripped.
    """
    comments: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("*"):
            continue
        match = _ENTRY.match(line)
        if match and match.group(5).strip():
            comments[match.group(2)] = match.group(5).strip().lstrip("*").strip()
    return comments


def read_layer_files(setup_path: str | Path) -> dict[str, int]:
    """Map layer file stems to their SIMsalabim layer index.

    SIMsalabim exposes layer parameters on the command line under an
    ``-lN.`` prefix, where ``N`` is the layer number declared by the ``l1``,
    ``l2``, ... entries of the setup file. This function inverts that
    declaration so a study can refer to a layer by its file stem.

    Parameters
    ----------
    setup_path
        Path to ``simulation_setup.txt``.

    Returns
    -------
    dict[str, int]
        Stem (e.g. ``"BHJ"``) to layer index (e.g. ``2``). Both the bare stem
        and the full file name are present as keys.
    """
    mapping: dict[str, int] = {}
    for key, value in read_values(setup_path).items():
        match = _LAYER_KEY.match(key)
        if not match:
            continue
        index = int(match.group(1))
        name = value.strip()
        mapping[name] = index
        mapping[Path(name).stem] = index
    return mapping


def write_values(path: str | Path, updates: dict[str, str]) -> None:
    """Rewrite a parameter file in place, changing only the given values.

    Line order, section banners, comments and spacing are preserved; only the
    value field of a matched line is replaced. Names not present in the file
    are ignored rather than appended, because SIMsalabim rejects unknown
    parameters.

    Parameters
    ----------
    path
        Parameter file to edit.
    updates
        Parameter name to new value string.
    """
    path = Path(path)
    out = [
        _apply_update(line, updates)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]

    # Written beside the file and moved into place, so the file is never
    # visible empty. Writing in place opens with truncation first, and
    # anything reading the file in that instant -- another worker staging the
    # same shared run directory -- gets nothing and writes nothing back.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(out) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _apply_update(line: str, updates: dict[str, str]) -> str:
    """Return the line with its value replaced when the key is in updates."""
    if line.lstrip().startswith("*"):
        return line
    match = _ENTRY.match(line)
    if not match:
        return line
    name = match.group(2)
    if name not in updates:
        return line

    indent, _, equals, old_value, tail = match.groups()
    new_value = str(updates[name])
    # Keep the comment column aligned when the new value is not longer.
    padding = max(1, len(old_value) - len(new_value)) if tail else 0
    return f"{indent}{name}{equals}{new_value}{' ' * padding}{tail}"
