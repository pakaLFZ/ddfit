"""Which SIMsalabim build is this, and do its files agree with it?

SIMsalabim bumps its version often — roughly fifteen to thirty-five times a
year — and refuses to run when the ``** version:`` stamp in a parameter file
disagrees with the binary. Most of those bumps change nothing about the
parameters; the stamp is simply rewritten. So the common experience of an
update is not a wrong answer, it is every single evaluation failing with exit
code 90 while the explanation goes unread.

Three facts make this cheap to handle, all confirmed against a vendored 5.28
build. The binary prints its version in response to ``-h`` in under a tenth of
a second, needing no input files and touching nothing even in a populated run
directory. Every parameter file carries its own stamp on a comment line. And
the two are compared by the solver itself, so agreement here means agreement
at run time.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

BANNER = re.compile(r"\bversion\s+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
"""Matches ``Welcome to SimSS version 5.28.`` on the solver's first line."""

STAMP = re.compile(r"^\s*\*+\s*version\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
"""Matches ``** version: 5.28`` in a parameter file."""

PROBE_TIMEOUT_S = 30.0


def solver_version(simss_exe: str | Path) -> str | None:
    """Read the version out of a solver binary.

    Runs ``simss.exe -h``, which prints ``Welcome to SimSS version X.YY.``
    and exits without simulating. The probe runs in an empty temporary
    directory so it cannot read or rewrite a study's files, and its result is
    cached against the binary's size and modification time.

    Parameters
    ----------
    simss_exe
        Path to the solver binary.

    Returns
    -------
    str or None
        The version, e.g. ``"5.28"``. None when the binary is missing or did
        not answer, which is not an error: a stored study can be re-analysed
        on a machine with no SIMsalabim build at all.
    """
    path = Path(simss_exe)
    if not path.is_file():
        return None
    stat = path.stat()
    return _probe(str(path), stat.st_size, int(stat.st_mtime))


@lru_cache(maxsize=16)
def _probe(exe: str, size: int, mtime: int) -> str | None:
    """Run the version probe, keyed so a rebuilt binary is re-read."""
    env = os.environ.copy()
    env["PATH"] = str(Path(exe).parent) + os.pathsep + env.get("PATH", "")
    try:
        with tempfile.TemporaryDirectory(prefix="ddfit-version-") as empty:
            completed = subprocess.run(
                [exe, "-h"],
                cwd=empty,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=PROBE_TIMEOUT_S,
            )
    except (OSError, subprocess.SubprocessError):
        return None

    match = BANNER.search(completed.stdout or "")
    return match.group(1) if match else None


def file_version(path: str | Path) -> str | None:
    """Read the ``** version:`` stamp from one parameter file.

    Parameters
    ----------
    path
        A SIMsalabim ``.txt`` parameter file.

    Returns
    -------
    str or None
        The stamped version, or None when the file carries no stamp.
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        match = STAMP.match(line)
        if match:
            return match.group(1)
        if not line.lstrip().startswith("*") and "=" in line:
            # Past the header block; the stamp is never below the parameters.
            break
    return None


def file_versions(data_dir: str | Path) -> dict[str, str | None]:
    """Read the version stamp of every parameter file in a directory.

    Parameters
    ----------
    data_dir
        Folder holding ``simulation_setup.txt`` and the layer files.

    Returns
    -------
    dict[str, str or None]
        File name to stamped version, sorted by name.
    """
    root = Path(data_dir)
    if not root.is_dir():
        return {}
    return {path.name: file_version(path) for path in sorted(root.glob("*.txt"))}


def mismatches(solver: str | None, stamps: dict[str, str | None]) -> list[str]:
    """List the files whose stamp disagrees with the solver.

    These are exactly the files the solver will refuse to read, so this
    predicts exit code 90 before a single simulation is run.

    Parameters
    ----------
    solver
        Version reported by the binary, from :func:`solver_version`.
    stamps
        File name to stamped version, from :func:`file_versions`.

    Returns
    -------
    list[str]
        One description per disagreeing file. Empty when the solver version
        is unknown, since nothing can be concluded then.
    """
    if not solver:
        return []
    problems = []
    for name, stamp in stamps.items():
        if stamp is None:
            problems.append(f"{name} carries no version stamp")
        elif stamp != solver:
            problems.append(f"{name} is stamped {stamp}, solver is {solver}")
    return problems
