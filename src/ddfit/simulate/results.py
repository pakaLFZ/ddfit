"""The result of one simulation, and parsers for SIMsalabim output files.

Output files are whitespace-delimited tables with a single header line. They
are parsed into plain numpy arrays so nothing downstream depends on a
DataFrame, and so the store can write them as compact binary blobs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_TIMEOUT = "timeout"
STATUS_INVALID = "invalid"

EXIT_INVALID_CLI = 92
"""SIMsalabim exit code for an unrecognised command-line argument.

This one must never be swallowed: it means a generated flag was wrong, which
would otherwise show up as a silently unchanged parameter.
"""

EXIT_BAD_PARAM_FILE = 90
"""SIMsalabim exit code for a parameter file it will not read.

Two causes, both fatal to a study rather than to a trial: the file's
``** version:`` stamp disagrees with the solver, or a parameter the solver
requires is missing from the file. Neither depends on the values being tried,
so retrying is pointless -- without this, dropping in a newer ``simss.exe``
turns a two-thousand-evaluation search into two thousand instant failures and
a report that nothing fitted.
"""

FATAL_EXIT_CODES = (EXIT_BAD_PARAM_FILE, EXIT_INVALID_CLI)
"""Codes that condemn the configuration rather than the trial."""

EXIT_MEANINGS = {
    0: "converged normally",
    3: "tidied the parameter file and exited without simulating",
    90: "corrupted parameter file",
    91: "invalid physics or input values",
    92: "invalid command-line argument",
    93: "numerical failure",
    94: "halted after a failed voltage step",
    95: "some voltages did not converge and were discarded",
    96: "a required file was missing",
    97: "solver timed out",
    99: "internal error in the solver",
    106: "floating point error in the solver",
    200: "division by zero in the solver",
    201: "range check error in the solver",
    202: "stack overflow in the solver",
    205: "floating point overflow in the solver",
    206: "floating point underflow in the solver",
}
"""Human-readable meanings of SIMsalabim exit codes.

Used only to explain a failure. Code 91 in particular is common and benign
during a search: it means the sampled parameters are not physically valid,
not that anything is broken.
"""


def explain_exit(code: int | None) -> str:
    """Describe an exit code in words.

    Parameters
    ----------
    code
        Process exit code, or None when the process was killed.

    Returns
    -------
    str
    """
    if code is None:
        return "killed before it finished"
    return EXIT_MEANINGS.get(code, f"unrecognised exit code {code}")


@dataclass
class SimResult:
    """Outcome of a single solver invocation.

    Attributes
    ----------
    key
        Content hash of the command-line arguments that produced this.
    status
        One of ``ok``, ``failed``, ``timeout`` or ``invalid``.
    exit_code
        Process exit code, or None when the process was killed.
    wall_s
        Wall-clock seconds spent in the solver.
    curves
        Named columns of the JV output, e.g. ``Vext``, ``Jext``, ``Jint``.
    scalars
        Solar-cell parameters from ``scPars.dat`` when present.
    args
        The command-line arguments used, for reproduction and debugging.
    error
        Message describing why a non-ok result failed.
    """

    key: str
    status: str
    exit_code: int | None = None
    wall_s: float = 0.0
    curves: dict[str, np.ndarray] = field(default_factory=dict)
    scalars: dict[str, float] = field(default_factory=dict)
    args: tuple[str, ...] = ()
    error: str | None = None

    @property
    def ok(self) -> bool:
        """True when the solver produced usable curves."""
        return self.status == STATUS_OK and bool(self.curves)

    def column(self, name: str) -> np.ndarray:
        """Return one output column.

        Parameters
        ----------
        name
            Column name as it appears in the JV output header.

        Returns
        -------
        numpy.ndarray

        Raises
        ------
        KeyError
            If the column is absent, listing what is available.
        """
        try:
            return self.curves[name]
        except KeyError as exc:
            raise KeyError(
                f"column {name!r} not in result; have {sorted(self.curves)}"
            ) from exc


def read_table(path: str | Path) -> dict[str, np.ndarray]:
    """Parse a whitespace-delimited SIMsalabim output table.

    Parameters
    ----------
    path
        Path to ``JV.dat``, ``scPars.dat`` or a similar file whose first line
        names the columns.

    Returns
    -------
    dict[str, numpy.ndarray]
        Column name to values. Empty when the file is missing or holds only a
        header, which happens when every voltage failed to converge.
    """
    path = Path(path)
    if not path.is_file():
        return {}

    with open(path, encoding="utf-8", errors="replace") as handle:
        header = handle.readline().split()
        if not header:
            return {}
        rows = [line.split() for line in handle if line.strip()]

    if not rows:
        return {name: np.empty(0, dtype=float) for name in header}

    width = len(header)
    values = np.array(
        [[_to_float(cell) for cell in row[:width]] for row in rows if len(row) >= width],
        dtype=float,
    )
    if values.size == 0:
        return {name: np.empty(0, dtype=float) for name in header}
    return {name: values[:, index] for index, name in enumerate(header)}


def read_scalars(path: str | Path) -> dict[str, float]:
    """Parse a one-row table such as ``scPars.dat`` into scalars.

    Parameters
    ----------
    path
        Path to the file.

    Returns
    -------
    dict[str, float]
        Column name to its single value; empty when the file has no data row.
    """
    table = read_table(path)
    return {
        name: float(values[0])
        for name, values in table.items()
        if values.size > 0 and np.isfinite(values[0])
    }


def classify_exit(code: int | None, ok_codes: tuple[int, ...]) -> str:
    """Turn a solver exit code into a result status.

    Parameters
    ----------
    code
        Process exit code, or None when the process was killed on timeout.
    ok_codes
        Codes that count as success. Historically ``(0, 95)``: 0 is a clean
        run and 95 means some voltages did not converge and were discarded.

    Returns
    -------
    str
        One of the ``STATUS_*`` constants.
    """
    if code is None:
        return STATUS_TIMEOUT
    if code in ok_codes:
        return STATUS_OK
    if code in FATAL_EXIT_CODES:
        return STATUS_INVALID
    return STATUS_FAILED


def solver_message(stdout: str) -> str:
    """Extract the solver's own explanation of a failure.

    SIMsalabim reports errors on standard output, not standard error, and
    prefixes them with a fixed sentinel. What follows names the offending file
    or the missing variable, which is far more use than the exit code alone.

    Parameters
    ----------
    stdout
        Captured standard output of one run.

    Returns
    -------
    str
        The explanation, or an empty string when the sentinel is absent.
    """
    sentinel = "Program will be terminated."
    _, found, tail = (stdout or "").partition(sentinel)
    if not found:
        return ""
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    return " ".join(lines)


def _to_float(cell: str) -> float:
    """Parse one table cell, tolerating the odd NaN or malformed number."""
    try:
        return float(cell)
    except ValueError:
        return float("nan")
