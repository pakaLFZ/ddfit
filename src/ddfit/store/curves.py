"""Reading many stored curves at once, resampled onto a common grid.

:mod:`ddfit.store.queries` deliberately never touches the curve blobs, because
that is what lets a ranking or clustering pass over tens of thousands of trials
finish in under a second. Sensitivity analysis is the one thing that does need
them all: it asks how each parameter moves the current at each voltage, so it
needs every trial's curve on one shared voltage grid.

Curves are read in chunks and interpolated on the way out, so the memory cost
is one ``(n_trials, n_voltages)`` array rather than one array per trial.
"""

from __future__ import annotations

import numpy as np

from ddfit.store.record import decode_array
from ddfit.store.store import TrialStore

CHUNK = 400
"""Trials per SQL statement. Large enough to amortise the round trip, small
enough to stay well inside SQLite's limit on bound parameters."""


def sample_curves(
    store: TrialStore,
    keys: list[str],
    voltages: np.ndarray,
    x: str = "Vext",
    y: str = "Jext",
) -> np.ndarray:
    """Resample one stored curve per trial onto a shared voltage grid.

    Parameters
    ----------
    store
        Open trial store.
    keys
        Trial keys, in the order the rows of the result should take.
    voltages
        Voltages to sample at.
    x, y
        Names of the stored curves to use as abscissa and ordinate. The
        defaults are the external voltage and current density SimSS writes,
        which are the pair a JV study is scored on.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(keys), len(voltages))``. A trial with no stored curve,
        or whose sweep does not reach a voltage, is NaN there rather than
        extrapolated: a surrogate fitted on invented points would attribute
        the invention to the parameters.
    """
    voltages = np.asarray(voltages, dtype=float)
    out = np.full((len(keys), len(voltages)), np.nan, dtype=float)
    index = {key: row for row, key in enumerate(keys)}

    for start in range(0, len(keys), CHUNK):
        chunk = keys[start : start + CHUNK]
        for key, curve_x, curve_y in _read_chunk(store, chunk, x, y):
            out[index[key]] = _interpolate(curve_x, curve_y, voltages)
    return out


def _read_chunk(store: TrialStore, keys: list[str], x: str, y: str):
    """Yield ``(key, x_values, y_values)`` for every trial holding both curves."""
    placeholders = ",".join("?" * len(keys))
    rows = store.connection.execute(
        f"SELECT key, name, data FROM curves "
        f"WHERE key IN ({placeholders}) AND name IN (?, ?)",
        (*keys, x, y),
    ).fetchall()

    pairs: dict[str, dict[str, np.ndarray]] = {}
    for row in rows:
        pairs.setdefault(row["key"], {})[row["name"]] = decode_array(row["data"])
    for key, curves in pairs.items():
        if x in curves and y in curves:
            yield key, curves[x], curves[y]


def _interpolate(
    curve_x: np.ndarray, curve_y: np.ndarray, voltages: np.ndarray
) -> np.ndarray:
    """Interpolate one curve onto ``voltages``, NaN outside its own range."""
    if len(curve_x) < 2:
        return np.full(len(voltages), np.nan)
    order = np.argsort(curve_x)
    curve_x, curve_y = curve_x[order], curve_y[order]
    sampled = np.interp(voltages, curve_x, curve_y, left=np.nan, right=np.nan)
    return sampled
