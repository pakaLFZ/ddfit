"""Write store contents out as CSV.

Researchers read CSV in a spreadsheet, so every table this package produces
has a CSV form. These helpers are deliberately thin: they choose sensible
columns and a stable order, then hand over to pandas.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ddfit.store.queries import trials_frame
from ddfit.store.store import TrialStore


def export_trials(
    store: TrialStore,
    path: str | Path,
    status: str | None = "ok",
    max_loss: float | None = None,
    limit: int | None = None,
    normalised: bool = False,
) -> Path:
    """Write trials to a CSV file.

    Parameters
    ----------
    store
        Open trial store.
    path
        Destination file. Parent directories are created.
    status
        Status filter; None exports every status.
    max_loss
        Upper bound on loss.
    limit
        Export at most this many rows, lowest loss first.
    normalised
        Include the ``u_<name>`` normalised columns as well as physical ones.

    Returns
    -------
    pathlib.Path
        The written path.
    """
    frame = trials_frame(
        store,
        status=status,
        max_loss=max_loss,
        limit=limit,
        normalised=normalised,
        physical=True,
    )
    return write_csv(frame, path)


def export_curves(store: TrialStore, key: str, path: str | Path) -> Path:
    """Write one trial's simulated curves to a CSV file.

    Parameters
    ----------
    store
        Open trial store.
    key
        Trial key.
    path
        Destination file.

    Returns
    -------
    pathlib.Path
        The written path.

    Raises
    ------
    KeyError
        If the trial has no stored curves.
    """
    curves = store.curves(key)
    if not curves:
        raise KeyError(f"trial {key[:16]} has no stored curves")
    return write_csv(pd.DataFrame(curves), path)


def write_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a frame to CSV with consistent numeric formatting.

    Parameters
    ----------
    frame
        Table to write.
    path
        Destination file. Parent directories are created.

    Returns
    -------
    pathlib.Path
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10g")
    return path
