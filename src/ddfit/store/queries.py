"""Tabular views over a trial store.

Everything here reads the `trials` table only. Curves stay on disk, which is
what lets a clustering or ranking pass over tens of thousands of trials finish
in well under a second.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ddfit.store.record import stack_vectors
from ddfit.store.store import TrialStore

NORMALISED_PREFIX = "u_"


def trials_frame(
    store: TrialStore,
    status: str | None = "ok",
    max_loss: float | None = None,
    phase: str | None = None,
    normalised: bool = True,
    physical: bool = True,
    limit: int | None = None,
) -> pd.DataFrame:
    """Load trials as a table, one row per evaluation.

    Parameters
    ----------
    store
        Open trial store.
    status
        Keep only trials with this status; None keeps every status.
    max_loss
        Keep only trials whose loss is at most this. Trials with no computed
        loss are excluded when this is set.
    phase
        Keep only trials recorded in this phase, e.g. ``seed`` or ``map``.
    normalised
        Include the normalised coordinates as ``u_<name>`` columns.
    physical
        Include the physical values as ``<name>`` columns.
    limit
        Return at most this many rows, lowest loss first.

    Returns
    -------
    pandas.DataFrame
        Columns: ``key``, ``loss``, ``status``, ``phase``, ``source``,
        ``wall_s``, plus the requested parameter columns.
    """
    where, params = _filters(status, max_loss, phase)
    sql = (
        "SELECT key, loss, status, phase, source, wall_s, exit_code, u, p "
        f"FROM trials{where} ORDER BY loss IS NULL, loss ASC"
    )
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))

    rows = store.connection.execute(sql, params).fetchall()
    names = store.param_names
    width = len(names)

    frame = pd.DataFrame(
        {
            "key": [row["key"] for row in rows],
            "loss": [row["loss"] for row in rows],
            "status": [row["status"] for row in rows],
            "phase": [row["phase"] for row in rows],
            "source": [row["source"] for row in rows],
            "wall_s": [row["wall_s"] for row in rows],
            "exit_code": [row["exit_code"] for row in rows],
        }
    )

    if normalised and width:
        matrix = stack_vectors([row["u"] for row in rows], width)
        for index, name in enumerate(names):
            frame[f"{NORMALISED_PREFIX}{name}"] = matrix[:, index]

    if physical and width:
        matrix = stack_vectors([row["p"] for row in rows], width)
        for index, name in enumerate(names):
            frame[name] = matrix[:, index]

    return frame


def normalised_matrix(
    store: TrialStore,
    status: str | None = "ok",
    max_loss: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load normalised coordinates and losses as plain arrays.

    This is the fast path used by clustering and surrogate fitting.

    Parameters
    ----------
    store
        Open trial store.
    status
        Status filter; None keeps every status.
    max_loss
        Upper bound on loss.

    Returns
    -------
    tuple
        ``(u, loss, keys)`` where ``u`` has shape ``(n, dim)``, ``loss`` has
        shape ``(n,)`` and ``keys`` lists the trial keys in the same order.
    """
    where, params = _filters(status, max_loss, None)
    rows = store.connection.execute(
        f"SELECT key, loss, u FROM trials{where} ORDER BY loss ASC", params
    ).fetchall()

    width = len(store.param_names)
    matrix = stack_vectors([row["u"] for row in rows], width)
    losses = np.array(
        [np.nan if row["loss"] is None else row["loss"] for row in rows], dtype=float
    )
    return matrix, losses, [row["key"] for row in rows]


def terms_frame(store: TrialStore, keys: list[str] | None = None) -> pd.DataFrame:
    """Load the per-term loss breakdown of trials.

    The scalar loss is a weighted sum of several terms. Keeping the terms is
    what allows a later analysis to ask whether two equally good parameter
    regions are good in the same way or in different ways.

    Parameters
    ----------
    store
        Open trial store.
    keys
        Trials to load. Defaults to every successful trial.

    Returns
    -------
    pandas.DataFrame
        Indexed by trial key, one column per loss term. Empty when no trial
        has a stored breakdown.
    """
    import json

    if keys is None:
        rows = store.connection.execute(
            "SELECT key, loss_terms FROM trials "
            "WHERE status = 'ok' AND loss_terms IS NOT NULL"
        ).fetchall()
    else:
        rows = []
        for start in range(0, len(keys), 500):
            chunk = keys[start : start + 500]
            placeholders = ",".join("?" * len(chunk))
            rows.extend(
                store.connection.execute(
                    f"SELECT key, loss_terms FROM trials WHERE key IN ({placeholders}) "
                    "AND loss_terms IS NOT NULL",
                    chunk,
                ).fetchall()
            )

    if not rows:
        return pd.DataFrame()

    records = {row["key"]: json.loads(row["loss_terms"]) for row in rows}
    return pd.DataFrame.from_dict(records, orient="index").sort_index()


def best(store: TrialStore, n: int = 1) -> pd.DataFrame:
    """Return the n lowest-loss successful trials.

    Parameters
    ----------
    store
        Open trial store.
    n
        How many rows to return.

    Returns
    -------
    pandas.DataFrame
    """
    return trials_frame(store, status="ok", limit=n)


def best_loss(store: TrialStore) -> float | None:
    """Return the lowest recorded loss, or None when nothing has one yet.

    Parameters
    ----------
    store
        Open trial store.

    Returns
    -------
    float or None
    """
    row = store.connection.execute(
        "SELECT MIN(loss) AS best FROM trials WHERE status = 'ok' AND loss IS NOT NULL"
    ).fetchone()
    return None if row is None or row["best"] is None else float(row["best"])


def stale_loss_keys(store: TrialStore, loss_hash: str) -> list[str]:
    """List trials whose cached loss was computed under a different loss config.

    Parameters
    ----------
    store
        Open trial store.
    loss_hash
        Hash of the current loss configuration.

    Returns
    -------
    list[str]
        Keys needing recomputation. Only successful trials are listed, since
        failures have no curves to rescore.
    """
    rows = store.connection.execute(
        "SELECT key FROM trials WHERE status = 'ok' "
        "AND (loss_hash IS NULL OR loss_hash != ?)",
        (loss_hash,),
    ).fetchall()
    return [row["key"] for row in rows]


def _filters(
    status: str | None,
    max_loss: float | None,
    phase: str | None,
) -> tuple[str, list]:
    """Build the WHERE clause and parameter list shared by the queries."""
    clauses: list[str] = []
    params: list = []
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    if max_loss is not None:
        clauses.append("loss IS NOT NULL AND loss <= ?")
        params.append(float(max_loss))
    if phase is not None:
        clauses.append("phase = ?")
        params.append(phase)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params
