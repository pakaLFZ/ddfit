"""Cache management: report, check, prune and compact a trial store.

These back the ``ddfit cache`` verbs. The intent is that a store never has to
be deleted and rebuilt by hand: if something is wrong, one of these says so
and one of these fixes it.
"""

from __future__ import annotations

import json
from pathlib import Path

from ddfit.config.signature import compare
from ddfit.store.store import SCHEMA_VERSION, TrialStore


def stats(store: TrialStore) -> dict:
    """Summarise what a store holds.

    Parameters
    ----------
    store
        Open trial store.

    Returns
    -------
    dict
        Counts by status, loss range, curve volume, solver time spent and
        on-disk size.
    """
    conn = store.connection
    by_status = {
        row["status"]: row["n"]
        for row in conn.execute(
            "SELECT status, COUNT(*) AS n FROM trials GROUP BY status"
        )
    }
    losses = conn.execute(
        "SELECT MIN(loss) AS lo, MAX(loss) AS hi, COUNT(loss) AS n FROM trials"
    ).fetchone()
    curves = conn.execute(
        "SELECT COUNT(*) AS n, COALESCE(SUM(LENGTH(data)), 0) AS bytes FROM curves"
    ).fetchone()
    wall = conn.execute(
        "SELECT COALESCE(SUM(wall_s), 0) AS total FROM trials"
    ).fetchone()

    return {
        "path": str(store.path),
        "schema_version": store.meta("schema_version"),
        "trials": store.count(),
        "by_status": by_status,
        "with_loss": losses["n"],
        "loss_min": losses["lo"],
        "loss_max": losses["hi"],
        "curve_rows": curves["n"],
        "curve_bytes": curves["bytes"],
        "solver_seconds": wall["total"],
        "file_bytes": _file_bytes(store.path),
        "parameters": list(store.param_names),
    }


def verify(store: TrialStore, signature: dict | None = None) -> dict:
    """Check a store for staleness and internal inconsistency.

    Parameters
    ----------
    store
        Open trial store.
    signature
        Current study signature. When given, it is compared against the one
        recorded in the store and any differences are reported.

    Returns
    -------
    dict
        ``{"ok": bool, "problems": [str], "signature_changes": [str]}``.
    """
    problems: list[str] = []

    stored_version = store.meta("schema_version")
    if stored_version != str(SCHEMA_VERSION):
        problems.append(
            f"schema version is {stored_version}, this build expects {SCHEMA_VERSION}"
        )

    orphans = store.connection.execute(
        "SELECT COUNT(*) AS n FROM curves "
        "WHERE key NOT IN (SELECT key FROM trials)"
    ).fetchone()["n"]
    if orphans:
        problems.append(f"{orphans} curve row(s) belong to no trial")

    missing = store.connection.execute(
        "SELECT COUNT(*) AS n FROM trials WHERE status = 'ok' "
        "AND key NOT IN (SELECT key FROM curves)"
    ).fetchone()["n"]
    if missing:
        problems.append(f"{missing} successful trial(s) have no stored curves")

    width = len(store.param_names)
    if width:
        bad = store.connection.execute(
            "SELECT COUNT(*) AS n FROM trials WHERE LENGTH(u) != ?", (width * 8,)
        ).fetchone()["n"]
        if bad:
            problems.append(
                f"{bad} trial(s) store a parameter vector of the wrong width; "
                "the parameter table changed since they were written"
            )

    changes = compare(store.signature(), signature) if signature else []
    return {"ok": not problems and not changes, "problems": problems,
            "signature_changes": changes}


def gc(
    store: TrialStore,
    max_loss: float | None = None,
    drop_failed: bool = False,
    dry_run: bool = True,
) -> dict:
    """Drop curve data that is no longer worth keeping.

    Scalars are always kept, so a pruned trial still counts towards coverage
    and still appears in the landscape; only its curves go. This is the right
    trade because curves are the bulk of the file and are only needed to
    rescore a trial or plot it.

    Parameters
    ----------
    store
        Open trial store.
    max_loss
        Drop curves for trials whose loss exceeds this.
    drop_failed
        Also drop the rows of trials that never produced curves.
    dry_run
        Report what would be removed without changing anything.

    Returns
    -------
    dict
        ``{"curves_removed": int, "bytes_freed": int, "trials_removed": int,
        "dry_run": bool}``.
    """
    conn = store.connection
    curve_keys: list[str] = []
    if max_loss is not None:
        curve_keys = [
            row["key"]
            for row in conn.execute(
                "SELECT key FROM trials WHERE loss IS NOT NULL AND loss > ?",
                (float(max_loss),),
            )
        ]

    freed = 0
    if curve_keys:
        freed = _bytes_for(conn, curve_keys)

    failed_keys: list[str] = []
    if drop_failed:
        failed_keys = [
            row["key"]
            for row in conn.execute("SELECT key FROM trials WHERE status != 'ok'")
        ]

    if not dry_run:
        with conn:
            _delete_in_batches(conn, "DELETE FROM curves WHERE key = ?", curve_keys)
            _delete_in_batches(conn, "DELETE FROM scalars WHERE key = ?", failed_keys)
            _delete_in_batches(conn, "DELETE FROM trials WHERE key = ?", failed_keys)

    return {
        "curves_removed": len(curve_keys),
        "bytes_freed": freed,
        "trials_removed": len(failed_keys),
        "dry_run": dry_run,
    }


def compact(store: TrialStore) -> dict:
    """Reclaim free space left by deletions.

    Parameters
    ----------
    store
        Open trial store.

    Returns
    -------
    dict
        File size before and after, in bytes.
    """
    before = _file_bytes(store.path)
    store.connection.execute("VACUUM")
    return {"before_bytes": before, "after_bytes": _file_bytes(store.path)}


def describe(store: TrialStore) -> str:
    """Render :func:`stats` as a short human-readable report.

    Parameters
    ----------
    store
        Open trial store.

    Returns
    -------
    str
    """
    data = stats(store)
    status_line = ", ".join(
        f"{name} {count}" for name, count in sorted(data["by_status"].items())
    ) or "none"
    lines = [
        f"store        {data['path']}",
        f"trials       {data['trials']} ({status_line})",
        f"parameters   {len(data['parameters'])}: {', '.join(data['parameters'])}",
        f"loss range   {_number(data['loss_min'])} to {_number(data['loss_max'])}"
        f"  ({data['with_loss']} scored)",
        f"curves       {data['curve_rows']} rows, {_size(data['curve_bytes'])}",
        f"file size    {_size(data['file_bytes'])}",
        f"solver time  {data['solver_seconds'] / 3600.0:.2f} hours",
    ]
    return "\n".join(lines)


def _delete_in_batches(conn, sql: str, keys: list[str], batch: int = 500) -> None:
    """Execute a keyed delete in chunks to keep statements small."""
    for start in range(0, len(keys), batch):
        conn.executemany(sql, [(key,) for key in keys[start : start + batch]])


def _bytes_for(conn, keys: list[str], batch: int = 500) -> int:
    """Sum the stored size of the curves belonging to the given keys."""
    total = 0
    for start in range(0, len(keys), batch):
        chunk = keys[start : start + batch]
        placeholders = ",".join("?" * len(chunk))
        row = conn.execute(
            f"SELECT COALESCE(SUM(LENGTH(data)), 0) AS n FROM curves "
            f"WHERE key IN ({placeholders})",
            chunk,
        ).fetchone()
        total += int(row["n"])
    return total


def _file_bytes(path: Path) -> int:
    """Total size of the database and its write-ahead log."""
    total = 0
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.is_file():
            total += candidate.stat().st_size
    return total


def _size(num_bytes: float | None) -> str:
    """Format a byte count in human units."""
    value = float(num_bytes or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _number(value: float | None) -> str:
    """Format an optional number for the report."""
    return "n/a" if value is None else f"{value:.6g}"


def export_json(store: TrialStore, path: str | Path) -> Path:
    """Write the store's statistics to a JSON file.

    Parameters
    ----------
    store
        Open trial store.
    path
        Destination file.

    Returns
    -------
    pathlib.Path
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats(store), indent=2, default=str), encoding="utf-8")
    return path
