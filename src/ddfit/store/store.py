"""Persistent trial store backed by a single SQLite file.

One file per study, write-ahead logging on, and exactly one writer: a
background thread owned by the parent process. Worker processes never touch
the database. They return results through the pool, the parent queues them,
and the writer batches the inserts. That removes any question of concurrent
writers fighting over the file, and removes the double serialisation of the
old design, which pickled every record once to ship it to a writer process
and again to write it.
"""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
from pathlib import Path

from ddfit.store.record import TrialRecord, decode_array, decode_vector
from ddfit.store.sql import (
    INSERT_CURVE,
    INSERT_SCALAR,
    INSERT_TRIAL,
    curve_rows,
    scalar_rows,
    trial_row,
)

SCHEMA_VERSION = 1
SCHEMA_PATH = Path(__file__).with_name("schema.sql")
BATCH_SIZE = 64
FLUSH_TIMEOUT_S = 0.25
_SENTINEL = object()


class StoreError(RuntimeError):
    """Raised when the store cannot be opened or written."""


def suggest_store_path(base: Path, param_names: tuple[str, ...]) -> Path:
    """Name a store file for one particular set of fitted parameters.

    Deterministic, so re-running the same constrained study reuses its cache
    instead of starting a third one.

    Parameters
    ----------
    base
        The study's configured store path.
    param_names
        Fitted parameter names, in search order.

    Returns
    -------
    pathlib.Path
        Sibling of ``base`` carrying the parameter count and a short digest.
    """
    import hashlib
    import re

    digest = hashlib.sha256("\x00".join(param_names).encode("utf-8")).hexdigest()[:6]
    base = Path(base)
    # Strip a suffix this function added earlier, so suggesting a path from an
    # already-suggested store does not accumulate segments.
    stem = re.sub(r"-\d+p-[0-9a-f]{6}$", "", base.stem)
    return base.with_name(f"{stem}-{len(param_names)}p-{digest}{base.suffix}")


class TrialStore:
    """Read and write evaluated trials for one study.

    Parameters
    ----------
    path
        Path to the SQLite file. Parent directories are created.
    param_names
        Active parameter names, in search order. Recorded in ``meta`` and used
        to size decoded parameter vectors.
    signature
        Study signature to store on first open and compare against on reopen.
    read_only
        Open without starting the writer thread.
    """

    def __init__(
        self,
        path: str | Path,
        param_names: tuple[str, ...] = (),
        signature: dict | None = None,
        read_only: bool = False,
    ) -> None:
        self.path = Path(path)
        self.param_names = tuple(param_names)
        self._read_only = read_only
        self._queue: queue.Queue = queue.Queue()
        self._writer: threading.Thread | None = None
        self._connection: sqlite3.Connection | None = None
        self._lock = threading.Lock()
        self._pending = 0
        self._open(signature)

    # -- lifecycle ---------------------------------------------------------

    def _open(self, signature: dict | None) -> None:
        """Create or attach to the database and start the writer thread."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._connection = sqlite3.connect(
                self.path, check_same_thread=False, timeout=30.0
            )
        except sqlite3.Error as exc:
            raise StoreError(f"cannot open store {self.path}: {exc}") from exc

        self._connection.row_factory = sqlite3.Row
        self._connection.executescript(
            "PRAGMA journal_mode=WAL;"
            "PRAGMA synchronous=NORMAL;"
            "PRAGMA foreign_keys=ON;"
        )
        self._connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        self._init_meta(signature)

        if not self._read_only:
            self._writer = threading.Thread(
                target=self._writer_loop, name="ddfit-store-writer", daemon=True
            )
            self._writer.start()

    def _init_meta(self, signature: dict | None) -> None:
        """Write schema and study metadata on first open."""
        self._check_param_names()
        updates = {"schema_version": str(SCHEMA_VERSION)}
        if self.param_names:
            updates["param_names"] = json.dumps(list(self.param_names))
        if signature is not None:
            updates["signature"] = json.dumps(signature, default=str)
        with self._connection as conn:
            conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                list(updates.items()),
            )
        if not self.param_names:
            stored = self.meta("param_names")
            if stored:
                self.param_names = tuple(json.loads(stored))

    def _check_param_names(self) -> None:
        """Refuse to mix trials from two different search spaces.

        A trial's coordinates are stored as a bare vector whose meaning is
        the store's parameter list. Fixing a parameter shortens that vector,
        so appending such trials to an existing store would leave rows whose
        columns mean different things, and a later clustering would compare
        mobility against trap density without any error being raised. The
        store therefore holds one search space, and a differently constrained
        run needs its own file.
        """
        stored = self.meta("param_names")
        if not stored or not self.param_names:
            return
        previous = tuple(json.loads(stored))
        if previous == self.param_names:
            return

        removed = [name for name in previous if name not in self.param_names]
        added = [name for name in self.param_names if name not in previous]
        detail = []
        if removed:
            detail.append(f"no longer fitted: {', '.join(removed)}")
        if added:
            detail.append(f"newly fitted: {', '.join(added)}")
        raise StoreError(
            f"{self.path} holds trials for a different set of fitted "
            f"parameters ({len(previous)} then, {len(self.param_names)} now; "
            f"{'; '.join(detail) or 'order changed'}). Give this parameter "
            f"set its own store, for example:\n"
            f"    --store {suggest_store_path(self.path, self.param_names)}"
        )

    def close(self) -> None:
        """Flush pending writes, stop the writer and close the file."""
        if self._writer is not None:
            self._queue.put(_SENTINEL)
            self._writer.join(timeout=60.0)
            self._writer = None
        if self._connection is not None:
            self._connection.commit()
            self._connection.close()
            self._connection = None

    def __enter__(self) -> "TrialStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- metadata ----------------------------------------------------------

    def meta(self, key: str) -> str | None:
        """Read one metadata value.

        Parameters
        ----------
        key
            Metadata key, e.g. ``signature`` or ``param_names``.

        Returns
        -------
        str or None
        """
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else row["value"]

    def signature(self) -> dict | None:
        """Return the stored study signature, or None if absent."""
        raw = self.meta("signature")
        return None if raw is None else json.loads(raw)

    def set_meta(self, key: str, value: str) -> None:
        """Write one metadata value.

        Parameters
        ----------
        key
            Metadata key.
        value
            Value to store.
        """
        with self._conn as conn:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    # -- writing -----------------------------------------------------------

    def put(self, record: TrialRecord) -> None:
        """Queue a record for writing.

        Returns immediately; the writer thread performs the insert. Call
        :meth:`flush` when the data must be visible.

        Parameters
        ----------
        record
            Completed trial.
        """
        if self._read_only:
            raise StoreError("store opened read-only")
        with self._lock:
            self._pending += 1
        self._queue.put(record)

    def flush(self, timeout: float = 120.0) -> None:
        """Block until every queued record has been written.

        Parameters
        ----------
        timeout
            Seconds to wait before giving up.

        Raises
        ------
        StoreError
            If the queue does not drain within ``timeout``.
        """
        if self._read_only:
            return
        deadline = threading.Event()
        waited = 0.0
        while True:
            with self._lock:
                if self._pending == 0:
                    return
            if waited >= timeout:
                raise StoreError(f"store did not flush within {timeout:.0f} s")
            deadline.wait(0.05)
            waited += 0.05

    def _writer_loop(self) -> None:
        """Drain the queue in batches until the sentinel arrives."""
        batch: list[TrialRecord] = []
        while True:
            try:
                item = self._queue.get(timeout=FLUSH_TIMEOUT_S)
            except queue.Empty:
                self._commit(batch)
                batch = []
                continue

            if item is _SENTINEL:
                self._commit(batch)
                return

            batch.append(item)
            if len(batch) >= BATCH_SIZE:
                self._commit(batch)
                batch = []

    def _commit(self, batch: list[TrialRecord]) -> None:
        """Insert one batch inside a single transaction."""
        if not batch:
            return
        try:
            with self._conn as conn:
                conn.executemany(INSERT_TRIAL, [trial_row(r) for r in batch])
                conn.executemany(INSERT_CURVE, curve_rows(batch))
                conn.executemany(INSERT_SCALAR, scalar_rows(batch))
        finally:
            with self._lock:
                self._pending -= len(batch)

    # -- reading -----------------------------------------------------------

    def has(self, key: str) -> bool:
        """Return True when a trial with this key is already stored."""
        row = self._conn.execute(
            "SELECT 1 FROM trials WHERE key = ? LIMIT 1", (key,)
        ).fetchone()
        return row is not None

    def keys(self) -> set[str]:
        """Return every stored trial key.

        Reads the primary-key index only, so this stays fast as the store
        grows and never decompresses a curve.
        """
        return {
            row["key"] for row in self._conn.execute("SELECT key FROM trials")
        }

    def count(self) -> int:
        """Return the number of stored trials."""
        return int(self._conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0])

    def get(self, key: str, with_curves: bool = False) -> TrialRecord | None:
        """Load one trial.

        Parameters
        ----------
        key
            Trial key.
        with_curves
            Also decompress and attach the simulated curves.

        Returns
        -------
        TrialRecord or None
        """
        row = self._conn.execute(
            "SELECT * FROM trials WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None

        record = TrialRecord(
            key=row["key"],
            u=decode_vector(row["u"]),
            physical=decode_vector(row["p"]),
            status=row["status"],
            exit_code=row["exit_code"],
            wall_s=row["wall_s"] or 0.0,
            loss=row["loss"],
            loss_terms=json.loads(row["loss_terms"]) if row["loss_terms"] else {},
            loss_hash=row["loss_hash"],
            phase=row["phase"] or "",
            source=row["source"] or "",
            signature_id=row["signature_id"] or "",
            error=row["error"],
            created_at=row["created_at"],
        )
        if with_curves:
            record.curves = self.curves(key)
            record.scalars = self.scalars(key)
        return record

    def curves(self, key: str) -> dict:
        """Load the simulated curves of one trial.

        Parameters
        ----------
        key
            Trial key.

        Returns
        -------
        dict[str, numpy.ndarray]
            Empty when the trial stored no curves.
        """
        rows = self._conn.execute(
            "SELECT name, data FROM curves WHERE key = ?", (key,)
        ).fetchall()
        return {row["name"]: decode_array(row["data"]) for row in rows}

    def scalars(self, key: str) -> dict[str, float]:
        """Load the solar-cell parameters of one trial.

        Parameters
        ----------
        key
            Trial key.

        Returns
        -------
        dict[str, float]
        """
        rows = self._conn.execute(
            "SELECT name, value FROM scalars WHERE key = ?", (key,)
        ).fetchall()
        return {row["name"]: row["value"] for row in rows}

    @property
    def connection(self) -> sqlite3.Connection:
        """The underlying connection, for query helpers."""
        return self._conn

    @property
    def _conn(self) -> sqlite3.Connection:
        """Return the open connection or explain that the store is closed."""
        if self._connection is None:
            raise StoreError("store is closed")
        return self._connection
