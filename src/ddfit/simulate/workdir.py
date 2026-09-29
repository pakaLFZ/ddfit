"""Stage one shared working directory per study, once.

The historical runner copied the whole ``data/`` directory — 33 files and
1.6 MB including optical n,k data — into a fresh UUID folder for every single
evaluation. Nothing about that was necessary. SIMsalabim resolves file-path
parameters against whatever they say, and accepts every parameter as a
command-line override, so one directory holding the four small ``.txt`` files
with absolute n,k paths serves every run in the study.

Two settings are forced during staging because they are unsafe when many
processes share a directory:

``autoTidy``
    SimSS rewrites its own setup file when this is on, which races.
``varFile``
    Defaults to writing ``Var.dat`` per run; unnecessary during a search and
    by far the largest output.

Staging itself is done under a lock. Every worker process calls
:meth:`WorkDir.prepare`, and on a study whose directory is not yet staged they
all call it at the same moment. Staging is not idempotent *while it runs* — a
file is copied and then rewritten — so without the lock a worker reads a file
another worker has just truncated, writes the nothing it read back, and every
evaluation in the study then fails with exit 90.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from ddfit.config.schema import SimConfig
from ddfit.config.signature import hash_directory
from ddfit.simulate import devpar

PATH_PARAMETERS = (
    "nkSubstrate",
    "nkTCO",
    "nkBE",
    "nkLayer",
    "spectrum",
    "intTrapFile",
    "bulkTrapFile",
    "expJV",
)
"""Parameters whose value is a file path and must survive the move."""

NOT_A_PATH = {"none", "", "auto"}
STAMP_NAME = ".stage.json"
LOCK_NAME = ".stage.lock"
OUTPUT_SUBDIR = "out"
LOCK_TIMEOUT = 120.0
"""Seconds to wait for another process to finish staging before assuming it
died and taking the lock. Staging copies four small text files, so anything
near this is a crash, not slow work."""


class StagingError(RuntimeError):
    """Raised when a study's working directory cannot be prepared."""


@contextmanager
def _staging_lock(root: Path):
    """Hold an exclusive lock on one run directory while staging it.

    Callers re-check the stamp once inside, so the processes that queued
    behind the one that did the work simply find it done and return.

    A lock file left behind by a process that was killed would otherwise stop
    every future run, so one older than :data:`LOCK_TIMEOUT` is taken over.
    """
    path = root / LOCK_NAME
    deadline = time.monotonic() + LOCK_TIMEOUT
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError) as exc:
            # Windows reports a lock file that another process is in the
            # middle of deleting as PermissionError, not as existing; both
            # mean someone else holds or has just released the lock. A
            # PermissionError that outlasts the timeout is a directory that
            # cannot be written at all.
            if time.monotonic() > deadline and isinstance(exc, PermissionError):
                raise StagingError(f"cannot create {path}: {exc}") from exc
            if _is_stale(path) or time.monotonic() > deadline:
                path.unlink(missing_ok=True)
            else:
                time.sleep(0.05)
    try:
        os.write(handle, str(os.getpid()).encode("ascii"))
        os.close(handle)
        yield
    finally:
        path.unlink(missing_ok=True)


def _is_stale(path: Path) -> bool:
    """Report whether a lock file is old enough to have been abandoned."""
    try:
        return time.time() - path.stat().st_mtime > LOCK_TIMEOUT
    except OSError:
        return False


class WorkDir:
    """The shared, pre-staged run directory for one study.

    Parameters
    ----------
    sim
        Simulation paths and solver settings from the study config.
    """

    def __init__(self, sim: SimConfig) -> None:
        self._sim = sim
        self._root = Path(sim.work_dir)

    @property
    def root(self) -> Path:
        """Directory that SIMsalabim runs in."""
        return self._root

    @property
    def output_dir(self) -> Path:
        """Directory holding per-run output files."""
        return self._root / OUTPUT_SUBDIR

    @property
    def setup_path(self) -> Path:
        """Staged copy of the simulation setup file."""
        return self._root / self._sim.setup_file

    def prepare(self, force: bool = False) -> Path:
        """Stage the working directory if it is missing or out of date.

        Parameters
        ----------
        force
            Re-stage even when the stamp matches the current ``data/``.

        Returns
        -------
        pathlib.Path
            The staged directory.

        Raises
        ------
        StagingError
            If the source data directory or setup file is missing.
        """
        data_dir = Path(self._sim.data_dir)
        if not data_dir.is_dir():
            raise StagingError(f"data directory not found: {data_dir}")

        current = hash_directory(data_dir, skip_suffixes=(".csv", ".png", ".py"))
        if not force and self._stamp() == current:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            return self._root

        self._root.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Every worker process calls this, and on a cold study they all call
        # it at once. Staging is not idempotent while it runs -- a file is
        # copied, then rewritten -- so a second process reading it midway
        # stages nonsense and the whole study fails identically with exit 90.
        # One process does the work; the rest wait and then find the stamp.
        with _staging_lock(self._root):
            if force or self._stamp() != current:
                self._copy_parameter_files(data_dir)
                self._absolutise_paths(data_dir)
                self._force_safe_defaults()
                self._write_stamp(current)
        return self._root

    def output_paths(self, key: str) -> dict[str, str]:
        """Build unique output file arguments for one run.

        Every run in the study shares this directory, so each must write to
        its own files.

        Note that ``-varFile none`` does **not** suppress the internal-variable
        output in SimSS: the ``'none'`` sentinel is honoured only by ZimT
        (``Units/DDRoutines.pas:625``), while SimSS decides from
        ``outputRatio`` (``SimSS/simss.pas:692``). Passing ``none`` therefore
        creates a file literally called ``none``, which every concurrent run
        then writes to at once. So the var file always gets a unique name
        here, and suppression is done with ``outputRatio`` in
        :meth:`output_args`.

        Parameters
        ----------
        key
            Trial key; only its first 16 characters are used, which is ample
            for uniqueness within a study and keeps path lengths short.

        Returns
        -------
        dict[str, str]
            Flag name to relative path, e.g. ``{"-JVFile": "out/ab12.JV.dat"}``.
        """
        stem = f"{OUTPUT_SUBDIR}/{key[:16]}"
        return {
            "-JVFile": f"{stem}.JV.dat",
            "-scParsFile": f"{stem}.scPars.dat",
            "-logFile": f"{stem}.log.txt",
            "-varFile": f"{stem}.Var.dat",
        }

    def output_args(self, key: str) -> dict[str, str]:
        """Output arguments for one run, including variable-output control.

        Parameters
        ----------
        key
            Trial key.

        Returns
        -------
        dict[str, str]
            The paths from :meth:`output_paths` plus ``-outputRatio``, set to
            zero when the internal-variable file is not wanted. Writing it is
            the single largest cost of a run and it is not needed to score a
            fit.
        """
        args = self.output_paths(key)
        args["-outputRatio"] = "0" if not self.store_var else str(self._sim.output_ratio)
        return args

    @property
    def store_var(self) -> bool:
        """Whether runs should write the internal-variable file."""
        return self._sim.var_file.strip().lower() not in NOT_A_PATH

    def cleanup(self, key: str) -> None:
        """Delete the output files belonging to one run.

        Parameters
        ----------
        key
            Trial key whose outputs should be removed.
        """
        for value in self.output_paths(key).values():
            (self._root / value).unlink(missing_ok=True)

    def _copy_parameter_files(self, data_dir: Path) -> None:
        """Copy the setup and layer files, and nothing else."""
        setup_source = data_dir / self._sim.setup_file
        if not setup_source.is_file():
            raise StagingError(f"setup file not found: {setup_source}")

        for source in sorted(data_dir.glob("*.txt")):
            shutil.copy2(source, self._root / source.name)

    def _absolutise_paths(self, data_dir: Path) -> None:
        """Rewrite file-path parameters to absolute paths into ``data/``.

        This is what lets the optical n,k files stay where they are instead of
        being copied for every run.
        """
        nk_dir = Path(self._sim.nk_data_dir)
        for staged in sorted(self._root.glob("*.txt")):
            values = devpar.read_values(staged)
            updates = {}
            for name in PATH_PARAMETERS:
                raw = values.get(name)
                if raw is None or raw.strip().lower() in NOT_A_PATH:
                    continue
                resolved = self._resolve_data_path(raw.strip(), data_dir, nk_dir)
                if resolved is not None:
                    updates[name] = resolved.as_posix()
            if updates:
                devpar.write_values(staged, updates)

    def _force_safe_defaults(self) -> None:
        """Disable setup rewriting and heavy output in the staged setup file.

        ``autoTidy`` makes SimSS rewrite the setup file it just read, which
        races when many processes share a directory. ``outputRatio`` of zero
        suppresses the internal-variable file, the largest output a run makes.
        """
        updates = {"autoTidy": "0"}
        if not self.store_var:
            updates["outputRatio"] = "0"
        devpar.write_values(self.setup_path, updates)

    @staticmethod
    def _resolve_data_path(raw: str, data_dir: Path, nk_dir: Path) -> Path | None:
        """Resolve a parameter file path against the data then the nk directory."""
        candidate = Path(raw)
        if candidate.is_absolute():
            return candidate
        for base in (data_dir, nk_dir):
            resolved = (base / candidate).resolve()
            if resolved.is_file():
                return resolved
        return None

    def _stamp(self) -> str | None:
        """Read the hash recorded at the last successful staging."""
        path = self._root / STAMP_NAME
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("data_dir")
        except (OSError, json.JSONDecodeError):
            return None

    def _write_stamp(self, data_hash: str) -> None:
        """Record what was staged so the next run can skip the work."""
        payload = {
            "data_dir": data_hash,
            "source": str(self._sim.data_dir),
            "setup_file": self._sim.setup_file,
        }
        (self._root / STAMP_NAME).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
