"""The search loop: keep every worker busy, cache everything, never lose work.

Two properties matter more than the choice of optimiser.

It is **steady state**. Solver runs on this problem take anywhere from one to
fifteen seconds, so a generational loop that waits for a whole batch leaves
most workers idle most of the time. Here a finished result is told to the
optimiser and a replacement is dispatched immediately.

It is **interruptible**. Every result is queued to the store as it arrives, so
stopping a run with Ctrl-C costs at most the handful of simulations still in
flight. A long search is meant to be stoppable and resumable without
ceremony.

It also **survives its own worker pool dying**, which on Windows happens
occasionally after a pool has been running for a while. That used to end the
run, quietly, with a best answer computed from whatever fraction of the budget
had been spent. The pool is rebuilt instead, and the points that were in
flight are re-run rather than recorded as failures: an infrastructure fault is
not evidence that a region of the parameter space is unphysical, and feeding
it to the optimiser as though it were steers the search away from good
answers.
"""

from __future__ import annotations

import signal
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field

import numpy as np

from ddfit.config.schema import StudyConfig
from ddfit.evaluate import worker_evaluate, worker_init
from ddfit.optimise.de_niching import FAILED_LOSS
from ddfit.simulate.results import explain_exit
from ddfit.space import ParameterSpace
from ddfit.store.record import TrialRecord
from ddfit.store.store import TrialStore


@dataclass(repr=False)
class SearchProgress:
    """Running totals for one search.

    Attributes
    ----------
    evaluated
        Points sent to the solver.
    cached
        Points answered from the store without simulating.
    failed
        Points the solver could not evaluate, usually unphysical parameters.
    best_loss
        Lowest loss seen in this search.
    best_u
        Where that loss was found.
    solver_seconds
        Total solver time consumed.
    interrupted
        True when the run stopped early on a keyboard interrupt.
    """

    evaluated: int = 0
    cached: int = 0
    failed: int = 0
    best_loss: float = float("inf")
    best_u: np.ndarray | None = None
    solver_seconds: float = 0.0
    interrupted: bool = False
    history: list[float] = field(default_factory=list)
    failure_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        """Points accounted for, simulated or cached."""
        return self.evaluated + self.cached

    @property
    def valid_fraction(self) -> float:
        """Share of points the solver could actually evaluate."""
        return 1.0 - self.failed / self.total if self.total else 0.0

    def summary(self) -> str:
        """One-line description of the outcome."""
        best = "none" if not np.isfinite(self.best_loss) else f"{self.best_loss:.6g}"
        parts = [
            f"{self.total} points ({self.evaluated} simulated, {self.cached} cached)",
            f"{self.failed} failed ({self.valid_fraction:.0%} usable)",
            f"best loss {best}",
            f"{self.solver_seconds / 3600:.2f} solver hours",
        ]
        if self.interrupted:
            parts.append("stopped early")
        return ", ".join(parts)

    def __repr__(self) -> str:
        """Summarise the run.

        The generated dataclass repr printed ``history`` in full, which on a
        finished search is a thousand floats across a notebook. The fields
        are all still there to be read; what is shown is the answer.
        """
        return f"SearchProgress({self.summary()})"

    def _repr_html_(self) -> str:
        return f"<pre>{self.summary()}</pre>"

    def failure_report(self) -> str:
        """Explain why points failed, most common first.

        A high failure rate is normal on this model and usually means the
        bounds admit unphysical combinations, not that anything is broken.

        Returns
        -------
        str
            Empty when nothing failed.
        """
        if not self.failure_reasons:
            return ""
        ordered = sorted(self.failure_reasons.items(), key=lambda kv: -kv[1])
        lines = [f"  {count:>6}  {reason}" for reason, count in ordered]
        return "why points failed:\n" + "\n".join(lines)


class SearchDriver:
    """Runs an ask-and-tell optimiser against a pool of solver processes.

    Parameters
    ----------
    config
        Loaded study configuration.
    space
        Parameter space, used in the parent to compute trial keys.
    store
        Open trial store. Results are queued to it as they arrive.
    signature_id
        Study signature stamped onto every record.
    n_parallel
        How many solver processes to keep busy.
    store_curves
        Whether workers return simulated curves for storage.
    """

    def __init__(
        self,
        config: StudyConfig,
        space: ParameterSpace,
        store: TrialStore,
        signature_id: str = "",
        n_parallel: int = 8,
        store_curves: bool = True,
    ) -> None:
        self._config = config
        self._space = space
        self._store = store
        self._signature_id = signature_id
        self._n_parallel = max(1, int(n_parallel))
        self._store_curves = bool(store_curves)
        self._known: set[str] = set()
        self._worker_errors = 0
        self._succeeded = 0

    def run(
        self,
        optimiser,
        budget: int,
        phase: str = "search",
        progress_callback=None,
        reuse_cache: bool = True,
    ) -> SearchProgress:
        """Evaluate ``budget`` points proposed by an optimiser.

        Parameters
        ----------
        optimiser
            Any object implementing :class:`ddfit.optimise.protocols.Optimiser`.
        budget
            How many points to account for, cached ones included.
        phase
            Label recorded with each trial.
        progress_callback
            Called as ``callback(progress, record)`` after each result.
        reuse_cache
            Answer already-simulated points from the store instead of
            re-running them. Turning this off forces fresh simulations.

        Returns
        -------
        SearchProgress
        """
        progress = SearchProgress()
        if reuse_cache:
            self._known = self._store.keys()

        executor = self._new_executor()
        pending: dict[Future, tuple[np.ndarray, str]] = {}
        requeue: list[tuple[np.ndarray, str]] = []
        restarts = 0

        try:
            with _interrupt_guard() as stop:
                while progress.total < budget and not stop.requested:
                    if self._pool_broken(executor):
                        if restarts >= POOL_RESTART_LIMIT:
                            _warn(
                                f"worker pool died {restarts} times; stopping "
                                f"with the results collected so far"
                            )
                            break
                        restarts += 1
                        executor, pending, requeue = self._restart(
                            executor, pending, requeue, restarts
                        )
                        continue
                    self._fill(
                        executor, pending, requeue, optimiser, progress, budget,
                        phase, progress_callback,
                    )
                    if not pending:
                        break
                    done, _ = wait(
                        pending, timeout=0.5, return_when=FIRST_COMPLETED
                    )
                    for future in done:
                        point, source = pending.pop(future)
                        if not self._collect(
                            future, point, optimiser, progress, progress_callback
                        ):
                            requeue.append((point, source))
                progress.interrupted = stop.requested

                # Absorb whatever was still running when the loop ended. There
                # is no pool left to re-run anything on, so a point the pool
                # died under is recorded as failed rather than requeued.
                for future in list(pending):
                    point, _source = pending.pop(future)
                    self._collect(
                        future, point, optimiser, progress, progress_callback,
                        requeue_on_broken_pool=False,
                    )
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            self._store.flush()

        return progress

    def _new_executor(self) -> ProcessPoolExecutor:
        """Start a pool of worker processes for this study."""
        return ProcessPoolExecutor(
            max_workers=self._n_parallel,
            initializer=worker_init,
            initargs=(self._config, self._signature_id, self._store_curves),
        )

    def _restart(
        self,
        executor: ProcessPoolExecutor,
        pending: dict[Future, tuple[np.ndarray, str]],
        requeue: list[tuple[np.ndarray, str]],
        attempt: int,
    ) -> tuple[ProcessPoolExecutor, dict, list]:
        """Replace a dead pool, keeping the points that were in flight.

        A pool that dies mid-search used to end the run, which on a long
        study throws away most of the budget over an infrastructure fault
        that has nothing to do with the landscape. The points it was working
        on are re-dispatched rather than reported as failures: telling the
        optimiser that a point is unphysical when the pool simply died would
        steer the search away from a perfectly good region.
        """
        carried = list(requeue) + list(pending.values())
        _warn(
            f"worker pool died; restarting it (attempt {attempt} of "
            f"{POOL_RESTART_LIMIT}) and re-running {len(carried)} point(s)"
        )
        executor.shutdown(wait=False, cancel_futures=True)
        return self._new_executor(), {}, carried

    def _pool_broken(self, executor: ProcessPoolExecutor) -> bool:
        """Report whether the pool has died.

        Checked before each dispatch because the failure surfaces at submit
        time, not when a result is collected. A pool that dies before a
        single result arrives is a configuration fault rather than a
        transient one, so that case is raised instead of retried.
        """
        broken = getattr(executor, "_broken", False)
        if not broken:
            return False
        if self._succeeded == 0:
            raise WorkerStartupError(_startup_advice(RuntimeError(broken)))
        return True

    def _fill(
        self,
        executor: ProcessPoolExecutor,
        pending: dict,
        requeue: list[tuple[np.ndarray, str]],
        optimiser,
        progress: SearchProgress,
        budget: int,
        phase: str,
        callback,
    ) -> None:
        """Top the pool back up to its worker count.

        Points carried over from a pool that died go first: the optimiser is
        still waiting to be told about them, and they have already been
        counted against the budget.
        """
        while requeue and len(pending) < self._n_parallel:
            point, source = requeue.pop()
            future = executor.submit(worker_evaluate, (point.tolist(), phase, source))
            pending[future] = (point, source)

        while (
            len(pending) < self._n_parallel
            and progress.total + len(pending) < budget
            and not optimiser.done
        ):
            points = optimiser.ask(1)
            if len(points) == 0:
                return
            point = np.asarray(points[0], dtype=float)
            key = self._space.trial_key(point)

            if key in self._known:
                self._reuse(key, point, optimiser, progress, callback)
                continue

            self._known.add(key)
            future = executor.submit(
                worker_evaluate, (point.tolist(), phase, optimiser.name)
            )
            pending[future] = (point, optimiser.name)

    def _reuse(
        self,
        key: str,
        point: np.ndarray,
        optimiser,
        progress: SearchProgress,
        callback,
    ) -> None:
        """Answer a repeated proposal from the store instead of simulating."""
        record = self._store.get(key)
        if record is None or record.loss is None:
            self._known.discard(key)
            return
        progress.cached += 1
        self._absorb(record, point, optimiser, progress)
        if callback is not None:
            callback(progress, record)

    def _collect(
        self,
        future: Future,
        point: np.ndarray,
        optimiser,
        progress: SearchProgress,
        callback,
        requeue_on_broken_pool: bool = True,
    ) -> bool:
        """Handle one finished evaluation.

        Returns
        -------
        bool
            True when the point has been accounted for. False means the pool
            died under it and it should be re-dispatched once the pool is
            back, so the optimiser has not been told anything about it yet.
        """
        try:
            outcome = future.result()
        except BrokenProcessPool as exc:
            if requeue_on_broken_pool and self._succeeded > 0:
                return False
            self._record_worker_death(exc, point, optimiser, progress)
            return True
        except Exception as exc:
            # A worker dying is not the same as a point being unphysical, and
            # must not be recorded as one: that would feed the optimiser a
            # landscape made of infrastructure failures.
            self._record_worker_death(exc, point, optimiser, progress)
            return True

        self._worker_errors = 0
        self._succeeded += 1

        if isinstance(outcome, str):
            raise RuntimeError(outcome)

        progress.evaluated += 1
        progress.solver_seconds += outcome.wall_s
        self._store.put(outcome)
        self._absorb(outcome, point, optimiser, progress)
        if callback is not None:
            callback(progress, outcome)
        return True

    def _record_worker_death(
        self,
        exc: Exception,
        point: np.ndarray,
        optimiser,
        progress: SearchProgress,
    ) -> None:
        """Count a point whose worker died, when it cannot be re-run."""
        self._worker_errors += 1
        if self._worker_errors >= WORKER_ERROR_LIMIT and self._succeeded == 0:
            raise WorkerStartupError(_startup_advice(exc)) from exc

        optimiser.tell(point[None, :], np.array([FAILED_LOSS]))
        progress.failed += 1
        progress.evaluated += 1
        progress.failure_reasons["worker process died"] = (
            progress.failure_reasons.get("worker process died", 0) + 1
        )
        _warn(f"worker failed: {exc}")

    def _absorb(
        self,
        record: TrialRecord,
        point: np.ndarray,
        optimiser,
        progress: SearchProgress,
    ) -> None:
        """Feed a result back to the optimiser and update the running totals."""
        loss = FAILED_LOSS if record.loss is None else float(record.loss)
        if not record.ok:
            progress.failed += 1
            loss = max(loss, FAILED_LOSS)
            reason = explain_exit(record.exit_code)
            progress.failure_reasons[reason] = (
                progress.failure_reasons.get(reason, 0) + 1
            )

        optimiser.tell(point[None, :], np.array([loss]))
        progress.history.append(loss)
        if record.ok and loss < progress.best_loss:
            progress.best_loss = loss
            progress.best_u = point.copy()


POOL_RESTART_LIMIT = 12
"""How many times a dead worker pool is rebuilt before the run gives up.

On Windows a pool that has been running for a while occasionally dies with an
invalid-handle error from the queue it reads its work from. It has nothing to
do with the study, and ending the run over it discards most of the budget, so
the pool is simply rebuilt and the points it was working on are re-run. The
limit exists so a genuinely broken setup still stops instead of spinning.
"""

WORKER_ERROR_LIMIT = 3
"""Consecutive worker deaths, before any success, that mean something is wrong.

A few failures scattered through a long run are survivable. Every worker
dying before a single result arrives is not a property of the landscape; it
means the pool cannot start at all.
"""


class WorkerStartupError(RuntimeError):
    """Raised when no worker process could run a single evaluation."""


def _startup_advice(exc: Exception) -> str:
    """Explain the usual cause of a pool that cannot start.

    On Windows, worker processes re-import the calling script. A script that
    starts a search at module level therefore starts another search while
    being imported, and the pool dies. It is the most common way for a
    working study to fail on this platform, and the underlying exception
    never says so.
    """
    detail = str(exc).strip()
    reason = f"  underlying error: {detail}\n" if detail not in ("", "False", "True") else ""
    return (
        "no worker process could start, so nothing was simulated.\n"
        f"{reason}"
        "  On Windows, worker processes re-import the script that started them.\n"
        "  Put the call inside a main guard:\n\n"
        "      if __name__ == '__main__':\n"
        "          study.fit(...)\n\n"
        "  Notebooks and the 'ddfit' command line are unaffected."
    )


class _Stop:
    """Records that an interrupt was requested."""

    def __init__(self) -> None:
        self.requested = False


class _interrupt_guard:
    """Turn Ctrl-C into a clean stop rather than a lost run.

    The first interrupt asks the loop to finish what is in flight and save.
    A second one during shutdown behaves normally, so a wedged run can still
    be forced to quit.
    """

    def __init__(self) -> None:
        self._stop = _Stop()
        self._previous = None

    def __enter__(self) -> _Stop:
        def handler(signum, frame):
            if self._stop.requested and callable(self._previous):
                self._previous(signum, frame)
                return
            self._stop.requested = True
            _warn("stopping after the running simulations finish; results are saved")

        try:
            self._previous = signal.signal(signal.SIGINT, handler)
        except ValueError:
            self._previous = None  # not on the main thread
        return self._stop

    def __exit__(self, *exc_info) -> None:
        if self._previous is not None:
            try:
                signal.signal(signal.SIGINT, self._previous)
            except ValueError:
                pass


def _warn(message: str) -> None:
    """Print a short operational notice."""
    print(f"[ddfit] {message}", flush=True)
