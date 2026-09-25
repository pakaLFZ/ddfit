"""A search survives a worker pool that dies partway through.

On Windows a long-running pool occasionally dies with an invalid-handle
error from its own work queue. That is an infrastructure fault, not a
property of the parameter landscape, so the driver has to rebuild the pool
and re-run the points that were in flight. Reporting them as failures would
be worse than useless: it would teach the optimiser that a perfectly good
region is unphysical.

The pool here is a fake, so the test exercises the recovery logic without
starting a single process.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from ddfit.optimise import driver as driver_module
from ddfit.optimise.driver import SearchDriver, WorkerStartupError
from ddfit.store.record import TrialRecord


class FakeFuture:
    """A future that is already finished, with a result or an exception."""

    def __init__(self, outcome=None, error: Exception | None = None) -> None:
        self._outcome = outcome
        self._error = error

    def result(self):
        if self._error is not None:
            raise self._error
        return self._outcome


class FakeExecutor:
    """A pool that answers every submission, and may declare itself broken."""

    def __init__(self, break_after: int | None = None) -> None:
        self.break_after = break_after
        self.submitted: list[tuple] = []
        self.shutdown_calls = 0
        self._broken = False

    def submit(self, _function, payload):
        self.submitted.append(payload)
        point = np.asarray(payload[0], dtype=float)
        if self.break_after is not None and len(self.submitted) > self.break_after:
            self._broken = True
            return FakeFuture(error=driver_module.BrokenProcessPool("pool died"))
        return FakeFuture(outcome=_record(point, payload[1], payload[2]))

    def shutdown(self, wait=True, cancel_futures=False) -> None:
        self.shutdown_calls += 1


class FakeStore:
    """Enough of a trial store for the driver to write into."""

    def __init__(self) -> None:
        self.records: dict[str, TrialRecord] = {}

    def keys(self) -> set[str]:
        return set(self.records)

    def get(self, key: str):
        return self.records.get(key)

    def put(self, record: TrialRecord) -> None:
        self.records[record.key] = record

    def flush(self) -> None:
        pass


class FakeSpace:
    """Turns a point into a stable key, as the real space does."""

    @staticmethod
    def trial_key(point) -> str:
        raw = ",".join(f"{value:.12g}" for value in np.asarray(point).ravel())
        return hashlib.sha256(raw.encode()).hexdigest()[:32]


class CountingOptimiser:
    """Proposes fresh points and records everything it is told."""

    name = "fake"

    def __init__(self, dim: int = 2) -> None:
        self.dim = dim
        self.asked = 0
        self.told: list[tuple[np.ndarray, float]] = []

    @property
    def done(self) -> bool:
        return False

    def ask(self, n: int) -> np.ndarray:
        points = np.array(
            [[(self.asked + i) / 100.0] * self.dim for i in range(n)], dtype=float
        )
        self.asked += n
        return points

    def tell(self, points: np.ndarray, losses: np.ndarray) -> None:
        for point, loss in zip(np.atleast_2d(points), np.atleast_1d(losses)):
            self.told.append((point.copy(), float(loss)))


def _record(point: np.ndarray, phase: str, source: str) -> TrialRecord:
    """A successful trial for a point, with a loss that depends on it."""
    return TrialRecord(
        key=FakeSpace.trial_key(point),
        u=point,
        physical=point,
        status="ok",
        exit_code=0,
        wall_s=0.01,
        loss=1.0 + float(point[0]),
        loss_terms={},
        loss_hash="hash",
        curves={},
        scalars={},
        phase=phase,
        source=source,
        signature_id="sig",
        error=None,
    )


@pytest.fixture
def immediate_wait(monkeypatch):
    """Make the driver's wait() treat every pending future as finished."""

    def fake_wait(pending, timeout=None, return_when=None):
        return set(pending), set()

    monkeypatch.setattr(driver_module, "wait", fake_wait)


def _driver(n_parallel: int = 4) -> tuple[SearchDriver, FakeStore]:
    store = FakeStore()
    driver = SearchDriver(
        config=None,
        space=FakeSpace(),
        store=store,
        signature_id="sig",
        n_parallel=n_parallel,
    )
    return driver, store


def test_pool_that_dies_is_rebuilt_and_the_budget_is_finished(
    monkeypatch, immediate_wait
):
    """A pool dying partway through costs no budget and no failures."""
    driver, store = _driver()
    executors = [FakeExecutor(break_after=6), FakeExecutor()]
    made: list[FakeExecutor] = []

    def new_executor(self):
        pool = executors[len(made)] if len(made) < len(executors) else FakeExecutor()
        made.append(pool)
        return pool

    monkeypatch.setattr(SearchDriver, "_new_executor", new_executor)

    optimiser = CountingOptimiser()
    progress = driver.run(optimiser, budget=20, phase="search")

    assert len(made) >= 2, "the driver should have started a replacement pool"
    assert progress.total == 20
    assert progress.failure_reasons.get("worker process died", 0) == 0
    assert progress.failed == 0
    assert np.isfinite(progress.best_loss)
    assert len(store.records) == 20


def test_points_in_flight_when_the_pool_dies_are_re_run(monkeypatch, immediate_wait):
    """A point the pool died under is sent again, not scored as a failure."""
    driver, _store = _driver()
    executors = [FakeExecutor(break_after=6), FakeExecutor()]
    made: list[FakeExecutor] = []

    def new_executor(self):
        pool = executors[len(made)] if len(made) < len(executors) else FakeExecutor()
        made.append(pool)
        return pool

    monkeypatch.setattr(SearchDriver, "_new_executor", new_executor)

    optimiser = CountingOptimiser()
    driver.run(optimiser, budget=12, phase="search")

    losses = [loss for _point, loss in optimiser.told]
    assert len(optimiser.told) == 12
    assert all(
        loss < driver_module.FAILED_LOSS for loss in losses
    ), "no point should have been reported as failed"

    dropped = [tuple(payload[0]) for payload in made[0].submitted[6:]]
    re_run = {tuple(payload[0]) for payload in made[1].submitted}
    assert dropped, "the first pool should have died with points in flight"
    assert set(dropped) <= re_run, "every dropped point should have been re-run"


def test_a_pool_that_never_starts_is_still_an_error(monkeypatch, immediate_wait):
    """Dying before any result is a broken setup, not a transient fault."""
    driver, _store = _driver()

    def new_executor(self):
        return FakeExecutor(break_after=0)

    monkeypatch.setattr(SearchDriver, "_new_executor", new_executor)

    with pytest.raises(WorkerStartupError):
        driver.run(CountingOptimiser(), budget=10, phase="search")
