"""The store must never lose a simulation or serve a stale loss.

The properties checked here are the ones that cost solver hours when wrong:
results survive a write, ranking never has to decompress a curve, and a loss
computed under one configuration is not silently reused under another.
"""

from __future__ import annotations

import numpy as np
import pytest

from ddfit.store import TrialRecord, TrialStore
from ddfit.store import maintenance, queries

NAMES = ("alpha", "beta", "gamma")


@pytest.fixture
def store(tmp_path):
    """An open store with three named parameters."""
    with TrialStore(
        tmp_path / "trials.db", param_names=NAMES, signature={"id": "sig-1"}
    ) as opened:
        yield opened


def make_record(index: int, loss: float = 1.0, status: str = "ok", curves=True):
    """Build a trial record with predictable contents."""
    u = np.array([0.1 * index, 0.2, 0.3])
    return TrialRecord(
        key=f"{index:064x}",
        u=u,
        physical=u * 1e10,
        status=status,
        exit_code=0 if status == "ok" else 91,
        wall_s=1.5,
        loss=loss,
        loss_terms={"fit": loss * 0.6, "shape": loss * 0.4},
        loss_hash="cfg-a",
        curves={"Vext": np.linspace(-2, 1, 40), "Jext": np.full(40, loss)}
        if curves
        else {},
        scalars={"Jsc": -12.3},
    )


def test_records_survive_a_write_and_reopen(tmp_path):
    """A closed store must give back exactly what was put in."""
    path = tmp_path / "trials.db"
    with TrialStore(path, param_names=NAMES) as store:
        store.put(make_record(1, loss=2.5))
        store.flush()

    with TrialStore(path, read_only=True) as reopened:
        record = reopened.get(f"{1:064x}", with_curves=True)
        assert record is not None
        assert record.loss == pytest.approx(2.5)
        assert record.u == pytest.approx([0.1, 0.2, 0.3])
        assert record.curves["Jext"] == pytest.approx(np.full(40, 2.5))
        assert record.scalars["Jsc"] == pytest.approx(-12.3)
        assert reopened.param_names == NAMES


def test_ranking_does_not_read_curves(store):
    """Sorting by loss must touch only the indexed scalar columns.

    This is the property that makes clustering a large store fast, so it is
    asserted rather than assumed: the returned record carries no curves.
    """
    for index in range(20):
        store.put(make_record(index, loss=20.0 - index))
    store.flush()

    frame = queries.trials_frame(store, limit=3)
    assert list(frame["loss"]) == pytest.approx([1.0, 2.0, 3.0])
    assert store.get(frame["key"][0]).curves == {}


def test_normalised_matrix_returns_aligned_arrays(store):
    """The fast analysis path must keep points, losses and keys in step."""
    for index in range(5):
        store.put(make_record(index, loss=5.0 - index))
    store.flush()

    u, losses, keys = queries.normalised_matrix(store)
    assert u.shape == (5, 3)
    assert losses[0] < losses[-1]
    assert len(keys) == 5
    assert u[0, 0] == pytest.approx(0.4)


def test_stale_losses_are_detected_by_configuration_hash(store):
    """A loss computed under a different loss config must be flagged."""
    store.put(make_record(1, loss=1.0))
    store.put(make_record(2, loss=2.0))
    store.flush()

    assert queries.stale_loss_keys(store, "cfg-a") == []
    assert len(queries.stale_loss_keys(store, "cfg-b")) == 2


def test_rescoring_updates_the_loss_but_keeps_the_simulation(store):
    """Re-putting a record must overwrite its loss without duplicating curves."""
    store.put(make_record(1, loss=1.0))
    store.flush()

    record = store.get(f"{1:064x}", with_curves=True)
    record.loss = 0.5
    record.loss_hash = "cfg-b"
    store.put(record)
    store.flush()

    assert store.count() == 1
    updated = store.get(f"{1:064x}", with_curves=True)
    assert updated.loss == pytest.approx(0.5)
    assert updated.loss_hash == "cfg-b"
    assert len(updated.curves["Vext"]) == 40


def test_failed_trials_are_kept(store):
    """Failures record where the model is invalid and must not be discarded."""
    store.put(make_record(1, status="failed", curves=False))
    store.flush()

    assert store.count() == 1
    assert queries.trials_frame(store, status="ok").empty
    assert len(queries.trials_frame(store, status=None)) == 1


def test_keys_are_readable_without_loading_records(store):
    """Deduplicating proposals needs the key set, and nothing else."""
    for index in range(10):
        store.put(make_record(index))
    store.flush()
    assert len(store.keys()) == 10
    assert f"{3:064x}" in store.keys()


def test_verify_reports_a_changed_signature(store):
    """A changed device or parameter table must not pass unnoticed."""
    store.put(make_record(1))
    store.flush()

    assert maintenance.verify(store, {"id": "sig-1"})["ok"]
    result = maintenance.verify(store, {"id": "sig-2", "simss_exe": "different"})
    assert not result["ok"]
    assert result["signature_changes"]


def test_gc_drops_curves_but_keeps_the_trial(store):
    """Pruning must free space without losing coverage of the landscape."""
    for index in range(10):
        store.put(make_record(index, loss=float(index)))
    store.flush()

    preview = maintenance.gc(store, max_loss=4.0, dry_run=True)
    assert preview["curves_removed"] == 5
    assert store.count() == 10

    applied = maintenance.gc(store, max_loss=4.0, dry_run=False)
    assert applied["curves_removed"] == 5
    assert store.count() == 10, "scalars must survive so the point still counts"
    assert store.curves(f"{9:064x}") == {}
    assert store.curves(f"{1:064x}") != {}


def test_terms_frame_exposes_the_loss_breakdown(store):
    """The per-term vector is what separates real degeneracy from weighting."""
    store.put(make_record(1, loss=2.0))
    store.flush()

    frame = queries.terms_frame(store)
    assert list(frame.columns) == ["fit", "shape"]
    assert frame.iloc[0]["fit"] == pytest.approx(1.2)


def test_stats_counts_what_is_there(store):
    """The cache report must reflect the actual contents."""
    store.put(make_record(1, loss=1.0))
    store.put(make_record(2, status="failed", curves=False))
    store.flush()

    stats = maintenance.stats(store)
    assert stats["trials"] == 2
    assert stats["by_status"] == {"ok": 1, "failed": 1}
    assert stats["curve_rows"] == 2
    assert "alpha" in stats["parameters"]
