"""Reading a trial back without having to look its key up first.

The common question after a search is about the best trial: its curve, its
parameters. Every lookup therefore defaults to that trial, and these checks
make sure the default really is the lowest loss successful one, and that an
empty cache says so rather than failing somewhere deeper.
"""

from __future__ import annotations

import numpy as np
import pytest

from ddfit import results
from ddfit.store import TrialRecord, TrialStore
from ddfit.units import UnitTable

NAMES = ("mu_n", "W_L")


class FakeSpace:
    """Maps a normalised point straight to named physical values."""

    def resolved_values(self, u):
        return {"BHJ.mu_n": float(u[0]) * 1e-7, "simulation_setup.W_L": 4.0 + float(u[1])}


class FakeStudy:
    """The three attributes the result readers use."""

    def __init__(self, store):
        self.store = store
        self.space = FakeSpace()
        self.units = UnitTable({"mu_n": "m^2/Vs", "W_L": "eV"})


def _record(index: int, loss: float, status: str = "ok") -> TrialRecord:
    u = np.array([0.1 * (index + 1), 0.2])
    voltage = np.linspace(-1.0, 1.0, 5)
    return TrialRecord(
        key=f"{index:064x}", u=u, physical=u, status=status,
        exit_code=0 if status == "ok" else 91, wall_s=1.0, loss=loss,
        loss_terms={}, loss_hash="cfg",
        curves={"Vext": voltage, "Jext": voltage * loss} if status == "ok" else {},
        scalars={},
    )


@pytest.fixture
def study(tmp_path):
    with TrialStore(tmp_path / "trials.db", param_names=NAMES) as store:
        for index, loss in enumerate([3.0, 1.5, 2.0]):
            store.put(_record(index, loss))
        store.put(_record(9, 0.1, status="failed"))
        store.flush()
        yield FakeStudy(store)


def test_the_default_trial_is_the_lowest_loss_success(study):
    """A failure carries no curve, so it must never be the default."""
    assert results.best_key(study) == f"{1:064x}"


def test_lookups_default_to_the_best_trial(study):
    curves = results.curves_frame(study)
    assert curves["Jext"].to_numpy() == pytest.approx(np.linspace(-1, 1, 5) * 1.5)
    assert results.parameters_of(study)["BHJ.mu_n"] == pytest.approx(2e-8)


def test_the_parameter_table_carries_units(study):
    table = results.parameter_table(study)

    assert list(table.columns) == ["value", "unit"]
    assert table.loc["simulation_setup.W_L", "unit"] == "eV"
    assert table.loc["BHJ.mu_n", "value"] == pytest.approx(2e-8)


def test_an_empty_cache_says_to_run_the_search(tmp_path):
    with TrialStore(tmp_path / "empty.db", param_names=NAMES) as store:
        with pytest.raises(ValueError, match="run fit first"):
            results.best_key(FakeStudy(store))
