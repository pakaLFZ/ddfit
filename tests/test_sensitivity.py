"""Reading parameter influence off the cache.

The expensive part of this analysis is a gradient-boosted surrogate per
voltage, which is not what goes wrong. What goes wrong is quieter: a curve
resampled outside the voltages it was actually simulated at, or a correlation
taken against a column that never varied. Both produce a confident heatmap
about nothing, so both are checked here, with the surrogate left out.
"""

from __future__ import annotations

import numpy as np
import pytest

from ddfit.analyse.sensitivity import SensitivityReport, _pearson
from ddfit.store import TrialRecord, TrialStore
from ddfit.store.curves import sample_curves

NAMES = ("alpha", "beta", "gamma")


@pytest.fixture
def store(tmp_path):
    """Three trials whose stored curve is a known function of the parameters."""
    with TrialStore(tmp_path / "trials.db", param_names=NAMES) as opened:
        for index in range(3):
            voltage = np.linspace(-2.0, 1.0, 31)
            opened.put(
                TrialRecord(
                    key=f"{index:064x}",
                    u=np.array([0.25 * index, 0.5, 0.75]),
                    physical=np.array([1.0, 2.0, 3.0]),
                    status="ok",
                    exit_code=0,
                    wall_s=1.0,
                    loss=1.0 + index,
                    loss_terms={},
                    loss_hash="cfg",
                    curves={"Vext": voltage, "Jext": voltage + index},
                    scalars={},
                )
            )
        opened.flush()
        yield opened


def test_curves_are_resampled_onto_the_shared_grid(store):
    """Each row is one trial's current at the requested voltages."""
    keys = [f"{index:064x}" for index in range(3)]

    sampled = sample_curves(store, keys, np.array([-1.0, 0.0, 0.5]))

    assert sampled.shape == (3, 3)
    assert sampled[0] == pytest.approx([-1.0, 0.0, 0.5])
    assert sampled[2] == pytest.approx([1.0, 2.0, 2.5])


def test_voltages_outside_a_sweep_are_not_invented(store):
    """A surrogate fitted on extrapolated points blames the parameters for it."""
    sampled = sample_curves(store, [f"{0:064x}"], np.array([-3.0, 0.0, 2.0]))

    assert np.isnan(sampled[0, 0])
    assert np.isnan(sampled[0, 2])
    assert sampled[0, 1] == pytest.approx(0.0)


def test_a_trial_with_no_stored_curve_is_all_nan(store):
    """Failures keep no curves, and must not silently become zeros."""
    sampled = sample_curves(store, ["f" * 64], np.array([0.0, 0.5]))

    assert np.isnan(sampled).all()


def test_correlation_follows_the_relationship():
    """Perfectly monotone columns read as plus or minus one."""
    u = np.column_stack([np.linspace(0, 1, 50), np.linspace(1, 0, 50)])
    y = np.linspace(0, 1, 50)

    assert _pearson(u, y) == pytest.approx([1.0, -1.0])


def test_a_constant_parameter_correlates_with_nothing():
    """A held parameter divides by a zero spread; zero is the honest answer."""
    u = np.column_stack([np.full(20, 0.4), np.linspace(0, 1, 20)])
    y = np.linspace(0, 1, 20)

    assert _pearson(u, y) == pytest.approx([0.0, 1.0])


def _report() -> SensitivityReport:
    """A small report with a known ranking: beta dominates, gamma is idle."""
    shap = np.array([[0.1, 0.4, 0.0], [0.2, 0.6, 0.0]])
    return SensitivityReport(
        voltages=np.array([-1.0, 0.0]),
        names=("alpha", "beta", "gamma"),
        shap=shap,
        shap_signed=-shap,
        pearson=np.array([[0.5, -0.9, 0.0], [0.4, -0.8, 0.0]]),
        n_used=np.array([100, 100]),
        scale=1.0,
    )


def test_influence_is_normalised_per_voltage():
    """Absolute SHAP falls wherever the curve is flat, which reads as a row
    that does not matter; the fraction is what is comparable across biases."""
    assert _report().shap_fraction.sum(axis=1) == pytest.approx([1.0, 1.0])


def test_the_ranking_names_the_bias_each_parameter_peaks_at():
    """The bias is the point: it says what physics the data constrains."""
    ranking = _report().ranking()

    assert list(ranking["parameter"]) == ["beta", "alpha", "gamma"]
    assert ranking.loc[0, "peak_voltage"] == pytest.approx(0.0)
    assert ranking.loc[0, "max_pearson"] == pytest.approx(0.9)


def test_every_measure_comes_back_as_a_labelled_table():
    """A heatmap that cannot be exported is a picture, not a result."""
    report = _report()

    for measure in ("shap", "shap_signed", "shap_fraction", "pearson"):
        frame = report.to_frame(measure)
        assert list(frame.columns) == list(report.names)
        assert frame.index.name == "V"

    with pytest.raises(KeyError):
        report.to_frame("nonsense")
