"""The loss decides what "fitting well" means, so its edges matter.

Checked here: the scalar is exactly the weighted sum of the terms, a failed
simulation is penalised rather than flattering, and the S-kink terms fire
when there is a kink and stay silent when there is not.
"""

from __future__ import annotations

import numpy as np
import pytest

from ddfit.config.schema import JvConfig
from ddfit.data import JvCondition
from ddfit.loss.compose import JvLossModel
from ddfit.loss.jv_terms import DEFAULT_WEIGHTS, TERM_NAMES, jv_terms
from ddfit.loss.shape import s_shape_error, stall_features

VOLTAGE = np.linspace(-2.0, 1.2, 65)


def diode(voltage: np.ndarray, photocurrent: float = -20.0) -> np.ndarray:
    """A plain solar-cell curve with no kink.

    Ranges from the photocurrent under reverse bias to roughly +75 A/m^2 at
    1.2 V, matching the magnitudes of the real measurement. The scale matters:
    a curve reaching 1e7 A/m^2 would swamp any kink after the asinh
    compression, and the test would be measuring nothing.
    """
    return photocurrent + 95.0 / (1.0 + np.exp(-(voltage - 0.55) / 0.12))


def kinked(voltage: np.ndarray, photocurrent: float = -20.0) -> np.ndarray:
    """The same magnitudes, but with a genuine S-kink.

    Built as two rising steps with a plateau between them, which is what an
    S-kink is: the current stalls after the power point, then rises again.
    A curve that merely rises more slowly for a while is not a kink, and the
    detector is meant to reject that case.
    """
    first = 42.0 / (1.0 + np.exp(-(voltage - 0.42) / 0.055))
    second = 53.0 / (1.0 + np.exp(-(voltage - 0.88) / 0.075))
    return photocurrent + first + second


def condition(current: np.ndarray) -> JvCondition:
    """Wrap a curve as an experimental condition."""
    return JvCondition(label="test", weight=1.0, voltage=VOLTAGE, current=current)


def model(current: np.ndarray, weights: dict | None = None) -> JvLossModel:
    """Build a loss model against the given experimental curve."""
    config = JvConfig(
        v_min=-2.0,
        v_max=1.2,
        v_step=0.05,
        weights=weights or {},
        options={},
        data_files=(),
    )
    return JvLossModel(config, (condition(current),))


def test_scalar_is_exactly_the_weighted_sum_of_terms():
    """The decomposition must account for the scalar, with nothing left over."""
    target = diode(VOLTAGE)
    scored = model(target).score({"Vext": VOLTAGE, "Jext": diode(VOLTAGE, -18.0)})

    expected = sum(
        DEFAULT_WEIGHTS[name] * scored.terms[name] for name in TERM_NAMES
    )
    assert scored.scalar == pytest.approx(expected + scored.penalty, rel=1e-12)


def test_a_perfect_match_scores_zero():
    """Scoring a curve against itself must give no loss at all."""
    target = diode(VOLTAGE)
    scored = model(target).score({"Vext": VOLTAGE, "Jext": target})
    assert scored.scalar == pytest.approx(0.0, abs=1e-9)
    assert scored.valid


def test_a_failed_simulation_is_penalised_not_rewarded():
    """An empty result must score far worse than any real fit."""
    scored = model(diode(VOLTAGE)).score({})
    assert scored.penalty > 0
    assert not scored.valid
    assert scored.scalar >= 100.0


def test_missing_reverse_coverage_is_penalised():
    """A simulation that does not span the measurement cannot be scored well."""
    partial = VOLTAGE[VOLTAGE > -0.5]
    scored = model(diode(VOLTAGE)).score(
        {"Vext": partial, "Jext": diode(partial)}
    )
    assert not scored.valid
    assert scored.terms["reverse_coverage"] > 0


def test_terms_are_reported_even_when_weighted_zero():
    """A zero weight must silence a term's contribution, not its measurement.

    This is what lets the analysis tell a real degeneracy from one the
    weights created.
    """
    zeroed = dict.fromkeys(TERM_NAMES, 0.0)
    zeroed["reverse_curve_fit"] = 1.0
    scored = model(diode(VOLTAGE), zeroed).score(
        {"Vext": VOLTAGE, "Jext": diode(VOLTAGE, -14.0)}
    )
    assert scored.terms["forward_curve_fit"] > 0
    assert scored.scalar == pytest.approx(scored.terms["reverse_curve_fit"])


def test_loss_hash_tracks_the_weights():
    """Changing a weight must invalidate cached losses, and nothing else."""
    a = model(diode(VOLTAGE), {"gradient_shape": 1.0})
    b = model(diode(VOLTAGE), {"gradient_shape": 2.0})
    c = model(diode(VOLTAGE), {"gradient_shape": 1.0})
    assert a.hash != b.hash
    assert a.hash == c.hash


# -- the S-kink ------------------------------------------------------------


def test_a_plain_diode_curve_has_no_stall():
    """A monotonically steepening curve must not be read as an S-kink."""
    forward = VOLTAGE >= 0
    features = stall_features(VOLTAGE[forward], diode(VOLTAGE)[forward])
    assert features["depth"] == pytest.approx(0.0)


def test_a_kinked_curve_has_a_stall_in_the_right_place():
    """The stall must be located between the power point and open circuit."""
    forward = VOLTAGE >= 0
    features = stall_features(VOLTAGE[forward], kinked(VOLTAGE)[forward])
    assert features["depth"] > 0.1
    assert 0.4 < features["position"] < 0.9


def test_missing_or_inventing_a_kink_is_penalised_either_way():
    """Smoothing away a real kink and inventing one must both cost."""
    smooth, kink = diode(VOLTAGE), kinked(VOLTAGE)

    assert s_shape_error(VOLTAGE, kink, VOLTAGE, kink, 0.0) == pytest.approx(0.0)
    assert s_shape_error(VOLTAGE, smooth, VOLTAGE, smooth, 0.0) == pytest.approx(0.0)
    assert s_shape_error(VOLTAGE, kink, VOLTAGE, smooth, 0.0) > 0.3
    assert s_shape_error(VOLTAGE, smooth, VOLTAGE, kink, 0.0) > 0.3


def test_the_s_kink_term_changes_the_ranking():
    """With the kink weighted, a kinked simulation must beat a smooth one.

    Without it the two can score alike, because the kink occupies a small
    part of the sweep and contributes little to a pointwise average.
    """
    target = kinked(VOLTAGE)
    scorer = model(target)

    fits_kink = scorer.score({"Vext": VOLTAGE, "Jext": kinked(VOLTAGE) * 1.02})
    misses_kink = scorer.score({"Vext": VOLTAGE, "Jext": diode(VOLTAGE) * 1.02})

    assert fits_kink.terms["s_shape_match"] < misses_kink.terms["s_shape_match"]
    assert fits_kink.scalar < misses_kink.scalar


def test_terms_cover_every_name():
    """Every declared term must be produced, so the sum is complete."""
    terms, _ = jv_terms(VOLTAGE, diode(VOLTAGE), VOLTAGE, diode(VOLTAGE, -15.0))
    assert set(terms) == set(TERM_NAMES)
