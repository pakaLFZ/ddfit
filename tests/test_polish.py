"""Local refinement sharpens each basin instead of collapsing them."""

from __future__ import annotations

import numpy as np
import pytest

from ddfit.optimise.polish import LocalPolish, distinct_best


def _quadratic(point: np.ndarray, centre: np.ndarray) -> float:
    """A smooth bowl, so refinement has something to descend."""
    return float(np.sum((np.asarray(point) - centre) ** 2))


def test_refinement_descends_a_bowl():
    """A few hundred proposals should get most of the way to the minimum."""
    target = np.array([0.42, 0.61, 0.33])
    start = np.array([0.50, 0.50, 0.50])
    polisher = LocalPolish(
        3, centres=start[None, :], values=[_quadratic(start, target)], seed=0
    )

    for _ in range(300):
        points = polisher.ask(1)
        polisher.tell(points, np.array([_quadratic(points[0], target)]))

    assert polisher.values[0] < 1e-6
    assert np.allclose(polisher.centres[0], target, atol=1e-2)


def test_each_region_is_refined_against_its_own_incumbent():
    """A worse basin still improves; it is not pulled towards the better one."""
    targets = np.array([[0.2, 0.2], [0.8, 0.8]])
    offsets = np.array([0.0, 0.5])  # the second basin is genuinely worse

    def loss(point):
        distances = np.sum((targets - np.asarray(point)) ** 2, axis=1) + offsets
        return float(np.min(distances))

    starts = np.array([[0.25, 0.25], [0.75, 0.75]])
    polisher = LocalPolish(
        2, centres=starts, values=[loss(starts[0]), loss(starts[1])], seed=1
    )

    for _ in range(400):
        points = polisher.ask(2)
        polisher.tell(points, np.array([loss(p) for p in points]))

    assert np.allclose(polisher.centres[0], targets[0], atol=5e-2)
    assert np.allclose(polisher.centres[1], targets[1], atol=5e-2), (
        "the worse region should have refined in place, not moved to the better one"
    )


def test_results_it_did_not_propose_are_ignored():
    """Cached trials reported by the driver must not shrink a step size."""
    polisher = LocalPolish(2, centres=[[0.5, 0.5]], values=[1.0], seed=2)
    before = polisher.values.copy()

    polisher.tell(np.array([[0.11, 0.22]]), np.array([0.0]))

    assert np.array_equal(polisher.values, before)
    assert polisher.improvements == 0


def test_proposals_stay_inside_the_box():
    """A centre on the boundary still gives usable proposals."""
    polisher = LocalPolish(
        3, centres=[[0.0, 1.0, 0.5]], values=[1.0], sigma=0.4, seed=3
    )

    points = polisher.ask(200)

    assert np.all(points >= 0.0) and np.all(points <= 1.0)


def test_a_centre_needs_a_loss():
    """Mismatched inputs are a programming error, not something to guess at."""
    with pytest.raises(ValueError):
        LocalPolish(2, centres=[[0.5, 0.5], [0.1, 0.1]], values=[1.0])


def test_distinct_best_spreads_across_basins():
    """Picking the best three should not return three neighbours."""
    rng = np.random.default_rng(0)
    cluster_a = 0.2 + 0.01 * rng.standard_normal((40, 3))
    cluster_b = 0.8 + 0.01 * rng.standard_normal((40, 3))
    u = np.vstack([cluster_a, cluster_b])
    losses = np.concatenate([np.full(40, 0.10), np.full(40, 0.11)])
    losses[:40] += 0.001 * rng.random(40)

    centres, values = distinct_best(u, losses, count=2, min_distance=0.3)

    assert len(centres) == 2
    assert np.linalg.norm(centres[0] - centres[1]) > 0.3
    assert values[0] <= values[1]


def test_distinct_best_survives_an_empty_store():
    """Nothing usable in, nothing out, rather than an exception."""
    centres, values = distinct_best(np.zeros((3, 4)), np.full(3, np.inf), count=2)

    assert len(centres) == 0
    assert len(values) == 0
