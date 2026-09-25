"""The basin finder must find exactly the basins that are really there.

Uses analytic landscapes where the answer is known, so a failure points at
the analysis and not at the solver. The cases that matter are the two ways
the pipeline can be wrong: reporting one region as two because the sampler
visited it in two places, and reporting two regions as one because the
barrier between them was never measured.
"""

from __future__ import annotations

import numpy as np
import pytest

from ddfit.analyse.basins import (
    build_report,
    confirm,
    propose_clusters,
    select_threshold,
)
from ddfit.analyse.hillvalley import judge, ladder, merge_connected
from ddfit.config.schema import ParamSpec
from ddfit.space import ParameterSpace

DIM = 2
CENTRES = (np.array([0.25, 0.30]), np.array([0.78, 0.72]))


def two_wells(u: np.ndarray) -> np.ndarray:
    """Two separated quadratic wells with a high ridge between them."""
    u = np.atleast_2d(u)
    d0 = np.linalg.norm(u - CENTRES[0], axis=1)
    d1 = np.linalg.norm(u - CENTRES[1], axis=1)
    return 1.0 + 20.0 * np.minimum(d0, d1) ** 2


def one_valley(u: np.ndarray) -> np.ndarray:
    """A single curved valley: low along a band, with no ridge across it."""
    u = np.atleast_2d(u)
    return 1.0 + 20.0 * (u[:, 1] - u[:, 0]) ** 2


def make_space() -> ParameterSpace:
    """A two-parameter linear space, so normalised equals physical."""
    params = tuple(
        ParamSpec(
            key=f"p{i}",
            file="simulation_setup",
            param_name=f"p{i}",
            default=0.5,
            lo=0.0,
            hi=1.0,
            log=False,
        )
        for i in range(DIM)
    )
    return ParameterSpace(params, layer_index={})


def sample_near(centres, n_per: int, spread: float, rng) -> np.ndarray:
    """Draw points clustered around each centre."""
    return np.vstack(
        [
            np.clip(centre + rng.normal(0.0, spread, (n_per, DIM)), 0.0, 1.0)
            for centre in centres
        ]
    )


def run_pipeline(points, objective, space, margin=1.0):
    """Run propose, confirm and describe over an analytic objective."""
    losses = objective(points)
    threshold = select_threshold(losses, factor=1.6)
    keep = losses <= threshold
    u, y = points[keep], losses[keep]
    keys = [f"k{i:04d}" for i in range(len(u))]

    labels = propose_clusters(u, min_cluster_size=10)
    order = sorted(int(label) for label in set(labels) if label != -1)
    representatives, rep_losses = [], []
    for label in order:
        mask = labels == label
        best = int(np.argmin(np.where(mask, y, np.inf)))
        representatives.append(u[best])
        rep_losses.append(y[best])

    groups, barriers, used = confirm(
        np.array(representatives),
        np.array(rep_losses),
        simulate=objective,
        threshold=threshold,
        barrier_points=7,
        barrier_margin=margin,
    )
    return build_report(
        u, y, keys, labels, groups, order, space, threshold, barriers, used
    )


def test_two_separated_wells_are_reported_as_two():
    """A landscape with two real basins must report exactly two."""
    rng = np.random.default_rng(0)
    points = sample_near(CENTRES, 120, 0.05, rng)
    report = run_pipeline(points, two_wells, make_space())

    assert report.count == 2, report.describe()
    assert report.simulations_used > 0, "confirmation must actually simulate"
    assert all(b.separate for _, _, b in report.barriers)

    # Each basin's representative is the best sampled point, which sits near
    # its centre rather than exactly on it.
    matched = set()
    for basin in report.basins:
        distances = [np.linalg.norm(basin.representative - c) for c in CENTRES]
        nearest = int(np.argmin(distances))
        assert distances[nearest] < 0.1, f"representative far from any centre: {basin}"
        matched.add(nearest)
    assert matched == {0, 1}, "each basin should match a different centre"


def test_one_valley_sampled_in_two_places_is_reported_as_one():
    """Two clumps in one connected valley must merge, not be reported as two.

    This is the artefact the confirmation stage exists to prevent: clustering
    alone sees two groups here, because that is where the points are.
    """
    rng = np.random.default_rng(1)
    clumps = (np.array([0.2, 0.2]), np.array([0.8, 0.8]))
    points = sample_near(clumps, 120, 0.04, rng)
    space = make_space()

    labels = propose_clusters(points, min_cluster_size=10)
    proposed = len({int(v) for v in labels if v != -1})
    assert proposed >= 2, "the clustering step should propose two groups here"

    report = run_pipeline(points, one_valley, space)
    assert report.count == 1, report.describe()
    assert not any(b.separate for _, _, b in report.barriers)


def test_barrier_judgement_uses_the_peak_between_endpoints():
    """A ridge above the threshold separates; a flat path does not."""
    ridge = judge(1.0, 1.0, np.array([1.1, 5.0, 1.2]), threshold=2.0, n_points=3)
    assert ridge.separate
    assert ridge.peak_loss == pytest.approx(5.0)
    assert ridge.peak_position == pytest.approx(0.5)
    assert ridge.height == pytest.approx(4.0)

    flat = judge(1.0, 1.0, np.array([1.1, 1.2, 1.1]), threshold=2.0, n_points=3)
    assert not flat.separate


def test_unsimulable_gap_counts_as_a_barrier():
    """If the model is invalid between two solutions, they are separate."""
    result = judge(1.0, 1.0, np.array([1.1, np.nan, 1.2]), threshold=2.0, n_points=3)
    assert result.separate
    assert result.evaluated == 2


def test_connection_is_transitive():
    """A connects to B and B to C means all three are one basin."""
    groups = merge_connected(3, {(0, 1): False, (1, 2): False, (0, 2): True})
    assert groups == [[0, 1, 2]]


def test_ladder_excludes_the_endpoints():
    """Only intermediate points are simulated; the endpoints are known."""
    rungs = ladder(np.zeros(DIM), np.ones(DIM), n_points=4)
    assert rungs.shape == (4, DIM)
    assert np.all(rungs > 0) and np.all(rungs < 1)
