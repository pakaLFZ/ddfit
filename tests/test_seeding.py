"""Seeding covers the space without losing the answer it started from."""

from __future__ import annotations

import numpy as np
import pytest

from ddfit.optimise.seeding import MixedSeeder


def _drain(seeder: MixedSeeder, chunk: int = 5) -> np.ndarray:
    """Collect every point a seeder emits."""
    points = []
    while not seeder.done:
        drawn = seeder.ask(chunk)
        if len(drawn) == 0:
            break
        points.append(drawn)
    return np.vstack(points)


def test_the_defaults_are_evaluated_first():
    """The study's own parameters are seed number one, not a perturbation."""
    centre = np.array([0.3, 0.7, 0.5])
    seeder = MixedSeeder(dim=3, budget=20, centre=centre, seed=0)

    first = seeder.ask(1)[0]

    assert np.allclose(first, centre)


def test_the_defaults_are_emitted_exactly_once():
    """Seeding should not spend budget re-running the same point."""
    centre = np.array([0.3, 0.7, 0.5])
    seeder = MixedSeeder(dim=3, budget=40, centre=centre, seed=1)

    points = _drain(seeder)
    matches = int(np.sum(np.all(np.isclose(points, centre), axis=1)))

    assert len(points) == 40
    assert matches == 1


def test_a_centre_outside_the_box_is_brought_inside():
    """A default outside its own bounds still gives a usable seed."""
    centre = np.array([1.4, -0.2, 0.5])
    seeder = MixedSeeder(dim=3, budget=10, centre=centre, seed=2)

    first = seeder.ask(1)[0]

    assert np.all(first >= 0.0) and np.all(first <= 1.0)
    assert np.allclose(first, np.array([1.0, 0.0, 0.5]))


@pytest.mark.parametrize("strategy", ["sobol", "mixed", "local"])
def test_every_strategy_emits_its_whole_budget(strategy):
    """Whatever the mixture, the caller gets the number of points it asked for."""
    seeder = MixedSeeder(
        dim=4, budget=24, centre=np.full(4, 0.5), strategy=strategy, seed=3
    )

    points = _drain(seeder)

    assert points.shape == (24, 4)
    assert np.all(points >= 0.0) and np.all(points <= 1.0)


def test_sobol_only_seeding_ignores_the_defaults():
    """Asking for pure space-filling coverage should give exactly that."""
    centre = np.full(4, 0.5)
    seeder = MixedSeeder(dim=4, budget=16, centre=centre, strategy="sobol", seed=4)

    points = _drain(seeder)

    assert not np.any(np.all(np.isclose(points, centre), axis=1))
