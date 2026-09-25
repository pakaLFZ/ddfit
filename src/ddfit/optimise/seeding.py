"""Seeding strategies that survive an unforgiving parameter space.

Sampling this model uniformly is mostly wasted effort. With a dozen coupled
parameters, several spanning many decades, the great majority of the
hypercube is not merely a poor fit but physically invalid: the solver returns
exit code 91 without producing a curve. A measured seeding pass on the
caseM5 study found roughly one valid point in forty.

That matters because a niching search needs a spread of *valid* starting
points, not a spread of points. So the default strategy mixes two sources: a
quasi-random sweep that covers the space and reports where the model is
valid at all, and a set of perturbations around the study defaults, which are
known-good parameters and therefore reliably produce curves. The mixture
keeps coverage while guaranteeing the population has something to work with.
"""

from __future__ import annotations

import numpy as np

from ddfit.optimise.protocols import reflect_unit
from ddfit.optimise.sobol import SobolSeeder

STRATEGIES = ("mixed", "sobol", "local")


class MixedSeeder:
    """Emits a mixture of space-filling and default-anchored points.

    Parameters
    ----------
    dim
        Dimensionality of the search space.
    budget
        Total points to emit.
    centre
        Normalised coordinate of the study defaults. Required for the
        ``local`` component; when absent the seeder falls back to Sobol only.
    strategy
        ``mixed``, ``sobol`` or ``local``.
    local_fraction
        Share of the budget drawn around ``centre`` when mixing.
    spread
        Standard deviation, in normalised units, of the local perturbations.
        Points are emitted at a range of spreads around this value so the
        seeding explores outwards from the defaults rather than forming one
        tight blob.
    seed
        Random seed.
    """

    name = "seed"

    def __init__(
        self,
        dim: int,
        budget: int,
        centre: np.ndarray | None = None,
        strategy: str = "mixed",
        local_fraction: float = 0.5,
        spread: float = 0.15,
        seed: int | None = None,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(
                f"unknown seeding strategy {strategy!r}; choose from {STRATEGIES}"
            )

        self._dim = int(dim)
        self._budget = int(budget)
        self._centre = None if centre is None else np.asarray(centre, dtype=float)
        self._spread = float(spread)
        self._rng = np.random.default_rng(seed)
        self._emitted = 0
        self._local_count = 0
        self._centre_emitted = False

        if self._centre is None:
            strategy = "sobol"
        self._strategy = strategy
        self._n_local = self._local_budget(local_fraction)
        self._sobol = SobolSeeder(
            dim, budget=self._budget - self._n_local, seed=seed
        )

    def _local_budget(self, fraction: float) -> int:
        """Decide how many points come from around the defaults."""
        if self._strategy == "sobol":
            return 0
        if self._strategy == "local":
            return self._budget
        return int(round(self._budget * float(np.clip(fraction, 0.0, 1.0))))

    @property
    def dim(self) -> int:
        """Dimensionality of the search space."""
        return self._dim

    @property
    def done(self) -> bool:
        """True once the whole budget has been emitted."""
        return self._emitted >= self._budget

    def ask(self, n: int) -> np.ndarray:
        """Emit the next seed points.

        Local and space-filling points are interleaved rather than emitted in
        blocks, so a run that is stopped early still has both kinds.

        Parameters
        ----------
        n
            How many points are wanted.

        Returns
        -------
        numpy.ndarray
            Shape ``(m, dim)`` with ``m`` capped by the remaining budget.
        """
        remaining = max(0, self._budget - self._emitted)
        count = min(int(n), remaining)
        if count == 0:
            return np.empty((0, self._dim), dtype=float)

        points = np.empty((count, self._dim), dtype=float)
        for row in range(count):
            points[row] = self._next_point()
            self._emitted += 1
        return points

    def _next_point(self) -> np.ndarray:
        """Choose the next point's source and draw it.

        The defaults themselves go first. They are usually the best answer
        anyone has so far, and a seeder that only ever draws perturbations
        around them can finish a long search reporting a worse fit than the
        parameter file it started from.
        """
        if self._n_local > 0 and not self._centre_emitted:
            self._centre_emitted = True
            self._local_count += 1
            return np.clip(self._centre, 0.0, 1.0)

        local_remaining = self._n_local - self._local_emitted()
        total_remaining = self._budget - self._emitted
        take_local = local_remaining > 0 and (
            local_remaining >= total_remaining
            or self._rng.random() < local_remaining / max(total_remaining, 1)
        )
        if take_local:
            self._local_count += 1
            return self._local_point()

        drawn = self._sobol.ask(1)
        if len(drawn) == 0:
            self._local_count += 1
            return self._local_point()
        return drawn[0]

    def _local_emitted(self) -> int:
        """How many local points have been emitted so far."""
        return self._local_count

    def _local_point(self) -> np.ndarray:
        """Draw one perturbation around the defaults.

        The spread is itself drawn from a range so that the seeds form a
        cloud thickening towards the defaults rather than a shell at one
        radius.
        """
        scale = self._spread * float(self._rng.uniform(0.25, 2.0))
        return reflect_unit(self._centre + self._rng.normal(0.0, scale, self._dim))

    def tell(self, u: np.ndarray, losses: np.ndarray) -> None:
        """Ignore results; seeding does not adapt.

        Parameters
        ----------
        u
            Evaluated points.
        losses
            Their losses.
        """
        return None
