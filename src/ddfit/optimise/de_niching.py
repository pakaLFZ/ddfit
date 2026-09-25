"""Differential evolution with crowding, for landscapes with several answers.

Plain differential evolution converges on one basin: every improved trial
replaces the individual that spawned it, so the population contracts towards
whichever optimum it found first. Crowding differential evolution (Thomsen,
2004) changes one thing — an accepted trial replaces its **nearest neighbour
in parameter space**, not its parent. Because replacement is local, a
population member sitting in a different basin is never displaced by a better
point far away, and several basins survive to the end of the run.

That local replacement is also what makes the method safe to run
asynchronously. A trial's fate depends on where it landed, not on which
parent produced it, so results can arrive in any order and workers never wait
at a generation boundary.

Crowding acts in **decision space**, which is the distinction that matters
here. The NSGA-II crowding already in the project acts in objective space: it
spreads solutions along a Pareto front, but says nothing about whether two
solutions sit in different regions of parameter space.
"""

from __future__ import annotations

import numpy as np

from ddfit.optimise.protocols import reflect_unit

STRATEGIES = ("rand/1/bin", "rand/2/bin", "current-to-rand/1/bin")
FAILED_LOSS = 1e6
"""Loss recorded for a point the solver could not evaluate.

Finite rather than infinite so that arithmetic on the population stays well
behaved, and large enough that such a point never wins a crowding contest.
"""


class CrowdingDE:
    """Differential evolution whose replacement rule preserves niches.

    Parameters
    ----------
    dim
        Dimensionality of the search space.
    population_size
        Number of individuals held. Larger populations hold more basins; the
        rule of thumb is at least ten per basin you expect to distinguish.
    f
        Mutation scale. When ``dither`` is on this is the midpoint of a range.
    cr
        Crossover probability per dimension.
    strategy
        Mutation strategy. ``rand`` variants are used rather than ``best``
        because pulling every trial towards the incumbent best is precisely
        what collapses a multi-basin search.
    crowding_factor
        How many population members a trial is compared against when finding
        its nearest neighbour. The default, the whole population, is full
        crowding and preserves the most niches.
    dither
        Draw the mutation scale per trial from ``[f - 0.3, f + 0.2]``, which
        makes the search markedly less sensitive to the choice of ``f``.
    reinject_after
        Replace an individual that has survived this many unsuccessful
        challenges with a fresh random point. None disables reinjection.
    seed
        Random seed.
    """

    name = "de_niching"

    def __init__(
        self,
        dim: int,
        population_size: int = 60,
        f: float = 0.8,
        cr: float = 0.9,
        strategy: str = "rand/1/bin",
        crowding_factor: int | None = None,
        dither: bool = True,
        reinject_after: int | None = None,
        seed: int | None = None,
    ) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")

        self._dim = int(dim)
        self._size = max(int(population_size), 8)
        self._f = float(f)
        self._cr = float(cr)
        self._strategy = strategy
        self._crowding_factor = crowding_factor
        self._dither = bool(dither)
        self._reinject_after = reinject_after
        self._rng = np.random.default_rng(seed)

        self._x = np.empty((0, self._dim), dtype=float)
        self._y = np.empty(0, dtype=float)
        self._stale = np.empty(0, dtype=int)
        self._accepted = 0
        self._told = 0

    # -- state -------------------------------------------------------------

    @property
    def dim(self) -> int:
        """Dimensionality of the search space."""
        return self._dim

    @property
    def done(self) -> bool:
        """Always False; the driver decides when the budget is spent."""
        return False

    @property
    def population(self) -> np.ndarray:
        """Current individuals, shape ``(n, dim)``."""
        return self._x.copy()

    @property
    def losses(self) -> np.ndarray:
        """Losses of the current individuals, shape ``(n,)``."""
        return self._y.copy()

    @property
    def acceptance_rate(self) -> float:
        """Fraction of told points that displaced a neighbour."""
        return self._accepted / self._told if self._told else 0.0

    def niche_summary(self, radius: float = 0.15) -> dict:
        """Describe how spread out the population currently is.

        A single-basin population collapses to one group; a healthy
        multi-basin run keeps several. This is a progress indicator, not a
        result: basins are only confirmed later, by measuring barriers.

        Parameters
        ----------
        radius
            Normalised distance below which two individuals count as
            belonging to the same group.

        Returns
        -------
        dict
            ``{"groups": int, "spread": float, "best": float}`` where spread
            is the mean pairwise distance.
        """
        if len(self._x) < 2:
            return {"groups": len(self._x), "spread": 0.0, "best": float("nan")}

        distances = _pairwise(self._x)
        unassigned = set(range(len(self._x)))
        groups = 0
        while unassigned:
            seed_index = min(unassigned, key=lambda i: self._y[i])
            close = {i for i in unassigned if distances[seed_index, i] <= radius}
            unassigned -= close or {seed_index}
            groups += 1

        upper = distances[np.triu_indices(len(self._x), k=1)]
        return {
            "groups": groups,
            "spread": float(np.mean(upper)),
            "best": float(np.min(self._y)),
        }

    # -- ask / tell --------------------------------------------------------

    def ask(self, n: int) -> np.ndarray:
        """Propose trial vectors.

        Parameters
        ----------
        n
            How many points are wanted.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, dim)``. Random points until the population holds
            enough individuals to form a difference vector.
        """
        n = int(n)
        if len(self._x) < max(5, self._min_parents()):
            return self._rng.random((n, self._dim))
        return np.array([self._trial() for _ in range(n)], dtype=float)

    def tell(self, u: np.ndarray, losses: np.ndarray) -> None:
        """Absorb evaluated points using crowding replacement.

        Parameters
        ----------
        u
            Points of shape ``(m, dim)``.
        losses
            Their losses, shape ``(m,)``. Non-finite values are treated as
            failures and recorded at :data:`FAILED_LOSS`.
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        losses = np.asarray(losses, dtype=float).ravel()

        for point, loss in zip(u, losses):
            value = float(loss) if np.isfinite(loss) else FAILED_LOSS
            self._told += 1
            if len(self._x) < self._size:
                self._append(point, value)
            else:
                self._challenge(point, value)

    def _append(self, point: np.ndarray, loss: float) -> None:
        """Add an individual while the population is still filling."""
        self._x = np.vstack([self._x, point])
        self._y = np.append(self._y, loss)
        self._stale = np.append(self._stale, 0)

    def _challenge(self, point: np.ndarray, loss: float) -> None:
        """Let a trial displace its nearest neighbour if it is better."""
        index = self._nearest(point)
        if loss < self._y[index]:
            self._x[index] = point
            self._y[index] = loss
            self._stale[index] = 0
            self._accepted += 1
        else:
            self._stale[index] += 1
            self._maybe_reinject(index)

    def _maybe_reinject(self, index: int) -> None:
        """Replace a long-stagnant individual with a fresh random point."""
        if self._reinject_after is None:
            return
        if self._stale[index] < int(self._reinject_after):
            return
        # Never discard the incumbent best; stagnation there means converged.
        if index == int(np.argmin(self._y)):
            self._stale[index] = 0
            return
        self._x[index] = self._rng.random(self._dim)
        self._y[index] = FAILED_LOSS
        self._stale[index] = 0

    def _nearest(self, point: np.ndarray) -> int:
        """Index of the population member closest to a trial.

        With the default crowding factor this scans the whole population,
        which is what preserves the most niches. A smaller factor samples a
        subset, trading niche retention for speed on large populations.
        """
        if self._crowding_factor is None or self._crowding_factor >= len(self._x):
            candidates = np.arange(len(self._x))
        else:
            candidates = self._rng.choice(
                len(self._x), size=int(self._crowding_factor), replace=False
            )
        distances = np.linalg.norm(self._x[candidates] - point, axis=1)
        return int(candidates[int(np.argmin(distances))])

    # -- mutation ----------------------------------------------------------

    def _trial(self) -> np.ndarray:
        """Build one trial vector from the current population."""
        target = self._rng.integers(len(self._x))
        mutant = self._mutate(target)
        return reflect_unit(self._crossover(self._x[target], mutant))

    def _mutate(self, target: int) -> np.ndarray:
        """Apply the configured mutation strategy."""
        f = (
            float(self._rng.uniform(self._f - 0.3, self._f + 0.2))
            if self._dither
            else self._f
        )
        picks = self._pick(target, self._min_parents())

        if self._strategy == "rand/1/bin":
            a, b, c = picks[:3]
            return self._x[a] + f * (self._x[b] - self._x[c])

        if self._strategy == "rand/2/bin":
            a, b, c, d, e = picks[:5]
            return (
                self._x[a]
                + f * (self._x[b] - self._x[c])
                + f * (self._x[d] - self._x[e])
            )

        a, b, c = picks[:3]
        k = float(self._rng.random())
        return (
            self._x[target]
            + k * (self._x[a] - self._x[target])
            + f * (self._x[b] - self._x[c])
        )

    def _crossover(self, target: np.ndarray, mutant: np.ndarray) -> np.ndarray:
        """Binomial crossover, guaranteeing at least one inherited dimension."""
        mask = self._rng.random(self._dim) < self._cr
        if not mask.any():
            mask[self._rng.integers(self._dim)] = True
        return np.where(mask, mutant, target)

    def _pick(self, target: int, count: int) -> np.ndarray:
        """Choose distinct population indices other than the target."""
        pool = np.delete(np.arange(len(self._x)), target)
        size = min(count, len(pool))
        return self._rng.choice(pool, size=size, replace=False)

    def _min_parents(self) -> int:
        """How many distinct parents the current strategy needs."""
        return 5 if self._strategy == "rand/2/bin" else 3


def _pairwise(points: np.ndarray) -> np.ndarray:
    """Euclidean distance matrix for a small set of points."""
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))
