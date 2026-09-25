"""Local refinement of the best points a search found.

A global search answers a different question from the one a fit is finally
judged on. Crowding differential evolution spends its budget keeping several
basins alive and covering each of them, which is exactly what is wanted when
the question is *which* parameter combinations fit. It is not what drives the
last few percent out of any one of them: with a population of sixty in
thirteen dimensions, a thousand evaluations is a dozen generations, and a
hand-tuned parameter set can easily survive all of them unbeaten.

So the search is followed by a short local pass. Each incumbent gets a
self-adapting (1+1) evolution strategy around it: propose a Gaussian step,
keep it if it improves, and widen or narrow the step depending on whether it
did. Every basin is refined separately, so refinement sharpens the answers the
search found instead of collapsing them onto the best one.

No gradient is available and every evaluation is a subprocess, so the method
has to tolerate noise-free but expensive, unordered results. A (1+1) ES does:
proposals are independent, and a result can be applied whenever it arrives.
"""

from __future__ import annotations

import numpy as np

from ddfit.optimise.protocols import reflect_unit

SIGMA_INITIAL = 0.04
SIGMA_MIN = 1e-4
SIGMA_MAX = 0.25
GROW = 1.6
SHRINK = 0.86


class LocalPolish:
    """A self-adapting (1+1) evolution strategy around each incumbent.

    Parameters
    ----------
    dim
        Dimensionality of the search space.
    centres
        Starting points, shape ``(k, dim)``, in normalised coordinates. One
        local search is run around each.
    values
        Loss at each centre. A proposal has to beat its own centre, not the
        best centre, which is what keeps the basins separate.
    sigma
        Initial step size, in normalised units.
    sigma_min, sigma_max
        Bounds on the step size. The lower bound stops a converged region
        from proposing the same point forever; the upper stops a successful
        run from turning back into a global search.
    grow, shrink
        Multipliers applied to a step size after a success and a failure.
    seed
        Random seed.

    Raises
    ------
    ValueError
        If no centres are given, or if ``values`` does not match them.
    """

    name = "polish"

    def __init__(
        self,
        dim: int,
        centres: np.ndarray,
        values: np.ndarray,
        sigma: float = SIGMA_INITIAL,
        sigma_min: float = SIGMA_MIN,
        sigma_max: float = SIGMA_MAX,
        grow: float = GROW,
        shrink: float = SHRINK,
        seed: int | None = None,
    ) -> None:
        centres = np.atleast_2d(np.asarray(centres, dtype=float))
        values = np.atleast_1d(np.asarray(values, dtype=float))
        if centres.size == 0:
            raise ValueError("local refinement needs at least one starting point")
        if centres.shape[1] != int(dim):
            raise ValueError(
                f"centres have {centres.shape[1]} dimensions, expected {dim}"
            )
        if len(values) != len(centres):
            raise ValueError("every centre needs a loss to improve on")

        self._dim = int(dim)
        self._centres = np.clip(centres, 0.0, 1.0)
        self._values = values.astype(float)
        self._sigma = np.full(len(centres), float(sigma), dtype=float)
        self._sigma_min = float(sigma_min)
        self._sigma_max = float(sigma_max)
        self._grow = float(grow)
        self._shrink = float(shrink)
        self._rng = np.random.default_rng(seed)
        self._origin: dict[tuple, int] = {}
        self._next = 0
        self._improved = 0

    @property
    def dim(self) -> int:
        """Dimensionality of the search space."""
        return self._dim

    @property
    def done(self) -> bool:
        """Always False; the driver decides when the budget is spent."""
        return False

    @property
    def centres(self) -> np.ndarray:
        """Current incumbents, one per region being refined."""
        return self._centres.copy()

    @property
    def values(self) -> np.ndarray:
        """Loss at each incumbent."""
        return self._values.copy()

    @property
    def improvements(self) -> int:
        """How many proposals have improved on their own incumbent."""
        return self._improved

    def ask(self, n: int) -> np.ndarray:
        """Propose the next points to evaluate.

        Regions are visited in turn, so a run that is cut short has spent
        its budget evenly rather than on whichever region happened to be
        first.

        Parameters
        ----------
        n
            How many points are wanted.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, dim)``.
        """
        points = np.empty((int(n), self._dim), dtype=float)
        for row in range(int(n)):
            index = self._next % len(self._centres)
            self._next += 1
            step = self._rng.normal(0.0, self._sigma[index], self._dim)
            point = reflect_unit(self._centres[index] + step)
            self._origin[_key(point)] = index
            points[row] = point
        return points

    def tell(self, u: np.ndarray, losses: np.ndarray) -> None:
        """Accept results and resize the step of whichever region proposed them.

        Points this optimiser did not propose are ignored rather than
        rejected: the driver also reports trials answered from the cache,
        and treating those as failed steps would shrink a region's step size
        for no reason.

        Parameters
        ----------
        u
            Evaluated points, shape ``(m, dim)``.
        losses
            Their losses.
        """
        for point, loss in zip(np.atleast_2d(u), np.atleast_1d(losses)):
            index = self._origin.pop(_key(point), None)
            if index is None:
                continue
            if float(loss) < self._values[index]:
                self._centres[index] = point
                self._values[index] = float(loss)
                self._sigma[index] = min(
                    self._sigma_max, self._sigma[index] * self._grow
                )
                self._improved += 1
            else:
                self._sigma[index] = max(
                    self._sigma_min, self._sigma[index] * self._shrink
                )


def distinct_best(
    u: np.ndarray,
    losses: np.ndarray,
    count: int,
    min_distance: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the best points that are not all in the same place.

    Taking the best ``k`` trials outright would usually return ``k``
    neighbours from one basin, which spends the whole refinement budget on
    the answer that is already winning. This walks the trials in order of
    loss and keeps one only when it is at least ``min_distance`` from every
    point already kept.

    Parameters
    ----------
    u
        Normalised coordinates, shape ``(n, dim)``.
    losses
        Loss of each row.
    count
        How many points to return at most.
    min_distance
        Minimum Euclidean separation, in normalised units.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The chosen points and their losses, best first. Empty when there is
        nothing finite to choose from.
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    losses = np.atleast_1d(np.asarray(losses, dtype=float))
    usable = np.isfinite(losses)
    if not np.any(usable) or count <= 0:
        return np.empty((0, u.shape[1] if u.ndim == 2 else 0)), np.empty(0)

    u, losses = u[usable], losses[usable]
    order = np.argsort(losses)

    chosen: list[int] = []
    for index in order:
        if len(chosen) >= int(count):
            break
        if chosen:
            gap = np.linalg.norm(u[chosen] - u[index], axis=1).min()
            if gap < float(min_distance):
                continue
        chosen.append(int(index))

    return u[chosen], losses[chosen]


def _key(point: np.ndarray) -> tuple:
    """A hashable identity for a proposed point.

    Rounding matters: the point makes a round trip through the driver and
    a worker process, and an exact float comparison would be fragile for no
    benefit at this resolution.
    """
    return tuple(np.round(np.asarray(point, dtype=float).ravel(), 12))
