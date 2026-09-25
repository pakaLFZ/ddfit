"""Map the near-optimal region, rather than mining the search for it.

A search is not a survey. Differential evolution concentrates its points
wherever it is currently succeeding, so its history says a great deal about
the route it took and much less about the shape of the region it ended in.
Clustering that history finds where the optimiser spent its time.

Measured on a real 700-evaluation study: only eight trials fell within 25% of
the best loss, and they formed a single group. That is not evidence of a
single answer; it is a sample too thin to say anything either way.

So mapping is a separate phase with a different aim. Fit a cheap surrogate to
every trial, use it to propose many candidates that are probably good, thin
them so they spread across the region rather than pile up, and then **simulate
them for real**. The surrogate only decides where to look; every point that
reaches the report is a genuine simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ddfit.optimise.protocols import reflect_unit
from ddfit.optimise.sobol import latin_hypercube

LOSS_FLOOR = 1e-12


@dataclass
class MappingPlan:
    """Points chosen for simulation, and how they were chosen."""

    points: np.ndarray
    predicted_loss: np.ndarray
    n_proposed: int
    n_under_threshold: int
    surrogate_error: float

    def describe(self) -> str:
        """Summarise the plan for a terminal.

        Returns
        -------
        str
        """
        return (
            f"proposed {self.n_proposed} candidates, "
            f"{self.n_under_threshold} predicted below the threshold, "
            f"selected {len(self.points)} to simulate "
            f"(surrogate error {self.surrogate_error:.3f} in log-loss)"
        )


def fit_surrogate(u: np.ndarray, losses: np.ndarray):
    """Fit a model of the loss landscape to the trials already run.

    Trained on the logarithm of the loss because the values span decades: a
    model fitted to raw loss spends all its capacity on the failures and
    none on distinguishing a good fit from a very good one.

    Parameters
    ----------
    u
        Normalised coordinates, shape ``(n, dim)``.
    losses
        Their losses, shape ``(n,)``.

    Returns
    -------
    tuple
        ``(model, error)`` where error is the out-of-bag style hold-out mean
        absolute error in log-loss, or NaN when there was too little data.

    Raises
    ------
    ImportError
        If scikit-learn is not installed.
    """
    try:
        from sklearn.ensemble import ExtraTreesRegressor
    except ImportError as exc:
        raise ImportError("mapping needs scikit-learn") from exc

    finite = np.isfinite(losses)
    x, y = np.atleast_2d(u)[finite], np.log10(np.maximum(losses[finite], LOSS_FLOOR))

    model = ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1
    )
    error = float("nan")
    if len(x) >= 40:
        split = int(0.8 * len(x))
        order = np.random.default_rng(0).permutation(len(x))
        train, test = order[:split], order[split:]
        model.fit(x[train], y[train])
        error = float(np.mean(np.abs(model.predict(x[test]) - y[test])))

    model.fit(x, y)
    return model, error


def plan(
    u: np.ndarray,
    losses: np.ndarray,
    threshold: float,
    n_simulate: int = 200,
    n_propose: int = 20000,
    spread: float = 0.12,
    seed: int | None = None,
) -> MappingPlan:
    """Choose points to simulate so the near-optimal region is covered.

    Parameters
    ----------
    u
        Normalised coordinates of trials already run.
    losses
        Their losses.
    threshold
        Loss level defining the near-optimal region.
    n_simulate
        How many points to select for simulation.
    n_propose
        How many candidates to generate before selecting.
    spread
        Scale of the local perturbations around known-good points.
    seed
        Random seed.

    Returns
    -------
    MappingPlan
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    losses = np.asarray(losses, dtype=float)
    rng = np.random.default_rng(seed)

    model, error = fit_surrogate(u, losses)
    candidates = _propose(u, losses, threshold, n_propose, spread, rng)

    predicted = 10.0 ** model.predict(candidates)
    under = predicted <= threshold
    if under.sum() < n_simulate:
        # Not enough confident candidates: fall back to the best predictions
        # so the phase still returns a usable spread rather than nothing.
        chosen = np.argsort(predicted)[: max(n_simulate, 1)]
    else:
        chosen = np.flatnonzero(under)

    selected = spread_out(candidates[chosen], n_simulate, rng)
    keep = _match_rows(candidates, selected)

    return MappingPlan(
        points=selected,
        predicted_loss=predicted[keep],
        n_proposed=len(candidates),
        n_under_threshold=int(under.sum()),
        surrogate_error=error,
    )


def spread_out(points: np.ndarray, count: int, rng) -> np.ndarray:
    """Select a subset that spreads across the region rather than clumping.

    Greedy farthest-point selection. Without this the surrogate's favourite
    corner would be sampled repeatedly and the rest of the region missed,
    which is the same failure the search itself has.

    Parameters
    ----------
    points
        Candidates, shape ``(n, dim)``.
    count
        How many to keep.
    rng
        Random generator, used to choose the starting point.

    Returns
    -------
    numpy.ndarray
        Shape ``(min(count, n), dim)``.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    count = min(int(count), len(points))
    if count <= 0:
        return np.empty((0, points.shape[1]), dtype=float)
    if count == len(points):
        return points.copy()

    chosen = [int(rng.integers(len(points)))]
    distances = np.linalg.norm(points - points[chosen[0]], axis=1)
    for _ in range(count - 1):
        nxt = int(np.argmax(distances))
        chosen.append(nxt)
        distances = np.minimum(distances, np.linalg.norm(points - points[nxt], axis=1))
    return points[chosen]


def _propose(
    u: np.ndarray,
    losses: np.ndarray,
    threshold: float,
    n_propose: int,
    spread: float,
    rng,
) -> np.ndarray:
    """Generate candidates: local perturbations, plus global coverage.

    Both are needed. Perturbations around known-good points find the extent
    of the region already known; the space-filling share is what gives a
    second, unvisited region any chance of being noticed at all.
    """
    dim = u.shape[1]
    good = u[np.isfinite(losses) & (losses <= max(threshold, np.min(losses) * 3))]
    if len(good) == 0:
        good = u[np.argsort(losses)[: max(1, len(u) // 10)]]

    n_local = int(n_propose * 0.7)
    seeds = good[rng.integers(len(good), size=n_local)]
    scales = spread * rng.uniform(0.2, 2.5, size=(n_local, 1))
    local = reflect_unit(seeds + rng.normal(0.0, 1.0, (n_local, dim)) * scales)

    n_global = max(n_propose - n_local, 1)
    glob = latin_hypercube(dim, n_global, seed=int(rng.integers(1 << 31)))
    return np.vstack([local, glob])


def _match_rows(pool: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Find the index in ``pool`` of each row of ``selected``."""
    indices = []
    for row in selected:
        distances = np.linalg.norm(pool - row, axis=1)
        indices.append(int(np.argmin(distances)))
    return np.array(indices, dtype=int)
