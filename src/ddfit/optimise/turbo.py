"""Trust-region Bayesian optimisation, with a restart policy that keeps regions apart.

Ported from the project's earlier TuRBO-M implementation, with one deliberate
change. In the original, a region whose trust region had shrunk to nothing was
restarted **at the globally best point** and refilled with the globally best
evaluated points. That turns a multi-region method into several copies of the
same search: whichever basin currently holds the incumbent swallows every
region that gets into difficulty, and the clever rank-interleaved seeding is
undone at the first restart.

Here a dying region restarts at the evaluated point furthest from every other
region's centre, among those good enough to be worth pursuing. Regions also
refuse to propose points inside another region's trust radius. Both changes
exist to keep the regions exploring different parts of the space.

Needs the optional dependencies: ``pip install ddfit[turbo]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

INITIAL_LENGTH = 0.8
MAX_LENGTH = 1.6
MIN_LENGTH = 0.5**7
SUCCESS_TOLERANCE = 3
CANDIDATE_CAP = 5000


@dataclass
class Region:
    """One trust region: a local model and a box around its best point."""

    dim: int
    length: float = INITIAL_LENGTH
    success_count: int = 0
    fail_count: int = 0
    fail_tolerance: int = 0
    best_value: float = float("inf")
    best_x: np.ndarray | None = None
    x: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    y: np.ndarray = field(default_factory=lambda: np.empty(0))
    restarts: int = 0

    def __post_init__(self) -> None:
        if not self.fail_tolerance:
            self.fail_tolerance = max(4, self.dim)
        if self.x.size == 0:
            self.x = np.empty((0, self.dim), dtype=float)

    @property
    def exhausted(self) -> bool:
        """True when the trust region has collapsed and should restart."""
        return self.length < MIN_LENGTH

    def observe(self, point: np.ndarray, value: float) -> None:
        """Record an evaluation and resize the trust region accordingly."""
        self.x = np.vstack([self.x, point])
        self.y = np.append(self.y, value)

        if value < self.best_value:
            self.best_value = value
            self.best_x = np.asarray(point, dtype=float).copy()
            self.success_count += 1
            self.fail_count = 0
        else:
            self.fail_count += 1
            self.success_count = 0

        if self.success_count >= SUCCESS_TOLERANCE:
            self.length = min(self.length * 2.0, MAX_LENGTH)
            self.success_count = 0
        if self.fail_count >= self.fail_tolerance:
            self.length /= 2.0
            self.fail_count = 0

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Trust-region box around the best point, clipped to the unit cube."""
        centre = self.best_x if self.best_x is not None else np.full(self.dim, 0.5)
        half = self.length / 2.0
        return np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0)


class TurboM:
    """Several trust regions searching at once, each with its own local model.

    Parameters
    ----------
    dim
        Dimensionality of the search space.
    n_regions
        How many trust regions to maintain.
    keep_per_region
        How many of a region's best points to fit its local model on.
    min_separation
        Reject a proposal falling within this normalised distance of another
        region's centre, so regions do not converge onto each other.
    seed
        Random seed.
    """

    name = "turbo"

    def __init__(
        self,
        dim: int,
        n_regions: int = 5,
        keep_per_region: int = 64,
        min_separation: float = 0.1,
        seed: int | None = None,
    ) -> None:
        self._dim = int(dim)
        self._n_regions = max(1, int(n_regions))
        self._keep = int(keep_per_region)
        self._min_separation = float(min_separation)
        self._rng = np.random.default_rng(seed)
        self._regions = [Region(dim=self._dim) for _ in range(self._n_regions)]
        self._all_x = np.empty((0, self._dim), dtype=float)
        self._all_y = np.empty(0, dtype=float)
        self._next = 0

    @property
    def dim(self) -> int:
        """Dimensionality of the search space."""
        return self._dim

    @property
    def done(self) -> bool:
        """Always False; the driver decides when the budget is spent."""
        return False

    @property
    def regions(self) -> list[Region]:
        """The current trust regions."""
        return list(self._regions)

    def ask(self, n: int) -> np.ndarray:
        """Propose points, taking each region in turn.

        Parameters
        ----------
        n
            How many points are wanted.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, dim)``. Random points until the regions have enough
            data to fit a local model.
        """
        points = []
        for _ in range(int(n)):
            region = self._regions[self._next % self._n_regions]
            self._next += 1
            points.append(self._propose(region))
        return np.array(points, dtype=float)

    def tell(self, u: np.ndarray, losses: np.ndarray) -> None:
        """Absorb evaluations, assigning each to its nearest region.

        Parameters
        ----------
        u
            Points of shape ``(m, dim)``.
        losses
            Their losses, shape ``(m,)``.
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        losses = np.asarray(losses, dtype=float).ravel()

        for point, loss in zip(u, losses):
            value = float(loss) if np.isfinite(loss) else 1e6
            self._all_x = np.vstack([self._all_x, point])
            self._all_y = np.append(self._all_y, value)
            self._assign(point).observe(point, value)

        for region in self._regions:
            if region.exhausted:
                self._restart(region)

    def _assign(self, point: np.ndarray) -> Region:
        """Choose the region a new observation belongs to.

        Unseeded regions are filled first, so every region gets a centre
        before any of them starts competing for points.
        """
        empty = [r for r in self._regions if r.best_x is None]
        if empty:
            return empty[0]
        centres = np.array([r.best_x for r in self._regions])
        return self._regions[int(np.argmin(np.linalg.norm(centres - point, axis=1)))]

    def _propose(self, region: Region) -> np.ndarray:
        """Generate one candidate inside a region's trust box."""
        if len(region.x) < max(4, self._dim // 2):
            return self._rng.random(self._dim)

        lower, upper = region.bounds()
        candidates = self._candidates(region, lower, upper)
        scores = self._score(region, candidates)

        order = np.argsort(scores)
        for index in order:
            if self._far_enough(candidates[index], region):
                return candidates[index]
        return candidates[order[0]]

    def _candidates(
        self,
        region: Region,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> np.ndarray:
        """Draw raw candidates inside the trust box.

        Perturbation masking is used rather than a fresh draw in every
        dimension: in high dimensions, changing every coordinate at once
        lands far from the incumbent and wastes the trust region.
        """
        count = min(CANDIDATE_CAP, max(200, 40 * self._dim))
        raw = lower + (upper - lower) * self._rng.random((count, self._dim))

        probability = min(1.0, 20.0 / self._dim)
        mask = self._rng.random((count, self._dim)) < probability
        empty = ~mask.any(axis=1)
        mask[empty, self._rng.integers(self._dim, size=int(empty.sum()))] = True

        centre = region.best_x if region.best_x is not None else raw[0]
        return np.where(mask, raw, centre)

    def _score(self, region: Region, candidates: np.ndarray) -> np.ndarray:
        """Score candidates with a local model, or by distance if it fails."""
        try:
            return self._gp_score(region, candidates)
        except Exception:
            # Without a usable model, prefer candidates far from what has
            # already been tried in this region.
            distances = np.linalg.norm(
                candidates[:, None, :] - region.x[None, :, :], axis=-1
            )
            return -distances.min(axis=1)

    def _gp_score(self, region: Region, candidates: np.ndarray) -> np.ndarray:
        """Thompson sample from a Gaussian process fitted to the region."""
        import warnings

        import torch
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.constraints import GreaterThan
        from gpytorch.mlls import ExactMarginalLogLikelihood

        # Near-duplicate points make the covariance matrix ill-conditioned;
        # the added jitter is the library handling it, not a problem to report.
        warnings.filterwarnings("ignore", message="A not p.d.")

        keep = np.argsort(region.y)[: self._keep]
        train_x = torch.tensor(region.x[keep], dtype=torch.double)
        train_y = torch.tensor(region.y[keep], dtype=torch.double).unsqueeze(-1)

        model = SingleTaskGP(train_x, train_y, outcome_transform=Standardize(m=1))
        model.likelihood.noise_covar.register_constraint("raw_noise", GreaterThan(1e-5))
        try:
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        except Exception:
            model.likelihood.noise = torch.tensor(1e-3, dtype=torch.double)

        with torch.no_grad():
            posterior = model.posterior(torch.tensor(candidates, dtype=torch.double))
            return posterior.rsample().squeeze(0).squeeze(-1).numpy()

    def _far_enough(self, point: np.ndarray, region: Region) -> bool:
        """Reject proposals that fall inside another region's territory."""
        for other in self._regions:
            if other is region or other.best_x is None:
                continue
            if np.linalg.norm(point - other.best_x) < self._min_separation:
                return False
        return True

    def _restart(self, region: Region) -> None:
        """Move a collapsed region somewhere new.

        Not to the global best: re-centring there is what collapses a
        multi-region search onto one basin. The new centre is the promising
        evaluated point that is furthest from every other region's centre.
        """
        region.length = INITIAL_LENGTH
        region.success_count = 0
        region.fail_count = 0
        region.restarts += 1

        centre = self._most_isolated(region)
        if centre is None:
            centre = self._rng.random(self._dim)

        region.best_x = np.asarray(centre, dtype=float).copy()
        region.best_value = float("inf")
        region.x = region.best_x[None, :].copy()
        region.y = np.array([self._value_at(region.best_x)], dtype=float)

    def _most_isolated(self, region: Region) -> np.ndarray | None:
        """Find the promising point furthest from the other regions' centres."""
        if len(self._all_x) == 0:
            return None

        cutoff = float(np.percentile(self._all_y, 50))
        promising = self._all_x[self._all_y <= cutoff]
        if len(promising) == 0:
            return None

        centres = [r.best_x for r in self._regions if r is not region and r.best_x is not None]
        if not centres:
            return promising[int(np.argmin(self._all_y[self._all_y <= cutoff]))]

        distances = np.linalg.norm(
            promising[:, None, :] - np.array(centres)[None, :, :], axis=-1
        ).min(axis=1)
        return promising[int(np.argmax(distances))]

    def _value_at(self, point: np.ndarray) -> float:
        """Recall the loss recorded at an already-evaluated point."""
        if len(self._all_x) == 0:
            return float("inf")
        distances = np.linalg.norm(self._all_x - point, axis=1)
        nearest = int(np.argmin(distances))
        return float(self._all_y[nearest]) if distances[nearest] < 1e-12 else float("inf")
