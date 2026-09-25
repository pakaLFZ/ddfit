"""Quasi-random seeding.

A scrambled Sobol sequence covers the hypercube far more evenly than uniform
sampling, which matters twice over here: it gives the search a fair start,
and it gives the later degeneracy mapping an unbiased picture of where the
model is valid at all.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc


class SobolSeeder:
    """Emits a scrambled Sobol sequence, once.

    Parameters
    ----------
    dim
        Dimensionality of the search space.
    budget
        How many points to emit in total.
    seed
        Seed for the scramble. None draws one at random.
    skip
        Advance the sequence by this many points before emitting. Used to
        continue a sequence that a previous run started.
    """

    name = "sobol"

    def __init__(
        self,
        dim: int,
        budget: int,
        seed: int | None = None,
        skip: int = 0,
    ) -> None:
        self._dim = int(dim)
        self._budget = int(budget)
        self._engine = qmc.Sobol(d=self._dim, scramble=True, seed=seed)
        if skip > 0:
            self._engine.fast_forward(int(skip))
        self._emitted = 0

    @property
    def dim(self) -> int:
        """Dimensionality of the search space."""
        return self._dim

    @property
    def done(self) -> bool:
        """True once the whole budget has been emitted."""
        return self._emitted >= self._budget

    @property
    def emitted(self) -> int:
        """How many points have been emitted so far."""
        return self._emitted

    def ask(self, n: int) -> np.ndarray:
        """Emit the next points of the sequence.

        Parameters
        ----------
        n
            How many points are wanted.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(m, dim)`` where ``m`` is ``n`` capped by the
            remaining budget; empty once exhausted.
        """
        remaining = max(0, self._budget - self._emitted)
        count = min(int(n), remaining)
        if count == 0:
            return np.empty((0, self._dim), dtype=float)
        points = self._engine.random(count)
        self._emitted += count
        return points

    def tell(self, u: np.ndarray, losses: np.ndarray) -> None:
        """Ignore results; a Sobol sequence does not adapt.

        Parameters
        ----------
        u
            Evaluated points.
        losses
            Their losses.
        """
        return None


def latin_hypercube(dim: int, n: int, seed: int | None = None) -> np.ndarray:
    """Draw a Latin hypercube sample.

    Used where a one-off space-filling batch is wanted without the state of a
    sequence, such as seeding the mapping phase.

    Parameters
    ----------
    dim
        Dimensionality.
    n
        Number of points.
    seed
        Random seed.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(n, dim)`` in [0, 1].
    """
    return qmc.LatinHypercube(d=int(dim), seed=seed).random(int(n))
