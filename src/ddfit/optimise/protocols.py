"""The interface every search backend implements.

Deliberately ask-and-tell rather than "here is a function, go optimise it".
The driver owns the process pool, the cache and the store; a backend only
proposes points and absorbs results. That keeps backends small, makes them
interchangeable, and lets results arrive out of order, which is what allows
workers to stay busy when run times vary from one second to fifteen.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Optimiser(Protocol):
    """Proposes points in the unit hypercube and learns from their losses."""

    name: str

    @property
    def dim(self) -> int:
        """Dimensionality of the search space."""

    def ask(self, n: int) -> np.ndarray:
        """Propose points to evaluate.

        Parameters
        ----------
        n
            How many points are wanted. A backend may return fewer.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(m, dim)`` with values in [0, 1], ``m <= n``.
        """

    def tell(self, u: np.ndarray, losses: np.ndarray) -> None:
        """Absorb evaluated points.

        Parameters
        ----------
        u
            Points of shape ``(m, dim)``.
        losses
            Their losses, shape ``(m,)``. Failed evaluations arrive as a
            large finite value rather than being withheld, because knowing
            where the model breaks is part of the landscape.
        """

    @property
    def done(self) -> bool:
        """True when the backend has nothing further to propose."""


def clip_unit(u: np.ndarray) -> np.ndarray:
    """Clip points into the unit hypercube.

    Parameters
    ----------
    u
        Array of any shape.

    Returns
    -------
    numpy.ndarray
        The same shape, with every value in [0, 1].
    """
    return np.clip(np.asarray(u, dtype=float), 0.0, 1.0)


def reflect_unit(u: np.ndarray) -> np.ndarray:
    """Fold points back into the unit hypercube by reflection.

    Reflection is preferred to clipping inside a mutation operator: clipping
    piles candidates onto the boundary, which then looks like a cluster of
    solutions sitting exactly on a bound.

    Parameters
    ----------
    u
        Array of any shape.

    Returns
    -------
    numpy.ndarray
        The same shape, with every value in [0, 1].
    """
    folded = np.abs(np.asarray(u, dtype=float))
    folded = np.mod(folded, 2.0)
    return np.where(folded > 1.0, 2.0 - folded, folded)
