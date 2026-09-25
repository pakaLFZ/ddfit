"""An optimiser that proposes a list of points already decided elsewhere.

The analysis stages need to simulate specific points: a thinned sample of a
near-optimal region, or the rungs of a ladder between two candidate basins.
Wrapping those as an ask-and-tell backend means they run through the same
driver as a search, and so inherit its worker pool, its cache reuse, its
store writes and its clean interruption, rather than growing a second,
slightly different execution path.
"""

from __future__ import annotations

import numpy as np


class PointList:
    """Emits a predetermined list of points, once each.

    Parameters
    ----------
    points
        Array of shape ``(n, dim)`` in the unit hypercube.
    name
        Label recorded as the source of the resulting trials.
    """

    def __init__(self, points: np.ndarray, name: str = "list") -> None:
        self._points = np.atleast_2d(np.asarray(points, dtype=float))
        self.name = name
        self._index = 0
        self._results: list[tuple[np.ndarray, float]] = []

    @property
    def dim(self) -> int:
        """Dimensionality of the points."""
        return int(self._points.shape[1]) if self._points.size else 0

    @property
    def done(self) -> bool:
        """True once every point has been proposed."""
        return self._index >= len(self._points)

    @property
    def remaining(self) -> int:
        """How many points are still to be proposed."""
        return max(0, len(self._points) - self._index)

    def ask(self, n: int) -> np.ndarray:
        """Emit the next points from the list.

        Parameters
        ----------
        n
            How many points are wanted.

        Returns
        -------
        numpy.ndarray
            Shape ``(m, dim)``; empty once the list is exhausted.
        """
        stop = min(self._index + int(n), len(self._points))
        chunk = self._points[self._index : stop]
        self._index = stop
        return chunk

    def tell(self, u: np.ndarray, losses: np.ndarray) -> None:
        """Record results so the caller can read them back in order.

        Parameters
        ----------
        u
            Evaluated points.
        losses
            Their losses.
        """
        u = np.atleast_2d(np.asarray(u, dtype=float))
        losses = np.asarray(losses, dtype=float).ravel()
        for point, loss in zip(u, losses):
            self._results.append((point.copy(), float(loss)))

    def losses_in_order(self) -> np.ndarray:
        """Return the losses aligned with the original point order.

        Results arrive out of order because the driver is asynchronous, so
        they are matched back to the input list by position.

        Returns
        -------
        numpy.ndarray
            Shape ``(n,)``, NaN where a point produced no result.
        """
        out = np.full(len(self._points), np.nan, dtype=float)
        if not self._results:
            return out

        evaluated = np.array([point for point, _ in self._results])
        values = np.array([loss for _, loss in self._results])
        for index, point in enumerate(self._points):
            distances = np.linalg.norm(evaluated - point, axis=1)
            nearest = int(np.argmin(distances))
            if distances[nearest] < 1e-12:
                out[index] = values[nearest]
        return out
