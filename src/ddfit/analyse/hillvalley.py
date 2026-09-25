"""The hill-valley test: are two good solutions really in different basins?

Clustering alone cannot answer that. A clustering algorithm partitions
whatever points it is given, so it will report two groups whether the loss
landscape has two basins or the sampler simply visited two parts of one long
valley. The distinction matters: the first is a genuine ambiguity in the
model that must be reported, the second is an artefact that must not be.

The test (Ursem, 1999; used as the basin decider in HillVallEA, Maree 2018)
settles it by simulation rather than inference. Walk along the straight line
between two candidate solutions and evaluate a handful of points on the way.
If every intermediate point is about as good as the endpoints, the two sit in
one connected region. If the loss rises above a threshold somewhere between
them, there is a ridge, and they are genuinely separate answers.

It is cheap — a few simulations per pair — and it is immune to the failure
mode that makes a two-dimensional embedding untrustworthy, because it never
projects anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Barrier:
    """Outcome of testing one pair of candidate solutions.

    Attributes
    ----------
    separate
        True when a loss barrier was measured between the two.
    peak_loss
        Highest loss found on the connecting line.
    peak_position
        Where that peak sat, 0 at the first solution and 1 at the second.
    endpoint_loss
        The worse of the two endpoint losses, which the peak is judged against.
    threshold
        Loss level a point had to exceed to count as a barrier.
    losses
        Losses at every sampled point along the line, endpoints included.
    evaluated
        How many intermediate points produced a usable simulation.
    """

    separate: bool
    peak_loss: float
    peak_position: float
    endpoint_loss: float
    threshold: float
    losses: np.ndarray
    evaluated: int

    @property
    def height(self) -> float:
        """How far the barrier rises above the worse endpoint."""
        return float(self.peak_loss - self.endpoint_loss)

    def describe(self) -> str:
        """One-line summary of the test."""
        if self.evaluated == 0:
            return "no usable simulations along the connecting line"
        verdict = "separate basins" if self.separate else "one connected region"
        return (
            f"{verdict}: peak loss {self.peak_loss:.4g} at {self.peak_position:.0%} "
            f"of the way across, endpoints at {self.endpoint_loss:.4g}, "
            f"threshold {self.threshold:.4g}"
        )


def ladder(a: np.ndarray, b: np.ndarray, n_points: int = 5) -> np.ndarray:
    """Build the intermediate points between two solutions.

    Parameters
    ----------
    a, b
        Normalised coordinates of the two solutions.
    n_points
        How many intermediate points to place, excluding the endpoints.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_points, dim)``, evenly spaced strictly between ``a`` and
        ``b``.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    fractions = np.linspace(0.0, 1.0, int(n_points) + 2)[1:-1]
    return np.array([a + t * (b - a) for t in fractions])


def judge(
    loss_a: float,
    loss_b: float,
    intermediate: np.ndarray,
    threshold: float,
    n_points: int,
) -> Barrier:
    """Decide whether measured intermediate losses constitute a barrier.

    Parameters
    ----------
    loss_a, loss_b
        Losses at the two endpoints.
    intermediate
        Losses along the connecting line, in order. NaN marks a point that
        could not be simulated.
    threshold
        Loss level above which a point counts as a barrier. A point the
        solver could not evaluate at all also counts, since a region of
        invalid physics between two solutions separates them just as
        effectively as a high-loss ridge.
    n_points
        How many intermediate points were requested, used to report position.

    Returns
    -------
    Barrier
    """
    intermediate = np.asarray(intermediate, dtype=float).ravel()
    endpoint = float(max(loss_a, loss_b))
    positions = np.linspace(0.0, 1.0, len(intermediate) + 2)[1:-1]

    usable = np.isfinite(intermediate)
    if usable.size and not usable.all():
        # An unsimulable gap is itself a barrier.
        failed_at = float(positions[~usable][0]) if positions.size else 0.5
        return Barrier(
            separate=True,
            peak_loss=float("inf"),
            peak_position=failed_at,
            endpoint_loss=endpoint,
            threshold=threshold,
            losses=_with_endpoints(loss_a, intermediate, loss_b),
            evaluated=int(np.count_nonzero(usable)),
        )

    if not usable.any():
        return Barrier(
            separate=False,
            peak_loss=float("nan"),
            peak_position=float("nan"),
            endpoint_loss=endpoint,
            threshold=threshold,
            losses=_with_endpoints(loss_a, intermediate, loss_b),
            evaluated=0,
        )

    peak_index = int(np.nanargmax(intermediate))
    peak = float(intermediate[peak_index])
    return Barrier(
        separate=peak > threshold,
        peak_loss=peak,
        peak_position=float(positions[peak_index]),
        endpoint_loss=endpoint,
        threshold=threshold,
        losses=_with_endpoints(loss_a, intermediate, loss_b),
        evaluated=int(np.count_nonzero(usable)),
    )


def merge_connected(
    n_items: int,
    separate: dict[tuple[int, int], bool],
) -> list[list[int]]:
    """Group candidates that no barrier separates.

    Any two candidates with no measured barrier between them belong to the
    same basin, and that relation is transitive: if A connects to B and B to
    C, all three are one basin even if A and C were never compared directly.

    Parameters
    ----------
    n_items
        Number of candidates.
    separate
        Maps an ``(i, j)`` pair with ``i < j`` to whether a barrier was found.
        Pairs that were not tested are treated as connected.

    Returns
    -------
    list[list[int]]
        Groups of candidate indices, each sorted, ordered by first member.
    """
    parent = list(range(n_items))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for (i, j), is_separate in separate.items():
        if not is_separate:
            root_i, root_j = find(i), find(j)
            if root_i != root_j:
                parent[max(root_i, root_j)] = min(root_i, root_j)

    groups: dict[int, list[int]] = {}
    for index in range(n_items):
        groups.setdefault(find(index), []).append(index)
    return [sorted(members) for _, members in sorted(groups.items())]


def _with_endpoints(
    loss_a: float,
    intermediate: np.ndarray,
    loss_b: float,
) -> np.ndarray:
    """Assemble the full loss profile including both endpoints."""
    return np.concatenate([[loss_a], np.asarray(intermediate, dtype=float), [loss_b]])
