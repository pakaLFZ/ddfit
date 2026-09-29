"""The best trial of each distinct region of the cache.

A search that keeps several basins alive ends with several good trials that
are neighbours of one another in one basin, and a few good trials elsewhere.
Asking for "the best five" returns the neighbours. This asks instead for the
best trial of each region, where two trials belong to different regions when
they sit far enough apart in normalised parameter space.
"""

from __future__ import annotations

import numpy as np

from ddfit.optimise.polish import distinct_best

REGION_SEPARATION = 0.15
"""Minimum distance, in normalised parameter units, between the highlighted
best points, so each marks a different region rather than neighbours of one."""


def region_leader_indices(u: np.ndarray, losses: np.ndarray, count: int) -> list[int]:
    """Return row indices of the best trial in each of ``count`` distinct regions.

    Regions are separated by :data:`REGION_SEPARATION` in normalised parameter
    space, using :func:`ddfit.optimise.polish.distinct_best`. The order is best
    first.

    Parameters
    ----------
    u
        Normalised coordinates, shape ``(n, dim)``.
    losses
        Loss of each row.
    count
        How many regions to return at most.

    Returns
    -------
    list[int]
        Row indices into ``u``.
    """
    points, _ = distinct_best(u, losses, count, min_distance=REGION_SEPARATION)
    return [int(np.flatnonzero(np.all(u == point, axis=1))[0]) for point in points]
