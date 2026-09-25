"""Find the distinct parameter regions that fit the data equally well.

The pipeline is propose, then confirm, then describe.

**Propose.** Cluster the near-optimal trials in normalised parameter space.
Clustering here is a proposal mechanism only. It is density-based
(``HDBSCAN``) rather than centroid-based because basins in this model are not
ellipsoidal blobs of a known count, and because points the search merely
passed through should be left unassigned rather than forced into a group.

**Confirm.** Measure the loss barrier between every pair of proposed
representatives by simulating along the line between them. Proposals with no
barrier between them are merged. This is a hard gate: a basin that no
measurement separates from another is not reported as separate, which is the
single rule that stops a sampling artefact being published as physics.

**Describe.** For each surviving basin, report where it sits, how wide it is
in each parameter, how good it gets, and how its loss divides between terms.
"""

from __future__ import annotations

import numpy as np

from ddfit.analyse.hillvalley import Barrier, judge, ladder, merge_connected
from ddfit.analyse.report import Basin, BasinReport
from ddfit.space import ParameterSpace

NOISE_LABEL = -1
MIN_POINTS_TO_CLUSTER = 12
MIN_CLUSTER_FLOOR = 4
"""Smallest group HDBSCAN is ever asked for.

Below about four points a "cluster" is not evidence of anything, whatever the
density estimate says.
"""


def select_threshold(
    losses: np.ndarray,
    factor: float = 1.25,
    mode: str = "factor",
    min_candidates: int = 30,
) -> float:
    """Choose the loss level that defines "fits about as well".

    Parameters
    ----------
    losses
        Losses of all successful trials.
    factor
        Multiplier on the best loss when ``mode`` is ``factor``.
    mode
        ``factor`` multiplies the best loss. ``knee`` looks for the elbow of
        the sorted loss curve, which adapts to how sharply the landscape
        separates good fits from poor ones.
    min_candidates
        Widen the threshold if fewer than this many trials qualify. Zero
        disables the widening.

    Returns
    -------
    float

    Notes
    -----
    The widening exists because a multiple of the best loss is fragile when
    the best point is exceptional. In one real study a hand-fitted parameter
    set scored 0.478 while the search's own best was 0.742, so a threshold of
    1.25 times the best admitted two trials out of six hundred and the
    analysis had nothing to work with. Anchoring on a lone outlier describes
    that point, not the region around it.

    This is deliberately not phrased as a confidence region. The loss is a
    hand-weighted sum of shape and coverage terms, not a likelihood, so a
    chi-square threshold would give the number a statistical meaning it does
    not have.
    """
    finite = np.asarray(losses, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("inf")

    best = float(np.min(finite))
    ordered = np.sort(finite)

    if mode == "knee" and ordered.size >= 10:
        # Knee of the sorted-loss curve: the point furthest from the straight
        # line joining its first and last values.
        x = np.linspace(0.0, 1.0, ordered.size)
        y = (ordered - ordered[0]) / max(ordered[-1] - ordered[0], 1e-12)
        threshold = float(ordered[int(np.argmax(np.abs(y - x)))])
    else:
        threshold = best * float(factor)

    wanted = int(min_candidates)
    if wanted > 0 and int(np.count_nonzero(ordered <= threshold)) < wanted:
        threshold = float(ordered[min(wanted, ordered.size) - 1])
    return threshold


def propose_clusters(
    u: np.ndarray,
    min_cluster_size: int = 20,
) -> np.ndarray:
    """Group near-optimal points by density in parameter space.

    Parameters
    ----------
    u
        Normalised coordinates, shape ``(n, dim)``.
    min_cluster_size
        Smallest group that counts as a candidate region.

    Returns
    -------
    numpy.ndarray
        Cluster label per point; ``-1`` marks points left unassigned.

    Raises
    ------
    ImportError
        If scikit-learn is too old to provide HDBSCAN.
    """
    if len(u) < MIN_POINTS_TO_CLUSTER:
        return np.zeros(len(u), dtype=int)

    try:
        from sklearn.cluster import HDBSCAN
    except ImportError as exc:
        raise ImportError(
            "basin analysis needs scikit-learn 1.3 or newer for HDBSCAN"
        ) from exc

    # Scale the requested size down when there are few candidates. A minimum
    # that happens to exceed a quarter of the sample collapses everything into
    # one group, which then reads as "the fit has one answer" when it only
    # means the clustering was asked for groups larger than the data contains.
    # Erring small is the safe direction: a spurious split is merged again by
    # the barrier measurement, whereas a missed split is never revisited.
    size = max(MIN_CLUSTER_FLOOR, min(int(min_cluster_size), len(u) // 4))
    labels = HDBSCAN(min_cluster_size=size, min_samples=None).fit_predict(u)
    if np.all(labels == NOISE_LABEL):
        # Density found no structure; treat the whole set as one candidate
        # rather than reporting nothing at all.
        return np.zeros(len(u), dtype=int)
    return labels


def confirm(
    representatives: np.ndarray,
    representative_losses: np.ndarray,
    simulate,
    threshold: float,
    barrier_points: int = 5,
    barrier_margin: float = 1.0,
) -> tuple[list[list[int]], list[tuple[int, int, Barrier]], int]:
    """Test every pair of proposals for a loss barrier and merge what connects.

    Parameters
    ----------
    representatives
        Normalised coordinates of the proposals, shape ``(k, dim)``.
    representative_losses
        Their losses, shape ``(k,)``.
    simulate
        Callable taking an array of points and returning their losses. Points
        already in the store are answered from it rather than re-simulated.
    threshold
        Near-optimal loss level.
    barrier_points
        Intermediate points simulated per pair.
    barrier_margin
        A peak must exceed ``threshold * barrier_margin`` to count. Values
        above one demand a clearer ridge before declaring two basins.

    Returns
    -------
    tuple
        ``(groups, barriers, n_simulated)``.
    """
    count = len(representatives)
    if count < 2:
        return [[index] for index in range(count)], [], 0

    pairs = [(i, j) for i in range(count) for j in range(i + 1, count)]
    points = np.vstack(
        [ladder(representatives[i], representatives[j], barrier_points) for i, j in pairs]
    )
    losses = np.asarray(simulate(points), dtype=float)

    barriers: list[tuple[int, int, Barrier]] = []
    separate: dict[tuple[int, int], bool] = {}
    cut = float(threshold) * float(barrier_margin)

    for position, (i, j) in enumerate(pairs):
        start = position * barrier_points
        segment = losses[start : start + barrier_points]
        barrier = judge(
            float(representative_losses[i]),
            float(representative_losses[j]),
            segment,
            cut,
            barrier_points,
        )
        barriers.append((i, j, barrier))
        separate[(i, j)] = barrier.separate

    return merge_connected(count, separate), barriers, len(points)


def build_report(
    u: np.ndarray,
    losses: np.ndarray,
    keys: list[str],
    labels: np.ndarray,
    groups: list[list[int]],
    proposal_order: list[int],
    space: ParameterSpace,
    threshold: float,
    barriers: list[tuple[int, int, Barrier]],
    simulations_used: int,
    units: dict[str, str] | None = None,
) -> BasinReport:
    """Assemble the final report from confirmed groups of proposals.

    Parameters
    ----------
    u
        Normalised coordinates of the near-optimal trials.
    losses
        Their losses.
    keys
        Their trial keys.
    labels
        Cluster label per trial.
    groups
        Proposal indices merged into basins.
    proposal_order
        Cluster label corresponding to each proposal index.
    space
        Parameter space, for converting to physical units.
    threshold
        Near-optimal loss level used.
    barriers
        Measured barriers, for the report.
    simulations_used
        How many simulations the confirmation stage consumed.
    units
        Parameter name to unit, so the report can state units explicitly.

    Returns
    -------
    BasinReport
    """
    basins: list[Basin] = []
    for group in groups:
        wanted = {proposal_order[index] for index in group}
        mask = np.isin(labels, list(wanted))
        if not mask.any():
            continue

        member_u = u[mask]
        member_loss = losses[mask]
        member_keys = [key for key, keep in zip(keys, mask) if keep]
        best = int(np.argmin(member_loss))

        basins.append(
            Basin(
                index=0,
                key=member_keys[best],
                representative=member_u[best].copy(),
                physical=space.resolved_values(member_u[best]),
                size=int(mask.sum()),
                loss_min=float(np.min(member_loss)),
                loss_median=float(np.median(member_loss)),
                extent=_extent(member_u, space),
                spread=float(np.mean(np.linalg.norm(member_u - member_u[best], axis=1))),
                members=member_keys,
            )
        )

    basins.sort(key=lambda basin: basin.loss_min)
    for position, basin in enumerate(basins):
        basin.index = position

    return BasinReport(
        basins=basins,
        threshold=float(threshold),
        best_loss=float(np.min(losses)) if len(losses) else float("nan"),
        n_candidates=len(u),
        n_proposed=len(proposal_order),
        barriers=barriers,
        simulations_used=simulations_used,
        units=dict(units or {}),
        bounds=space.resolved_bounds(),
        fixed=space.fixed_values(),
    )


def _extent(member_u: np.ndarray, space: ParameterSpace) -> dict[str, tuple[float, float]]:
    """Per-parameter 5th to 95th percentile range, in physical units.

    Computed over the resolved, qualified values rather than the raw search
    coordinates, so the keys match those of ``Basin.physical`` and so derived
    parameters such as ``mu_p`` get a real range instead of being absent.
    """
    resolved = [space.resolved_values(point) for point in member_u]
    if not resolved:
        return {}
    if len(resolved) == 1:
        return {name: (value, value) for name, value in resolved[0].items()}

    names = list(resolved[0])
    matrix = np.array([[row[name] for name in names] for row in resolved], dtype=float)
    lo = np.percentile(matrix, 5, axis=0)
    hi = np.percentile(matrix, 95, axis=0)
    return {
        name: (float(low), float(high))
        for name, low, high in zip(names, lo, hi)
    }
