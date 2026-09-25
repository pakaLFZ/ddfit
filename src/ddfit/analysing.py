"""The analysis stages, as functions over a study.

Kept out of the study facade so that the facade stays a short list of what a
study can do, and so these stages can be read as the pipeline they are:
map the region, propose regions, confirm them, then explain them.
"""

from __future__ import annotations

import numpy as np

from ddfit.analyse.basins import (
    BasinReport,
    build_report,
    confirm,
    propose_clusters,
    select_threshold,
)
from ddfit.analyse.mapping import MappingPlan, plan
from ddfit.analyse.sloppy import CurvatureReport, analyse_curvature
from ddfit.analyse.terms import TermDiagnosis, diagnose
from ddfit.store import queries

MIN_TRIALS_TO_MAP = 10


def threshold_for(study, override: float | None, losses: np.ndarray) -> float:
    """Decide the loss level that counts as "fits about as well".

    Parameters
    ----------
    study
        The study, for its analyse settings.
    override
        An explicit threshold, or None to compute one.
    losses
        Losses of the successful trials.

    Returns
    -------
    float
    """
    if override is not None:
        return float(override)
    settings = study.config.analyse
    return select_threshold(
        losses,
        settings.threshold_factor,
        settings.threshold_mode,
        settings.min_candidates,
    )


def map_region(
    study,
    threshold: float | None = None,
    n_simulate: int | None = None,
    n_parallel: int | None = None,
    seed: int | None = None,
    show_progress: bool = True,
) -> MappingPlan:
    """Simulate a deliberate spread of points across the near-optimal region.

    Run between a search and a basin analysis. A search concentrates its
    points where it is succeeding, so its history is a poor survey of the
    region it ended in; on a 700-evaluation study only eight trials fell
    within 25% of the best loss. This stage fits a surrogate to everything
    already run, proposes candidates across the whole near-optimal region,
    thins them so they spread rather than clump, and simulates them for real.

    Parameters
    ----------
    study
        The study to work on.
    threshold
        Loss level defining the region. Defaults to the study's setting.
    n_simulate
        How many points to simulate. Defaults to ``analyse.resimulate``.
    n_parallel
        Worker processes.
    seed
        Random seed.
    show_progress
        Print a progress line.

    Returns
    -------
    MappingPlan
        What was proposed and what was simulated. Results land in the store,
        so a following basin analysis picks them up automatically.

    Raises
    ------
    ValueError
        If there are too few successful trials to fit a surrogate to.
    """
    settings = study.config.analyse
    u, losses, _ = queries.normalised_matrix(study.store, status="ok")
    if len(u) < MIN_TRIALS_TO_MAP:
        raise ValueError(
            f"need at least {MIN_TRIALS_TO_MAP} successful trials; run fit() first"
        )

    cut = threshold_for(study, threshold, losses)
    chosen = plan(
        u,
        losses,
        threshold=cut,
        n_simulate=int(n_simulate if n_simulate is not None else settings.resimulate),
        n_propose=settings.map_samples,
        seed=seed,
    )
    if show_progress:
        print(f"  {chosen.describe()}")

    study.simulate_points(
        chosen.points,
        phase="map",
        n_parallel=n_parallel,
        show_progress=show_progress,
    )
    return chosen


def find_basins(
    study,
    threshold: float | None = None,
    min_cluster_size: int | None = None,
    barrier_points: int | None = None,
    n_parallel: int | None = None,
    confirm_barriers: bool = True,
) -> BasinReport:
    """Find the distinct parameter regions that fit the data equally well.

    Clusters the near-optimal trials to propose candidate regions, then
    confirms each pair is genuinely separate by simulating along the line
    between them. Candidates with no measured barrier between them are merged.

    Parameters
    ----------
    study
        The study to work on.
    threshold
        Loss level defining "fits about as well". Defaults to the study's
        setting, widened until enough trials qualify.
    min_cluster_size
        Smallest group of trials that counts as a candidate region.
    barrier_points
        Simulations per pair when testing for a barrier.
    n_parallel
        Worker processes for the confirmation simulations.
    confirm_barriers
        Run the confirmation stage. Turning it off returns the raw clustering,
        which is a proposal only and must not be reported as a basin count.

    Returns
    -------
    BasinReport

    Raises
    ------
    ValueError
        If no successful trials have been scored yet.
    """
    settings = study.config.analyse
    u_all, losses_all, keys_all = queries.normalised_matrix(study.store, status="ok")
    if len(u_all) == 0:
        raise ValueError("no successful trials yet; run fit() first")

    cut = threshold_for(study, threshold, losses_all)
    keep = np.isfinite(losses_all) & (losses_all <= cut)
    u, losses = u_all[keep], losses_all[keep]
    keys = [key for key, take in zip(keys_all, keep) if take]
    if len(u) == 0:
        raise ValueError(f"no trials at or below the threshold {cut:.4g}")

    size = int(
        min_cluster_size if min_cluster_size is not None else settings.min_cluster_size
    )
    labels = propose_clusters(u, min_cluster_size=size)
    proposal_order, representatives, rep_losses = _representatives(labels, u, losses)

    groups: list[list[int]] = [[index] for index in range(len(proposal_order))]
    barriers: list = []
    used = 0
    if confirm_barriers and len(proposal_order) > 1:
        groups, barriers, used = confirm(
            np.array(representatives),
            np.array(rep_losses),
            lambda points: study.simulate_points(
                points, phase="barrier", n_parallel=n_parallel
            ),
            threshold=cut,
            barrier_points=int(
                barrier_points
                if barrier_points is not None
                else settings.barrier_points
            ),
            barrier_margin=settings.barrier_margin,
        )

    return build_report(
        u=u,
        losses=losses,
        keys=keys,
        labels=labels,
        groups=groups,
        proposal_order=proposal_order,
        space=study.space,
        threshold=cut,
        barriers=barriers,
        simulations_used=used,
        units=study.units.as_dict(),
    )


def _representatives(
    labels: np.ndarray,
    u: np.ndarray,
    losses: np.ndarray,
) -> tuple[list[int], list[np.ndarray], list[float]]:
    """Pick the best trial in each proposed cluster.

    Parameters
    ----------
    labels
        Cluster label per trial; -1 marks unassigned points.
    u
        Normalised coordinates.
    losses
        Losses, in the same order.

    Returns
    -------
    tuple
        ``(labels_in_order, points, losses)``.
    """
    order = sorted(int(label) for label in set(labels) if label != -1)
    points, values = [], []
    for label in order:
        mask = labels == label
        best = int(np.argmin(np.where(mask, losses, np.inf)))
        points.append(u[best])
        values.append(float(losses[best]))
    return order, points, values


def diagnose_terms(study, report: BasinReport) -> TermDiagnosis:
    """Decide whether the basins' equal losses are real or weight-induced.

    Parameters
    ----------
    study
        The study the report came from.
    report
        A basin report.

    Returns
    -------
    TermDiagnosis
        Worth running before believing any basin count: some apparent
        multi-modality is created by the loss weights rather than by the data.
    """
    keys = [key for basin in report.basins for key in basin.members]
    return diagnose(
        report, queries.terms_frame(study.store, keys), study.loss_model.weights
    )


def curvature(study, report: BasinReport, basin_index: int = 0) -> CurvatureReport:
    """Find which parameter combinations one basin leaves unconstrained.

    Fits a quadratic to the trials already inside the basin, so this costs no
    simulations.

    Parameters
    ----------
    study
        The study the report came from.
    report
        A basin report.
    basin_index
        Which basin to analyse.

    Returns
    -------
    CurvatureReport

    Raises
    ------
    IndexError
        If the basin index is out of range.
    """
    basin = report.basins[basin_index]
    members = set(basin.members)
    u, losses, keys = queries.normalised_matrix(study.store, status="ok")
    mask = np.array([key in members for key in keys], dtype=bool)
    return analyse_curvature(
        u[mask], losses[mask], basin.representative, study.space.names
    )


def rescore(study) -> int:
    """Recompute losses whose configuration no longer matches.

    Parameters
    ----------
    study
        The study to rescore.

    Returns
    -------
    int
        How many trials were rescored. Uses stored curves only; nothing is
        re-simulated, which is the reason curves are kept at all.
    """
    model = study.loss_model
    stale = queries.stale_loss_keys(study.store, model.hash)
    if not stale:
        return 0

    rescored = 0
    for key in stale:
        record = study.store.get(key, with_curves=True)
        if record is None or not record.curves:
            continue
        value = model.score(record.curves)
        record.loss = value.scalar
        record.loss_terms = value.terms
        record.loss_hash = model.hash
        study.store.put(record)
        rescored += 1
    study.store.flush()
    return rescored
