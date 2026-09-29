"""Reading results back out of a study: curves, measurements, landscape.

Thin by design. Everything here either reshapes what the store already holds
or pairs it with the measurement it was scored against, so that the facade in
:mod:`ddfit.study` stays a list of what a study can do rather than the
implementation of each thing.
"""

from __future__ import annotations

import pandas as pd

from ddfit.analyse.basins import select_threshold
from ddfit.data import load_jv_conditions
from ddfit.store import queries


def best_key(study) -> str:
    """Return the cache id of the lowest loss successful trial.

    Parameters
    ----------
    study
        Open study.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If the cache holds no successful trial.
    """
    best = queries.best(study.store, 1)
    if best.empty:
        raise ValueError("no successful trials in the cache yet; run fit first")
    return str(best["key"].iloc[0])


def curves_frame(study, key: str | None = None) -> pd.DataFrame:
    """Return one trial's simulated curves.

    Parameters
    ----------
    study
        Open study.
    key
        Trial key, as found in the ``key`` column of the trials table.
        Defaults to the best trial.

    Returns
    -------
    pandas.DataFrame

    Raises
    ------
    KeyError
        If the trial stored no curves, which is the case for failures.
    """
    key = key or best_key(study)
    curves = study.store.curves(key)
    if not curves:
        raise KeyError(f"no stored curves for trial {key[:16]}")
    return pd.DataFrame(curves)


def experiment_frame(study) -> pd.DataFrame:
    """Return the experimental JV data as a table.

    Parameters
    ----------
    study
        Open study.

    Returns
    -------
    pandas.DataFrame
        Columns ``label``, ``V`` and ``J``. Current density is in A/m², the
        units of both the measurement files and the solver output; nothing
        converts it anywhere.
    """
    frames = [
        pd.DataFrame({"label": c.label, "V": c.voltage, "J": c.current})
        for c in load_jv_conditions(study.config.jv, study.config.root)
    ]
    return pd.concat(frames, ignore_index=True)


def parameters_of(study, key: str | None = None) -> dict[str, float]:
    """Return the physical parameters of one trial, as written to the solver.

    Parameters held constant appear alongside the searched ones, since both
    were sent to the solver and both describe the device that was simulated.

    Parameters
    ----------
    study
        Open study.
    key
        Trial key. Defaults to the best trial.

    Returns
    -------
    dict[str, float]
        Keyed by ``"<file>.<name>"``.

    Raises
    ------
    KeyError
        If no trial carries that key.
    """
    key = key or best_key(study)
    record = study.store.get(key)
    if record is None:
        raise KeyError(f"no such trial: {key[:16]}")
    return study.space.resolved_values(record.u)


def parameter_table(study, key: str | None = None) -> pd.DataFrame:
    """Return one trial's physical parameters as a table with units.

    Parameters
    ----------
    study
        Open study.
    key
        Trial key. Defaults to the best trial.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``"<file>.<name>"``, with columns ``value`` and ``unit``.
    """
    values = parameters_of(study, key)
    return pd.DataFrame(
        {
            "value": list(values.values()),
            "unit": [study.units.of(name) for name in values],
        },
        index=pd.Index(list(values), name="parameter"),
    )


def plot_fit(study, key: str | None = None, log_current: bool = False, axes=None):
    """Draw one trial's simulated curve over the measurement it was scored on.

    Parameters
    ----------
    study
        Open study.
    key
        Trial to draw. Defaults to the lowest-loss trial in the cache.
    log_current
        Use a symmetric log current axis. Off by default here: the question
        this figure answers is whether the shape of the curve is right, and
        the S-kink and the knee are both features of the linear curve.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.

    Raises
    ------
    ValueError
        If the cache holds no successful trial to draw.
    """
    from ddfit.figures.jv import overlay

    key = key or best_key(study)

    record = study.store.get(key)
    loss = "" if record is None or record.loss is None else f" (loss {record.loss:.4g})"
    curves = curves_frame(study, key)
    measured = experiment_frame(study)
    return overlay(
        (measured["V"], measured["J"]),
        [(f"simulated{loss}", curves["Vext"], curves["Jext"])],
        window=study.window,
        log_current=log_current,
        axes=axes,
    )


def landscape(study, report=None, threshold: float | None = None):
    """Plot every cached trial, shaded by loss, with the good region marked.

    Parameters
    ----------
    study
        Open study.
    report
        Optional basin report; its representatives are marked.
    threshold
        Loss defining the near-optimal region. Defaults to the study's own
        setting, or the report's threshold when one is given.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    from ddfit.figures.landscape import cache_landscape

    u, losses, _ = queries.normalised_matrix(study.store, status="ok")
    failed, _, _ = queries.normalised_matrix(study.store, status="failed")
    cut = _threshold(study, losses, report, threshold)
    return cache_landscape(u, losses, threshold=cut, report=report, failed=failed)


def terrain(
    study,
    method: str = "tsne",
    seed: int = 42,
    regions: int = 3,
    reference: str | None = None,
):
    """Plot every cached trial as a loss terrain, embedded in two dimensions.

    Parameters
    ----------
    study
        Open study.
    method
        ``"tsne"`` (default) or ``"umap"``.
    seed
        Random seed for the embedding.
    regions
        How many distinct regions to mark in red, each by its best trial.
    reference
        Cache id of one successful trial to mark in orange.

    Returns
    -------
    tuple
        ``(figure, axes)``.

    Raises
    ------
    KeyError
        If ``reference`` is not a successful trial in the cache.
    """
    from ddfit.figures.embedding import terrain_landscape

    u, losses, keys = queries.normalised_matrix(study.store, status="ok")
    row = None
    if reference is not None:
        if reference not in keys:
            raise KeyError(f"no successful trial with key {reference!r} in the cache")
        row = keys.index(reference)
    return terrain_landscape(u, losses, method=method, seed=seed,
                             regions=regions, reference=row)


def region_leaders(study, regions: int = 3) -> pd.DataFrame:
    """Rank the best trial of each distinct region, with its parameters.

    These are the trials marked in red on the terrain.

    Parameters
    ----------
    study
        Open study.
    regions
        How many regions to list at most.

    Returns
    -------
    pandas.DataFrame
        One row per region, indexed by rank from 1 (best first), with columns
        ``loss``, ``key`` (the cache id) and one column per physical
        parameter, keyed ``"<file>.<name>"``.
    """
    from ddfit.analyse.regions import region_leader_indices

    u, losses, keys = queries.normalised_matrix(study.store, status="ok")
    rows = []
    for index in region_leader_indices(u, losses, regions):
        rows.append({"loss": float(losses[index]), "key": keys[index],
                     **parameters_of(study, keys[index])})
    frame = pd.DataFrame(rows)
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="rank")
    return frame


def _threshold(study, losses, report, override: float | None) -> float:
    """Resolve the near-optimal loss level from an override, a report or config."""
    if override is not None:
        return override
    if report is not None:
        return report.threshold
    return select_threshold(
        losses,
        study.config.analyse.threshold_factor,
        study.config.analyse.threshold_mode,
        study.config.analyse.min_candidates,
    )
