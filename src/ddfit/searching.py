"""Running a search over a study.

Separated from the study facade so the facade lists what a study can do while
this module says how the search is actually driven: seed, then optimise, with
every result written to the store as it arrives.
"""

from __future__ import annotations

import numpy as np

from ddfit.checks import assert_runnable
from ddfit.optimise import SearchDriver, SearchProgress, make_optimiser
from ddfit.optimise.fixed import PointList
from ddfit.optimise.polish import SIGMA_INITIAL, LocalPolish, distinct_best
from ddfit.optimise.seeding import MixedSeeder
from ddfit.progress import SearchReporter, merge_progress, search_settings
from ddfit.store import queries


def fit(
    study,
    budget: int | None = None,
    method: str | None = None,
    n_seed: int | None = None,
    n_parallel: int | None = None,
    n_polish: int | None = None,
    seed: int | None = None,
    show_progress: bool = True,
) -> SearchProgress:
    """Search for parameters that fit the data.

    Three phases, all writing to the same store, so an interrupted run
    resumes simply by calling this again. A seeding pass covers the space
    quasi-randomly and tries the study defaults; the chosen optimiser
    continues from those results; then a short local pass refines the best
    points it found.

    The last phase exists because the first two answer a different question.
    Crowding differential evolution spends its budget keeping several basins
    alive, which is the point of this package, but it is not what drives the
    last few percent out of any one of them. Refining each basin separately
    sharpens the answers rather than collapsing them onto the best one.

    Parameters
    ----------
    study
        The study to search.
    budget
        Total evaluations. Defaults to the study's ``optimise.budget``.
    method
        Search backend. Defaults to the study's ``optimise.method``.
    n_seed
        Quasi-random points before the optimiser takes over.
    n_parallel
        Worker processes.
    n_polish
        Evaluations reserved for local refinement of the best points, taken
        out of ``budget``. Defaults to the study's ``optimise.n_polish``.
        Zero skips the phase.
    seed
        Random seed for reproducibility.
    show_progress
        Print a running progress line.

    Returns
    -------
    SearchProgress
    """
    assert_runnable(study.config)

    opt = study.config.opt
    budget = int(budget if budget is not None else opt.budget)
    method = method or opt.method
    n_seed = int(n_seed if n_seed is not None else opt.n_seed)
    n_parallel = int(n_parallel if n_parallel is not None else opt.n_parallel)
    n_polish = int(n_polish if n_polish is not None else opt.n_polish)
    seed = seed if seed is not None else opt.seed

    driver = SearchDriver(
        config=study.config,
        space=study.space,
        store=study.store,
        signature_id=study.signature_id,
        n_parallel=n_parallel,
    )
    reporter = SearchReporter(budget) if show_progress else None
    callback = None if reporter is None else reporter.update

    total = SearchProgress()
    try:
        n_polish = int(np.clip(n_polish, 0, max(budget - n_seed, 0)))
        searchable = budget - n_polish

        n_seed = min(n_seed, searchable)
        if n_seed > 0:
            seeder = MixedSeeder(
                study.space.dim,
                budget=n_seed,
                centre=study.default_point(),
                strategy=str(opt.settings.get("seed_strategy", "mixed")),
                local_fraction=float(opt.settings.get("seed_local_fraction", 0.5)),
                spread=float(opt.settings.get("seed_spread", 0.15)),
                seed=seed,
            )
            total = merge_progress(
                total,
                driver.run(seeder, n_seed, phase="seed", progress_callback=callback),
            )
            if reporter is not None:
                reporter.phase_done("seeding")

        remaining = searchable - total.total
        if remaining > 0 and not total.interrupted:
            optimiser = make_optimiser(
                method,
                study.space.dim,
                search_settings(opt.settings),
                seed=seed,
                budget=remaining,
            )
            warm_start(study, optimiser)
            total = merge_progress(
                total,
                driver.run(
                    optimiser, remaining, phase="search", progress_callback=callback
                ),
            )
            if reporter is not None and n_polish > 0:
                reporter.phase_done("searching")

        if n_polish > 0 and not total.interrupted:
            total = merge_progress(
                total,
                _refine(study, driver, n_polish, seed, callback),
            )
    finally:
        # A progress bar left open writes over whatever is printed next, so it
        # is torn down even when the run raises or is interrupted.
        if reporter is not None:
            reporter.close()

    if reporter is not None:
        reporter.finish(total)
    return total

def _refine(study, driver, budget: int, seed, callback) -> SearchProgress:
    """Run the local refinement phase over the best distinct points found.

    Parameters
    ----------
    study
        The study being fitted.
    driver
        The driver already running this study's worker pool.
    budget
        Evaluations to spend.
    seed
        Random seed.
    callback
        Progress callback, or None.

    Returns
    -------
    SearchProgress
        An empty progress when the store holds nothing to refine, which is
        what a search that failed everywhere looks like.
    """
    opt = study.config.opt
    u, losses, _keys = queries.normalised_matrix(study.store, status="ok")
    centres, values = distinct_best(
        u,
        losses,
        count=int(opt.settings.get("polish_regions", 3)),
        min_distance=float(opt.settings.get("polish_separation", 0.15)),
    )
    if len(centres) == 0:
        return SearchProgress()

    polisher = LocalPolish(
        study.space.dim,
        centres=centres,
        values=values,
        sigma=float(opt.settings.get("polish_sigma", SIGMA_INITIAL)),
        seed=seed,
    )
    return driver.run(polisher, budget, phase="polish", progress_callback=callback)


def default_point(study) -> np.ndarray:
    """Normalised coordinate of the study's default parameters.

    Returns
    -------
    numpy.ndarray
        Shape ``(dim,)``, clipped into the unit hypercube so a default
        that sits outside its own bounds still gives a usable centre.
    """
    defaults = np.array([p.default for p in study.config.active_params], dtype=float)
    return np.clip(study.space.to_normalised(defaults), 0.0, 1.0)

def warm_start(study, optimiser) -> None:
    """Seed a new optimiser from what the store already knows.

    Without this, resuming a study would throw away every point of the
    previous run and start the population from scratch.
    """
    if not hasattr(optimiser, "tell"):
        return
    size = getattr(optimiser, "_size", 0)
    if not size:
        return
    u, losses, _ = queries.normalised_matrix(study.store, status="ok")
    if len(u) == 0:
        return
    take = min(len(u), size)
    optimiser.tell(u[:take], losses[:take])

def simulate_points(
    study,
    points: np.ndarray,
    phase: str = "map",
    n_parallel: int | None = None,
    show_progress: bool = False,
) -> np.ndarray:
    """Simulate a specific list of points and return their losses.

    Runs through the same driver as a search, so results are cached,
    stored and interruptible. Points already in the store are answered
    from it rather than re-simulated.

    Parameters
    ----------
    study
        The study to simulate within.
    points
        Normalised coordinates, shape ``(n, dim)``.
    phase
        Label recorded with the trials.
    n_parallel
        Worker processes.
    show_progress
        Print a progress line.

    Returns
    -------
    numpy.ndarray
        Losses aligned with the input order; NaN where no result came back.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if len(points) == 0:
        return np.empty(0, dtype=float)

    n_parallel = int(
        n_parallel if n_parallel is not None else study.config.opt.n_parallel
    )
    driver = SearchDriver(
        config=study.config,
        space=study.space,
        store=study.store,
        signature_id=study.signature_id,
        n_parallel=n_parallel,
    )
    listing = PointList(points, name=phase)
    reporter = SearchReporter(len(points)) if show_progress else None
    driver.run(
        listing,
        len(points),
        phase=phase,
        progress_callback=None if reporter is None else reporter.update,
    )
    return listing.losses_in_order()
