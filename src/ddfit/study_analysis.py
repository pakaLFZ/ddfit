"""Searching a study, and asking what the search found.

These are the methods that spend solver time or read the cache back as an
answer: the search itself, the mapping of the near optimal region, the basin
analysis and the checks run on it, and the sensitivity analysis. They are
part of :class:`ddfit.study.Study`'s public surface and are mixed into it;
nothing here is called directly.

Every argument left as None falls back to the value in ``study.toml``, so a
call with no arguments runs the study exactly as configured.
"""

from __future__ import annotations

import numpy as np

from ddfit import analysing, searching
from ddfit.analyse.basins import BasinReport
from ddfit.analyse.mapping import MappingPlan
from ddfit.analyse.sensitivity import SensitivityReport, analyse_sensitivity
from ddfit.analyse.sloppy import CurvatureReport
from ddfit.analyse.terms import TermDiagnosis
from ddfit.optimise import SearchProgress


class StudyAnalysis:
    """Search and analysis methods of :class:`ddfit.study.Study`."""

    # -- search ------------------------------------------------------------

    def fit(
        self,
        budget: int | None = None,
        method: str | None = None,
        n_seed: int | None = None,
        n_polish: int | None = None,
        n_parallel: int | None = None,
        seed: int | None = None,
        show_progress: bool = True,
    ) -> SearchProgress:
        """Search for parameters that fit the data.

        Seeds the space, runs the configured optimiser, then refines the best
        distinct regions, writing every result to the cache as it arrives.
        Safe to interrupt and safe to call again: a second call adds to the
        cache rather than starting over.

        Parameters
        ----------
        budget
            Total evaluations, cached ones included.
        method
            Search backend: ``de_niching``, ``sobol`` or ``turbo``.
        n_seed
            Evaluations spent on the defaults and quasi random coverage
            before the optimiser takes over.
        n_polish
            Evaluations kept back from ``budget`` for refining the best
            regions after the search. Zero skips the phase.
        n_parallel
            Solver processes run at once.
        seed
            Random seed, for a reproducible search.
        show_progress
            Print a running progress line.

        Returns
        -------
        SearchProgress
            Totals for this call; ``summary()`` gives them as one line.
        """
        return searching.fit(
            self, budget=budget, method=method, n_seed=n_seed, n_polish=n_polish,
            n_parallel=n_parallel, seed=seed, show_progress=show_progress,
        )

    def simulate_points(
        self,
        points: np.ndarray,
        phase: str = "map",
        n_parallel: int | None = None,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Simulate chosen points and return their losses.

        The points go through the same worker pool and cache as a search, so
        a point already simulated is answered from the cache.

        Parameters
        ----------
        points
            Normalised coordinates, shape ``(n, dim)``; see
            :meth:`default_point` and :attr:`space`.
        phase
            Label stored with each trial, saying why it was simulated.
        n_parallel
            Solver processes run at once.
        show_progress
            Print a running progress line.

        Returns
        -------
        numpy.ndarray
            One loss per point, in input order; NaN where no result came back.
        """
        return searching.simulate_points(
            self, points, phase=phase, n_parallel=n_parallel,
            show_progress=show_progress,
        )

    def default_point(self) -> np.ndarray:
        """Return the normalised coordinate of the defaults in ``params.csv``.

        Clipped into the unit box, so a default outside its own bounds still
        gives a usable point.
        """
        return searching.default_point(self)

    # -- what the search found ---------------------------------------------

    def map_region(
        self,
        threshold: float | None = None,
        n_simulate: int | None = None,
        n_parallel: int | None = None,
        seed: int | None = None,
        show_progress: bool = True,
    ) -> MappingPlan:
        """Simulate a spread of new points across the near optimal region.

        A search history shows where the optimiser went, not what the region
        it ended in looks like. Run this between :meth:`fit` and
        :meth:`basins`: a surrogate trained on every cached trial proposes
        well spread candidates, and those are simulated for real.

        Parameters
        ----------
        threshold
            Loss that counts as fitting. Defaults to the study's setting.
        n_simulate
            Candidates to simulate. Defaults to ``analyse.resimulate``.
        n_parallel
            Solver processes run at once.
        seed
            Random seed.
        show_progress
            Print a running progress line.

        Returns
        -------
        MappingPlan
        """
        return analysing.map_region(
            self, threshold=threshold, n_simulate=n_simulate,
            n_parallel=n_parallel, seed=seed, show_progress=show_progress,
        )

    def basins(
        self,
        threshold: float | None = None,
        min_cluster_size: int | None = None,
        barrier_points: int | None = None,
        n_parallel: int | None = None,
        confirm_barriers: bool = True,
    ) -> BasinReport:
        """Find the distinct parameter regions that fit the data equally well.

        Trials under the threshold are clustered into candidate regions, and
        two candidates are reported as separate only when simulations along
        the line between them show the loss rising above the threshold.

        Parameters
        ----------
        threshold
            Loss that counts as fitting. Defaults to the study's setting.
        min_cluster_size
            Smallest group of trials that counts as a candidate region.
        barrier_points
            Simulations along each connecting line.
        n_parallel
            Solver processes run at once.
        confirm_barriers
            Simulate the barriers. Without it, candidates are reported as
            proposed and none is confirmed.

        Returns
        -------
        BasinReport
            ``describe()`` gives a text summary; ``to_frame()`` one row per
            region.
        """
        return analysing.find_basins(
            self, threshold=threshold, min_cluster_size=min_cluster_size,
            barrier_points=barrier_points, n_parallel=n_parallel,
            confirm_barriers=confirm_barriers,
        )

    def diagnose_terms(self, report: BasinReport) -> TermDiagnosis:
        """Decide whether the basins fit the data in the same way.

        If they do, the ambiguity is in the physics and no reweighting of the
        loss will separate them. If they fit different features, the weights
        created the tie.

        Parameters
        ----------
        report
            Result of :meth:`basins`.

        Returns
        -------
        TermDiagnosis
        """
        return analysing.diagnose_terms(self, report)

    def curvature(self, report: BasinReport, basin_index: int = 0) -> CurvatureReport:
        """Find which parameter combinations one basin leaves unconstrained.

        Parameters
        ----------
        report
            Result of :meth:`basins`.
        basin_index
            Which basin to examine.

        Returns
        -------
        CurvatureReport
            The flattest directions of the loss inside that basin.
        """
        return analysing.curvature(self, report, basin_index)

    def sensitivity(
        self,
        voltages: np.ndarray | None = None,
        max_loss: float | None = None,
        limit: int | None = None,
        n_threads: int = 8,
    ) -> SensitivityReport:
        """Measure which parameters move the current, and at which bias.

        Read off the cached trials; nothing is simulated. Needs the
        ``analyse`` extra.

        Parameters
        ----------
        voltages
            Biases to analyse. Defaults to about forty across the fitted
            window.
        max_loss
            Ignore trials worse than this.
        limit
            Use at most this many trials, best first.
        n_threads
            Surrogates fitted at once.

        Returns
        -------
        SensitivityReport
            SHAP and Pearson measures per bias and parameter; ``describe()``
            ranks the parameters.
        """
        return analyse_sensitivity(
            self, voltages=voltages, max_loss=max_loss, limit=limit,
            n_threads=n_threads,
        )

    def rescore(self) -> int:
        """Recompute every loss computed under different loss settings.

        Returns
        -------
        int
            How many trials were rescored. Nothing is simulated.
        """
        return analysing.rescore(self)
