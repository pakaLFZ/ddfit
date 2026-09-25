"""Reading results back out of a study.

These are the methods that answer "what did the search find?", split from the
study facade so that neither file grows past the point where it can be read in
one sitting. They are part of :class:`ddfit.study.Study`'s public surface and
are mixed into it; nothing here is called directly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ddfit import results
from ddfit.analyse.basins import BasinReport
from ddfit.store import export as store_export
from ddfit.store import queries


class StudyResults:
    """Result-reading methods of :class:`ddfit.study.Study`."""

    def trials(
        self,
        status: str | None = "ok",
        max_loss: float | None = None,
        limit: int | None = None,
        normalised: bool = False,
    ) -> pd.DataFrame:
        """Return evaluated trials as a table.

        Parameters
        ----------
        status
            Status filter; None returns every status.
        max_loss
            Upper bound on loss.
        limit
            Return at most this many rows, lowest loss first.
        normalised
            Include the ``u_<name>`` columns as well as physical values.

        Returns
        -------
        pandas.DataFrame
        """
        return queries.trials_frame(
            self.store,
            status=status,
            max_loss=max_loss,
            limit=limit,
            normalised=normalised,
        )

    def best(self, n: int = 1) -> pd.DataFrame:
        """Return the ``n`` lowest-loss trials as a table."""
        return queries.best(self.store, n)

    def best_loss(self) -> float | None:
        """Lowest loss recorded so far, or None."""
        return queries.best_loss(self.store)

    def curves(self, key: str) -> pd.DataFrame:
        """Return one trial's simulated curves; see :func:`ddfit.results.curves_frame`."""
        return results.curves_frame(self, key)

    def experiment(self) -> pd.DataFrame:
        """Return the experimental JV data, with columns ``label``, ``V``, ``J``."""
        return results.experiment_frame(self)

    def parameters_of(self, key: str) -> dict[str, float]:
        """Return one trial's physical parameters, keyed ``"<file>.<name>"``."""
        return results.parameters_of(self, key)

    def plot_fit(self, key: str | None = None, log_current: bool = False, axes=None):
        """Draw a trial's simulated curve over the measurement.

        Parameters
        ----------
        key
            Trial to draw. Defaults to the lowest-loss trial in the cache.
        log_current
            Use a symmetric log current axis instead of a linear one.
        axes
            Draw onto existing axes instead of creating a figure.

        Returns
        -------
        tuple
            ``(figure, axes)``.
        """
        return results.plot_fit(self, key=key, log_current=log_current, axes=axes)

    def landscape(
        self,
        report: BasinReport | None = None,
        threshold: float | None = None,
    ):
        """Plot every cached trial, shaded by loss, with the good region marked.

        Parameters
        ----------
        report
            Optional basin report; its representatives are marked.
        threshold
            Loss defining the near-optimal region. Defaults to the study's
            setting, or the report's threshold when one is given.

        Returns
        -------
        tuple
            ``(figure, axes)``.
        """
        return results.landscape(self, report=report, threshold=threshold)

    def terrain(self, seed: int = 42):
        """Plot every cached trial as a loss terrain, embedded with UMAP.

        The neighbour-embedding companion to :meth:`landscape`. It shows the
        shape of the good region far more legibly, at the cost of a layout
        that is not a projection of anything; see
        :func:`ddfit.figures.embedding.umap_landscape`.

        Parameters
        ----------
        seed
            Random seed for the embedding.

        Returns
        -------
        tuple
            ``(figure, axes)``.
        """
        return results.terrain(self, seed=seed)

    def export_trials(self, path: str | Path, **kwargs) -> Path:
        """Write trials to CSV.

        Parameters
        ----------
        path
            Destination file.
        **kwargs
            Passed to :func:`ddfit.store.export.export_trials`.

        Returns
        -------
        pathlib.Path
        """
        return store_export.export_trials(self.store, path, **kwargs)
