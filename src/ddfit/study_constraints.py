"""What a study fits, and what it holds constant.

These are the methods that change or report the assumptions behind a search:
holding a measured value, putting a parameter back into the search, applying a
named group of known values. They are part of :class:`ddfit.study.Study`'s
public surface and are mixed into it; nothing here is called directly.

Every method that changes an assumption returns a new study with its own
cache, so the unconstrained study stays available to compare against.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ddfit import constraining
from ddfit.config import overrides

if TYPE_CHECKING:
    from ddfit.study import Study


class StudyConstraints:
    """Constraint methods of :class:`ddfit.study.Study`."""

    # -- what is fitted, what is assumed -----------------------------------

    def fix(self, *names: str, store: str | Path | None = None, **values) -> "Study":
        """Hold parameters constant and return the resulting study.

        Use this for quantities that have been measured independently, so the
        fit is not free to invent a value for them. A held parameter is still
        written to the solver on every run and still appears in results, so
        what was assumed stays visible.

        Parameters
        ----------
        *names
            Parameters to hold at the value already in ``params.csv``. Also
            accepts ``"name=value"`` strings.
        store
            Cache file for the new study. Defaults to a name derived from the
            fitted parameters, so each set of assumptions keeps its own cache
            rather than colliding with the unconstrained run.
        **values
            Parameters to hold at a given value, e.g. ``mu_n=8.1e-10``.
            Values are in the units reported by :attr:`units`.

        Returns
        -------
        Study
            A new study; this one is unchanged.

        Examples
        --------
        >>> known = study.fix("W_L", mu_n=8.1e-10)        # doctest: +SKIP
        >>> known.fit(budget=400)                          # doctest: +SKIP
        """
        return constraining.hold(self, "fix", names, values, store)

    def free(self, *names: str, store: str | Path | None = None, **values) -> "Study":
        """Return parameters to the search and return the resulting study.

        Parameters
        ----------
        *names
            Parameters to search over again, using the bounds already in
            ``params.csv``.
        store
            Cache file for the new study; see :meth:`fix`.
        **values
            Parameters to free, with a new centre value.

        Returns
        -------
        Study
        """
        return constraining.hold(self, "free", names, values, store)

    def reconstrain(self, store: str | Path | None = None, **changes) -> "Study":
        """Return a study with parameters fixed, freed or switched off.

        The general form behind :meth:`fix` and :meth:`free`, useful when
        several changes are applied at once.

        Parameters
        ----------
        store
            Cache file for the new study. Defaults to a name derived from the
            fitted parameters when the search space changes, so each set of
            assumptions keeps its own cache.
        **changes
            ``fix``, ``free`` and ``off``, each a mapping of parameter name
            to value or None; see :func:`ddfit.config.overrides.apply`.

        Returns
        -------
        Study
        """
        return constraining.reconstrain(self, store=store, **changes)

    def fitted(self) -> pd.DataFrame:
        """Return the parameters being searched, with bounds and units.

        Returns
        -------
        pandas.DataFrame
            Columns ``parameter``, ``min``, ``max``, ``scale``, ``default``
            and ``unit``.
        """
        return constraining.fitted_frame(self)

    def fixed(self) -> pd.DataFrame:
        """Return the parameters held constant, with their values and units.

        Returns
        -------
        pandas.DataFrame
            Columns ``parameter``, ``value``, ``writes``, ``unit``. Empty
            when nothing is held constant.
        """
        return constraining.fixed_frame(self)

    def describe_parameters(self) -> str:
        """Summarise what is fitted, held constant and left alone.

        Returns
        -------
        str
        """
        return overrides.describe(self.config)

    # -- what is already known ---------------------------------------------

    def known(self, *groups: str, store: str | Path | None = None) -> "Study":
        """Hold a named set of measured values from ``study.toml``.

        Parameters
        ----------
        *groups
            Names of ``[known.<name>]`` groups. With none given, nothing is
            applied and the study is returned unchanged.
        store
            Cache file for the new study; see :meth:`fix`.

        Returns
        -------
        Study
            A new study; this one is unchanged.

        Examples
        --------
        >>> study.known("sclc")                    # doctest: +SKIP
        >>> study.known("sclc", "geometry")        # doctest: +SKIP
        """
        holds = overrides.resolve_known(self.config, list(groups))
        if not holds:
            return self
        return self.reconstrain(store=store, fix=holds)

    def describe_known(self) -> str:
        """List the measured values recorded in ``study.toml``.

        Returns
        -------
        str
        """
        return overrides.describe_known(self.config)
