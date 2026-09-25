"""The Study object: one handle for a whole fitting project.

Everything the CLI does, this does, and it returns DataFrames rather than
printing. That is the whole design: the command line and a notebook are two
front ends onto the same object, so nothing is only available one way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ddfit import analysing, constraining, searching
from ddfit.analyse.basins import BasinReport
from ddfit.analyse.mapping import MappingPlan
from ddfit.analyse.sensitivity import SensitivityReport, analyse_sensitivity
from ddfit.analyse.sloppy import CurvatureReport
from ddfit.analyse.terms import TermDiagnosis
from ddfit.config import overrides
from ddfit.config.loader import load_study
from ddfit.config.schema import StudyConfig
from ddfit.config.signature import build_signature
from ddfit.data import load_jv_conditions
from ddfit.diagnostics import Report, run_checks
from ddfit.loss.compose import JvLossModel
from ddfit.optimise import SearchProgress
from ddfit.space import ParameterSpace
from ddfit.store import TrialStore, maintenance
from ddfit.study_results import StudyResults
from ddfit.units import UnitTable
from ddfit.upgrade import UpgradeReport


class Study(StudyResults):
    """A fitting study: configuration, cache, search and analysis.

    Parameters
    ----------
    config
        Loaded study configuration.

    Examples
    --------
    >>> study = Study.load("study.toml")      # doctest: +SKIP
    >>> print(study.doctor().render())        # doctest: +SKIP
    >>> study.fit(budget=500)                 # doctest: +SKIP
    >>> study.best(5)                         # doctest: +SKIP
    """

    def __init__(self, config: StudyConfig, store_path: str | Path | None = None) -> None:
        self.config = config
        self.space = ParameterSpace.from_config(config)
        self._signature = build_signature(config)
        self._store_path = Path(store_path) if store_path else config.store_path
        self._store: TrialStore | None = None
        self._loss_model: JvLossModel | None = None
        self._units: UnitTable | None = None

    @classmethod
    def load(
        cls,
        path: str | Path,
        store: str | Path | None = None,
        fix=None,
        free=None,
        off=None,
        known=None,
    ) -> "Study":
        """Open a study from its ``study.toml``.

        Parameters
        ----------
        path
            Path to the configuration file, or to the directory holding it.
        store
            Override the cache file named in the configuration. Useful when
            running several differently constrained versions of one study.
        fix
            Parameters to hold constant, as ``{"mu_n": 8.1e-10}`` or as
            strings such as ``["mu_n=8.1e-10", "W_L"]``. A bare name holds
            the parameter at the value already in ``params.csv``.
        free
            Parameters to search over even if ``params.csv`` holds them.
        off
            Parameters to stop writing altogether, leaving the device files
            to decide.
        known
            Name, or names, of ``[known.<name>]`` groups in ``study.toml`` to
            hold constant. Measured values recorded there once are applied
            without being retyped, and cannot drift between commands.

        Returns
        -------
        Study

        Examples
        --------
        >>> study = Study.load("study.toml")                    # doctest: +SKIP
        >>> held = Study.load("study.toml", fix={"mu_n": 8.1e-10})   # doctest: +SKIP
        >>> held = Study.load("study.toml", known="sclc")            # doctest: +SKIP

        Notes
        -----
        Constraining here rather than afterwards is the same operation as
        :meth:`fix`; it exists so that a notebook can open an already
        constrained study in one line, and so that the cache derived from the
        fitted parameters is chosen before anything is read.
        """
        path = Path(path)
        if path.is_dir():
            path = path / "study.toml"
        study = cls(load_study(path), store_path=store)
        holds = {
            **overrides.resolve_known(study.config, known),
            **overrides.parse_holds(fix),
        }
        if holds or free or off:
            study = study.reconstrain(
                store=store,
                fix=holds,
                free=overrides.parse_holds(free),
                off=overrides.parse_holds(off),
            )
        return study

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

    # -- resources ---------------------------------------------------------

    @property
    def store(self) -> TrialStore:
        """The trial store, opened on first use."""
        if self._store is None:
            self._store = TrialStore(
                self._store_path,
                param_names=self.space.names,
                signature=self._signature,
            )
        return self._store

    @property
    def store_path(self) -> Path:
        """Path of the cache this study reads and writes."""
        return self._store_path

    @property
    def window(self) -> tuple[float, float]:
        """The fitted voltage window, as ``(v_min, v_max)``.

        The solver may sweep wider than this; nothing outside it is scored.
        Pass it to :func:`ddfit.figures.overlay` so a figure shows the range
        the fit was actually judged on.
        """
        return (float(self.config.jv.v_min), float(self.config.jv.v_max))

    @property
    def units(self) -> UnitTable:
        """Units of every parameter, read from the device files themselves.

        A parameter's ``unit`` column in ``params.csv`` overrides what the
        device file says; anything left blank is taken from the file's own
        comment, so the units in a report always describe what was simulated.
        """
        if self._units is None:
            table = UnitTable.from_data_dir(self.config.sim.data_dir).as_dict()
            for spec in self.config.params:
                if spec.unit:
                    table[f"{spec.file}.{spec.written_name}"] = spec.unit
                    table[spec.key] = spec.unit
            self._units = UnitTable(table)
        return self._units

    @property
    def loss_model(self) -> JvLossModel:
        """The loss model, built on first use."""
        if self._loss_model is None:
            conditions = load_jv_conditions(self.config.jv, self.config.root)
            self._loss_model = JvLossModel(self.config.jv, conditions)
        return self._loss_model

    @property
    def signature_id(self) -> str:
        """Identifier of the current study signature."""
        return self._signature["id"]

    @property
    def solver_version(self) -> str | None:
        """Version of the SIMsalabim build this study runs against.

        Read from the binary itself. None when it is absent or did not
        answer, which is normal when re-analysing stored results on a machine
        with no solver installed.
        """
        return self._signature.get("simss_version")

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

    # -- keeping up with the solver ----------------------------------------

    def upgrade(self, apply: bool = False) -> "UpgradeReport":
        """Check this study against its solver build, and optionally fix it.

        Reports device files stamped for a different version and parameter
        names the build no longer accepts, naming the replacement where the
        rename is known.

        Parameters
        ----------
        apply
            Rewrite ``params.csv`` with the new names. Refused unless every
            rejected name has an identified replacement, since a partial
            rewrite matches no solver at all.

        Returns
        -------
        UpgradeReport

        Examples
        --------
        >>> study.upgrade()                 # doctest: +SKIP
        >>> study.upgrade(apply=True)       # doctest: +SKIP
        """
        from ddfit import upgrade as upgrade_module

        report = upgrade_module.plan(self.config)
        if apply:
            upgrade_module.apply(self.config, report)
        return report

    def close(self) -> None:
        """Flush and close the trial store."""
        if self._store is not None:
            self._store.close()
            self._store = None

    def __enter__(self) -> "Study":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __repr__(self) -> str:
        return constraining.summary_text(self)

    def _repr_html_(self) -> str:
        """Render what the study fits and assumes, when a notebook echoes it."""
        return constraining.summary_html(self)

    # -- checks ------------------------------------------------------------

    def doctor(self, simulate: bool = True) -> Report:
        """Run the pre-flight checks.

        Parameters
        ----------
        simulate
            Also run one simulation at the default parameters.

        Returns
        -------
        Report
        """
        return run_checks(self.config, simulate=simulate)

    def cache_status(self) -> dict:
        """Check the store against the current study signature.

        Returns
        -------
        dict
            ``{"ok": bool, "problems": [...], "signature_changes": [...]}``.
        """
        return maintenance.verify(self.store, self._signature)

    # -- search ------------------------------------------------------------

    def fit(self, **kwargs) -> SearchProgress:
        """Search for parameters that fit the data.

        Seeds the space, then runs the configured optimiser, writing every
        result to the store as it goes. Safe to interrupt and safe to call
        again: a second call resumes rather than restarting.

        Parameters
        ----------
        **kwargs
            Passed to :func:`ddfit.searching.fit`.

        Returns
        -------
        SearchProgress
        """
        return searching.fit(self, **kwargs)

    def simulate_points(self, points, **kwargs):
        """Simulate given points and return their losses, NaN where none came back.

        ``points`` is an array of shape ``(n, dim)`` in normalised
        coordinates; see :func:`ddfit.searching.simulate_points`.
        """
        return searching.simulate_points(self, points, **kwargs)

    def default_point(self) -> np.ndarray:
        """Normalised coordinate of the study's default parameters.

        Clipped into the unit hypercube, so a default outside its own bounds
        still gives a usable centre.
        """
        return searching.default_point(self)

    def map_region(self, **kwargs) -> MappingPlan:
        """Simulate a spread of points across the near-optimal region.

        Run between :meth:`fit` and :meth:`basins`; see
        :func:`ddfit.analysing.map_region` for what it does and why.
        """
        return analysing.map_region(self, **kwargs)

    def basins(self, **kwargs) -> BasinReport:
        """Find the distinct parameter regions that fit the data equally well.

        See :func:`ddfit.analysing.find_basins` for the arguments and the
        propose, confirm, describe pipeline behind them.
        """
        return analysing.find_basins(self, **kwargs)

    def diagnose_terms(self, report: BasinReport) -> TermDiagnosis:
        """Decide whether the basins' equal losses are real or weight-induced.

        ``report`` comes from :meth:`basins`.
        """
        return analysing.diagnose_terms(self, report)

    def sensitivity(self, **kwargs) -> SensitivityReport:
        """Measure which parameters move the current, and at which bias.

        Read off the cached trials; nothing is re-simulated. See
        :func:`ddfit.analyse.sensitivity.analyse_sensitivity` for the
        arguments and for how the two measures it returns differ.
        """
        return analyse_sensitivity(self, **kwargs)

    def curvature(self, report: BasinReport, basin_index: int = 0) -> CurvatureReport:
        """Find which parameter combinations basin ``basin_index`` leaves free.

        ``report`` comes from :meth:`basins`.
        """
        return analysing.curvature(self, report, basin_index)

    def rescore(self) -> int:
        """Recompute losses whose configuration no longer matches.

        Returns
        -------
        int
            How many trials were rescored; nothing is re-simulated.
        """
        return analysing.rescore(self)
