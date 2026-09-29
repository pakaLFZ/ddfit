"""The Study object: one handle for a whole fitting project.

Everything the CLI does, this does, and it returns DataFrames rather than
printing. That is the whole design: the command line and a notebook are two
front ends onto the same object, so nothing is only available one way.

The methods are grouped by what they are for, one file each:

``study.py``
    Opening a study, its resources, and the pre flight checks.
``study_constraints.py``
    What is fitted and what is held constant.
``study_analysis.py``
    The search, and the analysis of what it found.
``study_results.py``
    Reading trials, curves and parameters back, and the standard figures.
"""

from __future__ import annotations

from pathlib import Path

from ddfit import constraining
from ddfit.config import overrides
from ddfit.config.loader import load_study
from ddfit.config.schema import StudyConfig
from ddfit.config.signature import build_signature
from ddfit.data import load_jv_conditions
from ddfit.diagnostics import Report, run_checks
from ddfit.loss.compose import JvLossModel
from ddfit.space import ParameterSpace
from ddfit.store import TrialStore, maintenance
from ddfit.study_analysis import StudyAnalysis
from ddfit.study_constraints import StudyConstraints
from ddfit.study_results import StudyResults
from ddfit.units import UnitTable
from ddfit.upgrade import UpgradeReport


class Study(StudyConstraints, StudyAnalysis, StudyResults):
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
