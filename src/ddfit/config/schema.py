"""Frozen configuration dataclasses describing a fitting study.

A study is fully described by these objects. They are built once by
``ddfit.config.loader`` from a ``study.toml`` plus a ``params.csv`` and are
never mutated afterwards, so they can be hashed into a study signature and
shipped to worker processes without surprise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SETUP_FILE_KEY = "simulation_setup"

ROLE_FIT = "fit"
ROLE_FIXED = "fixed"
ROLE_OFF = "off"
ROLES = (ROLE_FIT, ROLE_FIXED, ROLE_OFF)
"""What a parameter does during a study.

``fit``
    Searched over ``[lo, hi]``. This is the default.
``fixed``
    Held at ``default`` and written to the solver on every run. Use this for
    a quantity that has been measured independently, so the fit is not
    allowed to move it and every result records the value it was held at.
``off``
    Not written at all. The solver uses whatever the device files already
    contain. Use this for a parameter that is simply not part of the study.

The distinction between ``fixed`` and ``off`` is the difference between a
known value and an unexamined one, and it matters for reproducibility: a
``fixed`` parameter appears in the trial key, the signature and the results
table, so a reader can see what was assumed. An ``off`` parameter appears
nowhere, because nothing about it was decided.
"""


@dataclass(frozen=True)
class ParamSpec:
    """One parameter of a study: searched, held constant, or left alone.

    Parameters
    ----------
    key
        Unique name used in the search space and in result tables. It need
        not match the SIMsalabim parameter name.
    file
        Which parameter file the value belongs to: ``simulation_setup`` or a
        layer file stem such as ``BHJ``. Layer stems are resolved to the
        ``-lN.`` command-line prefix by :mod:`ddfit.space`.
    param_name
        SIMsalabim parameter name. Defaults to ``key`` when blank.
    default
        Reference value. For a ``fixed`` parameter this is the value written
        to the solver; for a ``fit`` parameter it is the centre the seeding
        stage clusters around.
    lo, hi
        Inclusive search bounds in physical units. Ignored when the role is
        not ``fit``, but kept so freeing the parameter again needs no edit.
    log
        Search on a base-10 logarithmic scale.
    derive_target
        When set, this parameter is not written to SIMsalabim directly.
        Instead ``derive_target`` is written, computed from ``derive_expr``.
    derive_expr
        Expression over other parameter keys, e.g. ``"mu_n * mu_ratio"``.
        Evaluated in a restricted namespace containing only parameter keys.
    role
        One of :data:`ROLES`.
    unit
        Physical unit of the bounds and default. Optional: when left blank it
        is read from the comment on the corresponding line of the SIMsalabim
        parameter file. Values are always in SIMsalabim's own SI-based units,
        so mobilities are m^2/Vs and densities m^-3.
    """

    key: str
    file: str
    param_name: str
    default: float
    lo: float
    hi: float
    log: bool
    derive_target: str | None = None
    derive_expr: str | None = None
    role: str = ROLE_FIT
    unit: str = ""

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(
                f"{self.key}: role must be one of {ROLES}, got {self.role!r}"
            )

    @property
    def active(self) -> bool:
        """True when this parameter is searched over."""
        return self.role == ROLE_FIT

    @property
    def is_fixed(self) -> bool:
        """True when this parameter is written but held at ``default``."""
        return self.role == ROLE_FIXED

    @property
    def is_written(self) -> bool:
        """True when this parameter reaches the solver's command line.

        A ``fixed`` derived parameter still writes its target: holding
        ``mu_ratio`` at 30 does not stop ``mu_p = mu_n * mu_ratio`` from
        moving with ``mu_n``, it only stops the ratio itself from moving.
        """
        return self.role in (ROLE_FIT, ROLE_FIXED)

    @property
    def is_derived(self) -> bool:
        """True when this parameter writes to another SIMsalabim name."""
        return self.derive_target is not None

    @property
    def written_name(self) -> str:
        """SIMsalabim parameter name this spec ultimately writes to."""
        return self.derive_target or self.param_name


@dataclass(frozen=True)
class JvConfig:
    """Voltage sweep and JV loss settings.

    ``weights`` names the JV loss terms to combine; ``options`` holds the
    scalar knobs of the loss (deltas, tolerances, anchor voltages). Both are
    passed through to :mod:`ddfit.loss.jv_terms` unchanged.
    """

    v_min: float
    v_max: float
    v_step: float
    sim_v_min: float | None = None
    sim_v_max: float | None = None
    """Solver sweep window, for when it has to be wider than the fitted one.

    ``v_min``/``v_max`` are the *fitted* window: experimental points outside
    it are dropped and nothing outside it is scored. The solver sweeps the
    internal voltage and series resistance shifts every point to
    ``Vext = V + J*R_series``, so an internal sweep of exactly
    ``[v_min, v_max]`` can come back covering a narrower external range than
    the data. These widen the sweep without widening what is fitted; ``None``
    means use the fitted window.
    """
    weights: dict[str, float] = field(default_factory=dict)
    options: dict[str, object] = field(default_factory=dict)
    data_files: tuple[tuple[str, float, str], ...] = ()
    """One entry per experimental JV condition: (path, weight, label)."""


@dataclass(frozen=True)
class EqeConfig:
    """External quantum efficiency simulation and loss settings.

    ``method`` selects ``absolute`` (one monochromatic simulation per
    wavelength, the literature approach for space-charge-limited devices) or
    ``differential`` (a small perturbation on broadband illumination, kept
    for comparison with earlier results).
    """

    enabled: bool = False
    method: str = "absolute"
    csv_path: str = ""
    bias_column: str = ""
    bias_voltages: tuple[float, ...] = ()
    loss_bias_v: float = 0.0
    lambda_min_nm: float = 350.0
    lambda_max_nm: float = 1100.0
    lambda_step_nm: float = 15.0
    lambda_step_fine_nm: float = 3.0
    mono_intensity: float = 1e9
    weights: dict[str, float] = field(default_factory=dict)
    options: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SimConfig:
    """Where the simulator and its inputs live, and how to run it.

    Paths are absolute by the time the loader is done. ``var_file`` set to
    ``none`` means the internal-variable output is not wanted; this is
    implemented with ``outputRatio = 0`` rather than by passing the name
    ``none`` to the solver, which SimSS would treat as an actual filename.
    """

    data_dir: Path
    simss_dir: Path
    nk_data_dir: Path
    work_dir: Path
    setup_file: str = "simulation_setup.txt"
    timeout_s: float = 120.0
    var_file: str = "none"
    output_ratio: int = 1
    ok_exit_codes: tuple[int, ...] = (0, 95)
    extra_cli: dict[str, str] = field(default_factory=dict)

    @property
    def simss_exe(self) -> Path:
        """Absolute path to the SIMsalabim SimSS executable."""
        return self.simss_dir / "simss.exe"


@dataclass(frozen=True)
class OptConfig:
    """Search settings.

    ``method`` selects an entry from the optimiser registry, currently
    ``de_niching``, ``sobol`` or ``turbo``. ``settings`` is passed to that
    optimiser verbatim so each backend owns its own knobs.
    """

    method: str = "de_niching"
    budget: int = 1000
    n_seed: int = 100
    n_parallel: int = 8
    n_polish: int = 0
    """Evaluations taken out of ``budget`` for local refinement of the best
    points, run after the search. Zero skips the phase."""
    seed: int | None = None
    settings: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class AnalyseConfig:
    """Degeneracy mapping settings.

    ``threshold_factor`` multiplies the best observed loss to define the
    near-optimal set. ``barrier_points`` is how many real simulations are run
    along the segment between two candidate basins to test for a barrier.
    """

    threshold_factor: float = 1.25
    threshold_mode: str = "factor"
    min_cluster_size: int = 20
    min_candidates: int = 30
    map_samples: int = 20000
    resimulate: int = 200
    barrier_points: int = 5
    barrier_margin: float = 1.0


@dataclass(frozen=True)
class StudyConfig:
    """Everything needed to run, cache and analyse one fitting study."""

    name: str
    root: Path
    params: tuple[ParamSpec, ...]
    sim: SimConfig
    jv: JvConfig
    eqe: EqeConfig
    opt: OptConfig
    analyse: AnalyseConfig
    store_path: Path
    output_dir: Path
    config_files: tuple[Path, ...] = ()
    known: dict[str, float] = field(default_factory=dict)
    known_groups: dict[str, object] = field(default_factory=dict)

    @property
    def params_path(self) -> Path:
        """Path to the parameter table this study was loaded from."""
        if len(self.config_files) > 1:
            return self.config_files[1]
        return self.root / "params.csv"

    @property
    def active_params(self) -> tuple[ParamSpec, ...]:
        """Parameters that take part in the search, in declaration order."""
        return tuple(p for p in self.params if p.active)

    @property
    def fixed_params(self) -> tuple[ParamSpec, ...]:
        """Parameters written to the solver but held at a constant value."""
        return tuple(p for p in self.params if p.is_fixed)

    @property
    def dim(self) -> int:
        """Dimensionality of the normalised search space."""
        return len(self.active_params)

    def param(self, key: str) -> ParamSpec:
        """Look up one parameter by key.

        Parameters
        ----------
        key
            Parameter key as it appears in ``params.csv``.

        Returns
        -------
        ParamSpec

        Raises
        ------
        KeyError
            If no row carries that key. The message lists the closest
            matches, since a mistyped name is the usual cause.
        """
        for spec in self.params:
            if spec.key == key:
                return spec

        # A parameter written by a derive expression has no row of its own, so
        # asking for it by its SIMsalabim name is a natural mistake with a
        # precise answer: say which row decides it.
        for spec in self.params:
            if spec.derive_target == key:
                raise KeyError(
                    f"{key!r} is not fitted directly: it is written by "
                    f"{spec.key!r} through '{spec.derive_expr}'. Constrain "
                    f"{spec.key!r} instead, or give {key!r} its own row in "
                    "params.csv."
                )

        import difflib

        near = difflib.get_close_matches(key, [p.key for p in self.params], n=3)
        hint = f"; did you mean {', '.join(near)}?" if near else ""
        raise KeyError(f"no parameter named {key!r} in params.csv{hint}")
