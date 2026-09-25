"""The individual pre-flight checks.

Each function here answers one question about a study and returns what it
found, what it means and what to do about it. :mod:`ddfit.diagnostics` holds
the report they are collected into; they live apart so that adding a check
does not mean growing the file that formats them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ddfit.config.common import ConfigError
from ddfit.config.schema import StudyConfig
from ddfit.data import load_jv_conditions
from ddfit.loss.compose import JvLossModel
from ddfit.loss.jv_terms import DEFAULT_WEIGHTS
from ddfit.loss.shape import stall_features
from ddfit.simulate import version as solver_version_module
from ddfit.simulate.jv import JvSimulator
from ddfit.simulate.manifest import Manifest, rejected_parameters
from ddfit.space import ParameterSpace

OK = "ok"
WARN = "warning"
FAIL = "problem"


@dataclass
class Check:
    """Outcome of one pre-flight check.

    Attributes
    ----------
    name
        Short label.
    level
        ``ok``, ``warning`` or ``problem``.
    message
        What was found.
    advice
        What to do about it, when there is something to do.
    """

    name: str
    level: str
    message: str
    advice: str = ""


def check_solver(config: StudyConfig) -> Check:
    """Confirm the solver binary is present, and say which build it is.

    The version comes from ``simss.exe -h``, which costs under a tenth of a
    second and touches nothing. Recording it here is what lets a result be
    read months later against a changelog.
    """
    exe = config.sim.simss_exe
    if not exe.is_file():
        return Check(
            "solver", FAIL, f"simss.exe not found at {exe}",
            "check paths.simss_dir in study.toml",
        )
    version = solver_version_module.solver_version(exe)
    size_mb = exe.stat().st_size / 1e6
    if not version:
        return Check(
            "solver", WARN, f"{exe} ({size_mb:.1f} MB), version unreadable",
            "the binary did not answer 'simss.exe -h'; checks that depend on "
            "its version will be skipped",
        )
    return Check("solver", OK, f"SimSS {version} at {exe} ({size_mb:.1f} MB)")


def check_versions(config: StudyConfig) -> Check | None:
    """Confirm the device files are stamped for this solver build.

    SIMsalabim compares its own version against the ``** version:`` line of
    every parameter file and refuses to run on disagreement. Catching that
    here turns a whole search's worth of exit-code-90 failures into one line
    before anything starts.
    """
    version = solver_version_module.solver_version(config.sim.simss_exe)
    if not version:
        return None

    stamps = solver_version_module.file_versions(config.sim.data_dir)
    if not stamps:
        return None

    problems = solver_version_module.mismatches(version, stamps)
    if problems:
        return Check(
            "file versions", FAIL, "; ".join(problems),
            "the solver will refuse to read these (exit code 90); run "
            "'ddfit upgrade' to migrate them, and do not edit the stamp by "
            "hand -- that hides the mismatch without fixing it",
        )
    return Check("file versions", OK, f"{len(stamps)} file(s) stamped {version}")


def check_data_dir(config: StudyConfig) -> Check:
    """Confirm the parameter files are present."""
    data_dir = Path(config.sim.data_dir)
    setup = data_dir / config.sim.setup_file
    if not setup.is_file():
        return Check(
            "parameter files", FAIL, f"{config.sim.setup_file} not found in {data_dir}",
            "check paths.data_dir in study.toml",
        )
    layers = sorted(p.name for p in data_dir.glob("*.txt"))
    return Check("parameter files", OK, f"{len(layers)} file(s): {', '.join(layers)}")


def check_layers(config: StudyConfig) -> tuple[ParameterSpace | None, Check]:
    """Confirm every parameter's file maps to a command-line flag."""
    try:
        space = ParameterSpace.from_config(config)
    except Exception as exc:
        return None, Check("layer mapping", FAIL, str(exc))

    # Every written parameter, not only the fitted ones: a parameter held
    # constant is still sent to the solver, so a mistyped file name on one of
    # those fails just as hard and just as late.
    written = [spec for spec in config.params if spec.is_written]
    unresolved = []
    for spec in written:
        try:
            space.cli_flag(spec)
        except KeyError as exc:
            unresolved.append(f"{spec.key}: {exc.args[0]}")

    if unresolved:
        return space, Check(
            "layer mapping", FAIL, unresolved[0],
            "the 'file' column must match a layer declared in simulation_setup.txt",
        )

    flags = [space.cli_flag(spec) for spec in written]
    return space, Check("layer mapping", OK, f"{len(flags)} flag(s): {' '.join(flags)}")


def check_parameter_names(config: StudyConfig) -> Check:
    """Confirm this solver build accepts every parameter name being sent.

    The device files enumerate exactly what the binary will take, so the check
    costs no simulation. Without it the first sign of a renamed parameter is
    the solver's own message, which says only that some argument was invalid
    and not which one.
    """
    manifest = Manifest.from_data_dir(config.sim.data_dir, config.sim.setup_file)
    if not manifest:
        return Check(
            "parameter names", WARN, "no parameter files to check against",
            "names will only be checked when the solver rejects them",
        )

    problems = rejected_parameters(config, manifest)
    if problems:
        return Check(
            "parameter names", FAIL,
            "; ".join(str(problem) for problem in problems[:3]),
            f"{len(problems)} name(s) this solver build would reject"
            if len(problems) > 3
            else "fix these in params.csv before running",
        )

    written = sum(1 for spec in config.params if spec.is_written)
    accepted = sum(len(names) for names in manifest.names.values())
    return Check(
        "parameter names", OK,
        f"{written} name(s) checked against {accepted} the solver accepts",
    )


def assert_runnable(config: StudyConfig) -> None:
    """Refuse to start a search that every single evaluation would fail.

    Only the two conditions that cannot come right on their own: device files
    stamped for a different solver build, and parameter names this build will
    not accept. Both cost nothing to detect and are certain to repeat, so the
    honest thing is to stop before the first subprocess rather than after the
    two-thousandth.

    Parameters
    ----------
    config
        Loaded study configuration.

    Raises
    ------
    ConfigError
        Naming every problem found, not merely the first.
    """
    problems: list[str] = []

    version = solver_version_module.solver_version(config.sim.simss_exe)
    if version:
        problems.extend(
            solver_version_module.mismatches(
                version, solver_version_module.file_versions(config.sim.data_dir)
            )
        )
    problems.extend(str(problem) for problem in rejected_parameters(config))

    if problems:
        listed = "\n  ".join(problems)
        raise ConfigError(
            "this study cannot run against the solver it points at:\n  "
            f"{listed}\n"
            "Run 'ddfit doctor' for the full picture, or 'ddfit upgrade' if "
            "the solver was updated."
        )


def check_parameters(config: StudyConfig) -> list[Check]:
    """Look for parameter bounds that will waste solver time."""
    checks: list[Check] = []
    held = config.fixed_params
    untouched = len(config.params) - config.dim - len(held)
    checks.append(
        Check(
            "parameters",
            OK,
            f"{config.dim} fitted, {len(held)} held constant, "
            f"{untouched} not written",
        )
    )

    if held:
        # Listed rather than counted: a value assumed by mistake is the one
        # error a search cannot recover from, and it is cheap to read here.
        summary = ", ".join(f"{spec.key}={spec.default:.4g}" for spec in held)
        checks.append(
            Check(
                "held constant", OK, summary,
                "the search cannot move these; free one with --free <name>",
            )
        )

        # A held value outside the range someone thought worth searching is
        # usually deliberate and occasionally a unit slip, which nothing
        # later in the run would catch.
        surprising = [
            f"{spec.key}={spec.default:.4g} (table range "
            f"{spec.lo:.4g} to {spec.hi:.4g})"
            for spec in held
            if not (spec.lo <= spec.default <= spec.hi)
        ]
        if surprising:
            checks.append(
                Check(
                    "held values", WARN, "; ".join(surprising),
                    "fine if deliberate, but check the units: SIMsalabim uses "
                    "m^2/Vs for mobility and m^-3 for densities",
                )
            )

    wide = [
        spec.key
        for spec in config.active_params
        if spec.lo > 0 and spec.hi / spec.lo > 1e8
    ]
    if wide:
        checks.append(
            Check(
                "bounds", WARN,
                f"very wide range on {', '.join(wide)} (more than eight decades)",
                "most samples there will be unphysical; narrow if you can",
            )
        )

    outside = [
        spec.key
        for spec in config.active_params
        if not (spec.lo <= spec.default <= spec.hi)
    ]
    if outside:
        checks.append(
            Check(
                "defaults", WARN,
                f"default outside its bounds for {', '.join(outside)}",
                "the default is used for pinned parameters and as a starting point",
            )
        )
    return checks


def check_experiment(config: StudyConfig) -> tuple[Check, tuple]:
    """Confirm the experimental data loads and overlaps the voltage window."""
    if not config.jv.data_files:
        return Check(
            "experimental data", FAIL, "no [[jv.data]] entries in study.toml",
            "add at least one experimental JV file",
        ), ()

    try:
        conditions = load_jv_conditions(config.jv, config.root)
    except Exception as exc:
        return Check("experimental data", FAIL, str(exc)), ()

    parts = []
    for condition in conditions:
        parts.append(
            f"{condition.label}: {len(condition)} points, "
            f"{condition.voltage[0]:.2f} to {condition.voltage[-1]:.2f} V"
        )
    return Check("experimental data", OK, "; ".join(parts)), conditions


FORWARD_TERMS = (
    "forward_curve_fit",
    "forward_coverage",
    "s_shape_match",
    "forward_curvature",
)


def check_loss_coverage(config: StudyConfig, conditions: tuple) -> list[Check]:
    """Warn when measured data is being scored with zero weight.

    A term weighted zero is not fitted. That is a legitimate choice, but it
    is easy to inherit from a copied configuration without noticing, and the
    result is a fit that ignores a whole branch of the measurement.
    """
    if not conditions:
        return []

    weights = {**DEFAULT_WEIGHTS, **(config.jv.weights or {})}
    checks: list[Check] = []

    forward_points = sum(int(np.count_nonzero(c.voltage > 0)) for c in conditions)
    forward_weight = sum(float(weights.get(name, 0.0)) for name in FORWARD_TERMS)
    if forward_points >= 10 and forward_weight == 0.0:
        checks.append(
            Check(
                "loss coverage", WARN,
                f"{forward_points} measured points above 0 V carry no weight",
                "every forward-bias term is zero, so the forward branch and any "
                "S-kink are not fitted; give s_shape_match or forward_curve_fit "
                "a weight to fit them",
            )
        )

    kinked = [c.label for c in conditions if _has_stall(c)]
    if kinked and float(weights.get("s_shape_match", 0.0)) == 0.0:
        checks.append(
            Check(
                "S-kink", WARN,
                f"an S-kink is present in {', '.join(kinked)} but is not weighted",
                "set jv.weights.s_shape_match so the kink is fitted rather than "
                "smoothed over",
            )
        )
    elif kinked:
        checks.append(
            Check("S-kink", OK, f"S-kink present in {', '.join(kinked)} and weighted")
        )
    return checks


def _has_stall(condition) -> bool:
    """Whether a measured curve shows an S-kink in forward bias."""
    mask = condition.voltage >= 0.0
    if np.count_nonzero(mask) < 8:
        return False
    features = stall_features(condition.voltage[mask], condition.current[mask])
    return bool(np.isfinite(features["depth"]) and features["depth"] > 0.05)


def check_run(
    config: StudyConfig,
    space: ParameterSpace,
    conditions: tuple,
) -> tuple[Check, float | None]:
    """Run one simulation at the defaults and score it."""
    defaults = np.array([p.default for p in config.active_params], dtype=float)
    u = np.clip(space.to_normalised(defaults), 0.0, 1.0)

    simulator = JvSimulator(config.sim, config.jv)
    started = time.perf_counter()
    try:
        simulator.runner.prepare()
        result = simulator.run(space.trial_key(u), space.cli_args(u))
    except Exception as exc:
        return Check("test simulation", FAIL, str(exc)), None
    elapsed = time.perf_counter() - started

    if not result.ok:
        return Check(
            "test simulation", WARN,
            f"the default parameters did not solve: {result.error}",
            "the search can still run, but check the defaults are sensible",
        ), None

    detail = f"{elapsed:.1f} s, {len(result.column('Vext'))} voltage points"
    if conditions:
        value = JvLossModel(config.jv, conditions).score(result.curves)
        detail += f", loss at defaults {value.scalar:.4f}"
    return Check("test simulation", OK, detail), result.wall_s
