"""Load a study from ``study.toml`` plus a ``params.csv`` parameter table.

The split is deliberate. Settings that are set once live in TOML; the
parameter table, which is edited every round, lives in a CSV that opens in a
spreadsheet. Both files are validated here so that a malformed study fails
before any simulation is launched.
"""

from __future__ import annotations

import csv
import tomllib
from pathlib import Path

from ddfit.config.common import ConfigError, resolve_path
from ddfit.config.schema import (
    ROLE_FIT,
    ROLE_FIXED,
    ROLE_OFF,
    AnalyseConfig,
    EqeConfig,
    JvConfig,
    OptConfig,
    ParamSpec,
    SimConfig,
    StudyConfig,
)
from ddfit.config.validate import validate, validate_paths

PARAM_COLUMNS = (
    "key",
    "file",
    "param_name",
    "default",
    "min",
    "max",
    "log",
    "derive_target",
    "derive_expr",
    "role",
    "unit",
)

_TRUE = {"1", "true", "yes", "y", "t"}
_FALSE = {"0", "false", "no", "n", "f", ""}

ROLE_WORDS = {
    "fit": ROLE_FIT,
    "free": ROLE_FIT,
    "search": ROLE_FIT,
    "vary": ROLE_FIT,
    "fixed": ROLE_FIXED,
    "fix": ROLE_FIXED,
    "const": ROLE_FIXED,
    "constant": ROLE_FIXED,
    "known": ROLE_FIXED,
    "off": ROLE_OFF,
    "skip": ROLE_OFF,
    "ignore": ROLE_OFF,
}
"""Words accepted in the ``role`` column.

Several spellings per role because this column is edited in a spreadsheet by
hand, and rejecting a study because someone wrote ``constant`` instead of
``fixed`` helps nobody.
"""


def load_study(config_path: str | Path) -> StudyConfig:
    """Read a study configuration from disk.

    Parameters
    ----------
    config_path
        Path to ``study.toml``. All relative paths inside it are resolved
        against the directory containing this file.

    Returns
    -------
    StudyConfig
        Validated, frozen configuration.

    Raises
    ------
    ConfigError
        If the file is missing, a required key is absent, or a parameter row
        is invalid.
    """
    config_path = Path(config_path).resolve()
    if not config_path.is_file():
        raise ConfigError(f"study config not found: {config_path}")

    root = config_path.parent
    with open(config_path, "rb") as handle:
        raw = tomllib.load(handle)

    study = raw.get("study", {})
    params_rel = study.get("params", "params.csv")
    params_path = resolve_path(root, params_rel)
    params = load_params(params_path)

    known, groups = _build_known(raw.get("known", {}))
    sim = _build_sim(raw.get("paths", {}), raw.get("sim", {}), root)
    jv = _build_jv(raw.get("jv", {}))
    eqe = _build_eqe(raw.get("eqe", {}))
    opt = _build_opt(raw.get("optimise", {}))
    analyse = _build_analyse(raw.get("analyse", {}))

    config = StudyConfig(
        name=study.get("name", root.name),
        root=root,
        params=params,
        sim=sim,
        jv=jv,
        eqe=eqe,
        opt=opt,
        analyse=analyse,
        store_path=resolve_path(root, study.get("store", ".ddfit/trials.db")),
        output_dir=resolve_path(root, study.get("output_dir", "output")),
        config_files=(config_path, params_path),
        known=known,
        known_groups=groups,
    )
    if known:
        # Applied here rather than left to the caller so that a measured value
        # written down in study.toml is in force for every command, including
        # the ones nobody remembers to pass a flag to.
        from ddfit.config import overrides

        config = overrides.apply(config, fix=known)
    validate(config)
    validate_paths(config)
    return config


def _build_known(section: dict) -> tuple[dict[str, float], dict[str, object]]:
    """Split a ``[known]`` section into always-applied values and named groups.

    A scalar is a measured value that holds for this study whatever else is
    being asked, so it applies on every run. A table or a list is a named set
    that applies only when asked for by name, which is what makes it possible
    to compare "given the SCLC mobilities" against "given nothing" without
    editing anything.

    Parameters
    ----------
    section
        The raw ``[known]`` table from ``study.toml``.

    Returns
    -------
    tuple[dict[str, float], dict[str, object]]
        Always-applied name-to-value pairs, and the named groups.

    Raises
    ------
    ConfigError
        If an entry is neither a number, a table, nor a list of names.
    """
    always: dict[str, float] = {}
    groups: dict[str, object] = {}
    for name, value in (section or {}).items():
        if isinstance(value, bool):
            raise ConfigError(f"known.{name}: expected a number, got a boolean")
        if isinstance(value, (int, float)):
            always[str(name)] = float(value)
        elif isinstance(value, (dict, list)):
            groups[str(name)] = value
        else:
            raise ConfigError(
                f"known.{name}: expected a number, a table of name = value, "
                "or a list of parameter names"
            )
    return always, groups


def load_params(params_path: str | Path) -> tuple[ParamSpec, ...]:
    """Read the parameter table.

    Parameters
    ----------
    params_path
        Path to a CSV with the columns listed in :data:`PARAM_COLUMNS`. Only
        ``key``, ``file``, ``default``, ``min`` and ``max`` are required; the
        rest may be blank.

    Returns
    -------
    tuple[ParamSpec, ...]
        Specs in file order, including inactive ones.

    Raises
    ------
    ConfigError
        If the file is missing, a required column is absent, or a row holds a
        value that cannot be parsed.
    """
    params_path = Path(params_path)
    if not params_path.is_file():
        raise ConfigError(f"parameter table not found: {params_path}")

    with open(params_path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ConfigError(f"parameter table is empty: {params_path}")

    missing = {"key", "file", "default", "min", "max"} - set(rows[0])
    if missing:
        raise ConfigError(
            f"{params_path}: missing required column(s): {sorted(missing)}"
        )

    specs = [_row_to_spec(row, index, params_path) for index, row in enumerate(rows, 2)]
    _check_unique_keys(specs, params_path)
    return tuple(specs)


def _row_to_spec(row: dict[str, str], line: int, path: Path) -> ParamSpec:
    """Convert one CSV row into a ParamSpec, applying the auto log rule."""
    key = (row.get("key") or "").strip()
    if not key:
        raise ConfigError(f"{path}:{line}: empty 'key'")

    lo = _to_float(row.get("min"), key, "min", line, path)
    hi = _to_float(row.get("max"), key, "max", line, path)
    if not hi > lo:
        raise ConfigError(f"{path}:{line}: {key}: max ({hi}) must exceed min ({lo})")

    log_raw = (row.get("log") or "").strip().lower()
    if log_raw in _TRUE:
        log = True
    elif log_raw in _FALSE and log_raw != "":
        log = False
    else:
        # Historical auto-detection rule: span of more than two decades.
        log = lo > 0 and hi > 0 and hi / lo > 100

    derive_target = (row.get("derive_target") or "").strip() or None
    derive_expr = (row.get("derive_expr") or "").strip() or None
    if bool(derive_target) != bool(derive_expr):
        raise ConfigError(
            f"{path}:{line}: {key}: derive_target and derive_expr must be set together"
        )

    return ParamSpec(
        key=key,
        file=(row.get("file") or "").strip(),
        param_name=(row.get("param_name") or "").strip() or key,
        default=_to_float(row.get("default"), key, "default", line, path),
        lo=lo,
        hi=hi,
        log=log,
        derive_target=derive_target,
        derive_expr=derive_expr,
        role=_read_role(row, key, line, path),
        unit=(row.get("unit") or "").strip(),
    )


def _read_role(row: dict[str, str], key: str, line: int, path: Path) -> str:
    """Decide whether a row is fitted, held constant, or left alone.

    The ``role`` column is authoritative. When it is absent or blank the
    older ``active`` column is consulted, where ``1`` means fit and ``0``
    means off. That mapping preserves what existing studies already do:
    ``active=0`` never wrote the parameter, so it becomes ``off`` rather than
    ``fixed``, and no study changes behaviour by being reloaded.
    """
    raw = (row.get("role") or "").strip().lower()
    if raw:
        try:
            return ROLE_WORDS[raw]
        except KeyError as exc:
            accepted = ", ".join(sorted(set(ROLE_WORDS)))
            raise ConfigError(
                f"{path}:{line}: {key}: role {raw!r} not recognised "
                f"(accepted: {accepted})"
            ) from exc

    legacy = (row.get("active") or "1").strip().lower()
    if legacy in _FALSE and legacy != "":
        return ROLE_OFF
    return ROLE_FIT


def _check_unique_keys(specs: list[ParamSpec], path: Path) -> None:
    """Raise if two rows share a key, which would silently shadow one."""
    seen: set[str] = set()
    for spec in specs:
        if spec.key in seen:
            raise ConfigError(f"{path}: duplicate parameter key {spec.key!r}")
        seen.add(spec.key)


def _build_sim(paths: dict, sim: dict, root: Path) -> SimConfig:
    """Assemble SimConfig, resolving every path against the study root."""
    return SimConfig(
        data_dir=resolve_path(root, paths.get("data_dir", "data")),
        simss_dir=resolve_path(root, paths.get("simss_dir", "SIMsalabim/SimSS")),
        nk_data_dir=resolve_path(root, paths.get("nk_data_dir", "SIMsalabim/Data")),
        work_dir=resolve_path(root, paths.get("work_dir", ".ddfit/run")),
        setup_file=sim.get("setup_file", "simulation_setup.txt"),
        timeout_s=float(sim.get("timeout_s", 120.0)),
        var_file=str(sim.get("var_file", "none")),
        output_ratio=int(sim.get("output_ratio", 1)),
        ok_exit_codes=tuple(int(c) for c in sim.get("ok_exit_codes", (0, 95))),
        extra_cli={str(k): str(v) for k, v in sim.get("extra_cli", {}).items()},
    )


def _build_jv(jv: dict) -> JvConfig:
    """Assemble JvConfig including the list of experimental conditions."""
    data = tuple(
        (str(item["file"]), float(item.get("weight", 1.0)), str(item.get("label", "")))
        for item in jv.get("data", [])
    )
    return JvConfig(
        v_min=float(jv.get("v_min", -2.0)),
        v_max=float(jv.get("v_max", 1.2)),
        v_step=float(jv.get("v_step", 0.05)),
        sim_v_min=_optional_float(jv.get("sim_v_min")),
        sim_v_max=_optional_float(jv.get("sim_v_max")),
        weights=dict(jv.get("weights", {})),
        options=dict(jv.get("options", {})),
        data_files=data,
    )


def _optional_float(value) -> float | None:
    """Read a setting that may be absent, keeping absence distinct from zero."""
    return None if value is None else float(value)


def _build_eqe(eqe: dict) -> EqeConfig:
    """Assemble EqeConfig; disabled studies still get a valid object."""
    return EqeConfig(
        enabled=bool(eqe.get("enabled", False)),
        method=str(eqe.get("method", "absolute")),
        csv_path=str(eqe.get("csv_path", "")),
        bias_column=str(eqe.get("bias_column", "")),
        bias_voltages=tuple(float(v) for v in eqe.get("bias_voltages", ())),
        loss_bias_v=float(eqe.get("loss_bias_v", 0.0)),
        lambda_min_nm=float(eqe.get("lambda_min_nm", 350.0)),
        lambda_max_nm=float(eqe.get("lambda_max_nm", 1100.0)),
        lambda_step_nm=float(eqe.get("lambda_step_nm", 15.0)),
        lambda_step_fine_nm=float(eqe.get("lambda_step_fine_nm", 3.0)),
        mono_intensity=float(eqe.get("mono_intensity", 1e9)),
        weights=dict(eqe.get("weights", {})),
        options=dict(eqe.get("options", {})),
    )


def _build_opt(opt: dict) -> OptConfig:
    """Assemble OptConfig; unknown keys go to the backend untouched."""
    seed = opt.get("seed")
    return OptConfig(
        method=str(opt.get("method", "de_niching")),
        budget=int(opt.get("budget", 1000)),
        n_seed=int(opt.get("n_seed", 100)),
        n_parallel=int(opt.get("n_parallel", 8)),
        n_polish=int(opt.get("n_polish", 0)),
        seed=None if seed is None else int(seed),
        settings=dict(opt.get("settings", {})),
    )


def _build_analyse(analyse: dict) -> AnalyseConfig:
    """Assemble AnalyseConfig for the degeneracy mapping stage."""
    return AnalyseConfig(
        threshold_factor=float(analyse.get("threshold_factor", 1.25)),
        threshold_mode=str(analyse.get("threshold_mode", "factor")),
        min_cluster_size=int(analyse.get("min_cluster_size", 20)),
        min_candidates=int(analyse.get("min_candidates", 30)),
        map_samples=int(analyse.get("map_samples", 20000)),
        resimulate=int(analyse.get("resimulate", 200)),
        barrier_points=int(analyse.get("barrier_points", 5)),
        barrier_margin=float(analyse.get("barrier_margin", 1.0)),
    )


def _to_float(value: str | None, key: str, column: str, line: int, path: Path) -> float:
    """Parse a CSV cell as a float with a message that names the cell."""
    try:
        return float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{path}:{line}: {key}: column {column!r} is not a number: {value!r}"
        ) from exc

