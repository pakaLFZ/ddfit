"""Create a study from an existing case folder.

Starting a new fit should not mean copying someone else's config and editing
until it stops erroring. This reads the SIMsalabim files that are already
there, works out which parameters exist, what they are currently set to and
what units they carry, and writes a ``params.csv`` and ``study.toml`` that run
as-is. Bounds default to a span around the current value, which is a starting
point to edit rather than a claim about the physics.
"""

from __future__ import annotations

from pathlib import Path

from ddfit.config.loader import PARAM_COLUMNS
from ddfit.simulate import devpar
from ddfit.units import UnitTable

SUGGESTED = (
    ("G_ehp", "BHJ", 0.5, 3.0),
    ("mu_n", "BHJ", 1.0, 1.5),
    ("N_t_bulk", "BHJ", 1.0, 1.0),
    ("W_L", "simulation_setup", 0.0, 0.0),
    ("W_R", "simulation_setup", 0.0, 0.0),
)
"""Parameters enabled by default, with how many decades to span each way.

Chosen because they are the ones a JV fit can actually determine: generation
rate and mobility set the reverse-bias current, trap density sets
recombination, and the work functions set the built-in potential. Everything
else is written out inactive for the user to enable deliberately.
"""

DECADE_SPAN = 1.0
WORK_FUNCTION_MARGIN_EV = 0.4
SKIP_PARAMETERS = {
    "l1", "l2", "l3", "l4", "l5",
    "Vmin", "Vmax", "Vstep", "Vacc", "NJV", "Vscan", "Vdist",
    "JVFile", "varFile", "scParsFile", "logFile", "expJV", "outputRatio",
    "autoTidy", "pauseAtEnd", "useExpData", "timeout", "limitDigits",
    "nkSubstrate", "nkTCO", "nkBE", "nkLayer", "spectrum",
    "intTrapFile", "bulkTrapFile", "fitMode", "fitThreshold",
    "tolDens", "tolPois", "maxDelV", "maxItPois", "maxItSS", "currDiffInt",
    "grad", "minAcc", "maxAcc", "ignoreNegDens", "failureMode",
    "leftElec", "mobnDep", "mobpDep", "intTrapType", "bulkTrapType",
    "ionsMayEnter", "preCond", "Vpre", "fixIons", "untilVoc", "NP",
}
"""Parameters that are not continuous physics: files, numerics, sweeps, switches.

Switches such as ``leftElec`` and ``mobnDep`` take discrete values that a
continuous search would interpolate into nonsense, so they are never offered
as fittable.
"""


def scaffold(
    target: str | Path,
    data_dir: str | Path,
    simss_dir: str | Path,
    jv_files: list[str] | None = None,
    name: str = "",
    force: bool = False,
) -> list[Path]:
    """Write ``study.toml`` and ``params.csv`` for a case folder.

    Parameters
    ----------
    target
        Directory to write the study files into.
    data_dir
        Directory holding ``simulation_setup.txt`` and the layer files.
    simss_dir
        Directory holding ``simss.exe``.
    jv_files
        Experimental JV CSV files. Auto-detected from ``data_dir`` if omitted.
    name
        Study name. Defaults to the target directory name.
    force
        Overwrite existing files.

    Returns
    -------
    list[pathlib.Path]
        The files written.

    Raises
    ------
    FileNotFoundError
        If the data directory or its setup file is missing.
    FileExistsError
        If a file exists and ``force`` is false.
    """
    target = Path(target)
    data_dir = Path(data_dir)
    setup = data_dir / "simulation_setup.txt"
    if not setup.is_file():
        raise FileNotFoundError(f"simulation_setup.txt not found in {data_dir}")

    target.mkdir(parents=True, exist_ok=True)
    params_path = target / "params.csv"
    study_path = target / "study.toml"
    for path in (params_path, study_path):
        if path.exists() and not force:
            raise FileExistsError(f"{path} exists; pass force to overwrite")

    rows = discover_parameters(data_dir)
    params_path.write_text(_render_params(rows), encoding="utf-8")

    if jv_files is None:
        jv_files = [p.name for p in sorted(data_dir.glob("*sun*.csv"))]
    study_path.write_text(
        _render_study(
            name or target.name, data_dir, simss_dir, jv_files, target
        ),
        encoding="utf-8",
    )
    return [study_path, params_path]


def discover_parameters(data_dir: str | Path) -> list[dict]:
    """List the fittable parameters of a device, with current values and units.

    Parameters
    ----------
    data_dir
        Directory holding the SIMsalabim parameter files.

    Returns
    -------
    list[dict]
        One row per parameter, ready for ``params.csv``.
    """
    data_dir = Path(data_dir)
    setup = data_dir / "simulation_setup.txt"
    layers = devpar.read_layer_files(setup)
    layer_stems = {stem for stem in layers if not stem.endswith(".txt")}
    units = UnitTable.from_data_dir(data_dir)

    rows: list[dict] = []
    for path in [setup, *sorted(data_dir.glob("*.txt"))]:
        stem = "simulation_setup" if path.name == "simulation_setup.txt" else path.stem
        if stem != "simulation_setup" and stem not in layer_stems:
            continue
        if any(row["file"] == stem for row in rows):
            continue

        for name, raw in devpar.read_values(path).items():
            if name in SKIP_PARAMETERS:
                continue
            value = _as_float(raw)
            if value is None:
                continue
            rows.append(_make_row(name, stem, value, units.of(name)))
    return rows


def _make_row(name: str, stem: str, value: float, unit: str) -> dict:
    """Build one parameter row with bounds around its current value."""
    enabled = next(
        (entry for entry in SUGGESTED if entry[0] == name and entry[1] == stem), None
    )
    lo, hi = _bounds(name, value, enabled)
    return {
        "key": name if stem == "simulation_setup" else name,
        "file": stem,
        "param_name": "",
        "default": f"{value:.6g}",
        "min": f"{lo:.6g}",
        "max": f"{hi:.6g}",
        "log": "true" if lo > 0 and hi / lo > 100 else "false",
        "derive_target": "",
        "derive_expr": "",
        "role": "fit" if enabled else "off",
        "unit": unit,
    }


def _bounds(name: str, value: float, enabled) -> tuple[float, float]:
    """Choose starting bounds for a parameter.

    Work functions get an additive margin in electronvolts; everything else
    gets a multiplicative span in decades, since these quantities vary over
    orders of magnitude.
    """
    if name in ("W_L", "W_R"):
        return value - WORK_FUNCTION_MARGIN_EV, value + WORK_FUNCTION_MARGIN_EV
    if value <= 0:
        return 0.0, 1.0

    down, up = (enabled[2], enabled[3]) if enabled else (DECADE_SPAN, DECADE_SPAN)
    down = down or DECADE_SPAN
    up = up or DECADE_SPAN
    return value * 10.0**-down, value * 10.0**up


def _as_float(raw: str) -> float | None:
    """Parse a parameter value, returning None for non-numeric entries."""
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _render_params(rows: list[dict]) -> str:
    """Render the parameter rows as CSV text.

    The ``role`` column is the one to edit: ``fit`` searches the parameter
    between ``min`` and ``max``, ``fixed`` holds it at ``default`` and still
    sends it to the solver, and ``off`` leaves it out entirely so the device
    files decide.
    """
    lines = [",".join(PARAM_COLUMNS)]
    for row in rows:
        lines.append(",".join(str(row.get(column, "")) for column in PARAM_COLUMNS))
    return "\n".join(lines) + "\n"


def _render_study(
    name: str,
    data_dir: Path,
    simss_dir: Path,
    jv_files: list[str],
    target: Path,
) -> str:
    """Render ``study.toml`` text for a scaffolded study."""
    data = _relative(data_dir, target)
    simss = _relative(simss_dir, target)
    nk = _relative(Path(simss_dir).parent / "Data", target)

    entries = "\n".join(
        f'[[jv.data]]\nfile = "{data}/{filename}"\nweight = 1.0\n'
        f'label = "{Path(filename).stem}"\n'
        for filename in (jv_files or ["data/1.0-sun.csv"])
    )

    return f'''# Study configuration for {name}.
# Parameters, bounds and units live in params.csv, which opens in a spreadsheet.

[study]
name = "{name}"
params = "params.csv"
store = ".ddfit/trials.db"
output_dir = "output"

[paths]
data_dir = "{data}"
simss_dir = "{simss}"
nk_data_dir = "{nk}"
work_dir = ".ddfit/run"

[sim]
timeout_s = 120        # seconds; a run exceeding this is killed and recorded
var_file = "none"      # "none" skips the internal-variable file (much faster)

[jv]
# The fitted window: experimental points outside it are dropped, and nothing
# outside it is scored.
v_min = -2             # V
v_max = 1.2            # V
v_step = 0.05          # V

# Optional, and only needed when series resistance is fitted. The solver
# sweeps the internal voltage and reports Vext = V + J*R_series, so a sweep of
# exactly the fitted window can come back covering less than the data does.
# These widen the sweep without widening what is scored.
# sim_v_min = -2.5     # V
# sim_v_max = 1.5      # V

{entries}
# Relative weight of each loss term. Raise a weight to insist on that feature.
[jv.weights]
reverse_coverage = 10.0
forward_coverage = 2.0
reverse_curve_fit = 3.0
reverse_current_too_small = 4.0
reverse_current_too_large = 4.0
forward_curve_fit = 1.0
gradient_shape = 0.75
anchor_point_fit = 2.0

[jv.options]
pseudo_huber_delta = 0.1

# The forward terms compare asinh(J / transform_current_scale), which is
# linear well above the scale and logarithmic well below it. Leave it at 1 to
# judge the forward knee in absolute current. Lower it below the smallest
# current you care about to judge that region in relative terms instead --
# necessary when the window stops near open circuit, or a fraction of an
# A/m^2 of error there counts for nothing against the reverse plateau.
transform_current_scale = 1.0

reverse_anchor_voltages = [-1.0, -0.5, -0.1]
# forward_anchor_voltages = [0.2, 0.35, 0.5]

[eqe]
enabled = false

[optimise]
method = "de_niching"  # keeps several basins alive; see docs for alternatives
budget = 1000
n_seed = 250           # the defaults, then coverage and points near them
n_polish = 200         # local refinement of the best regions, after the search
n_parallel = 8

[optimise.settings]
population_size = 60

[analyse]
threshold_factor = 1.25   # "fits about as well" means within 25% of the best
min_cluster_size = 20
barrier_points = 5        # simulations per pair when testing for a barrier
'''


def _relative(path: Path, base: Path) -> str:
    """Express a path relative to the study directory when sensible."""
    path = Path(path).resolve()
    base = Path(base).resolve()
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()
