"""Load experimental measurements.

Current density is in A/m^2 throughout, matching both the experimental CSVs
and SIMsalabim's ``Jext`` column. No unit conversion happens anywhere in this
package; a factor of ten introduced here would be almost invisible and would
corrupt every fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ddfit.config.schema import EqeConfig, JvConfig


@dataclass(frozen=True)
class JvCondition:
    """One experimental JV measurement.

    Attributes
    ----------
    label
        Human-readable name, e.g. ``"1 sun"``.
    weight
        Relative importance when several conditions are fitted together.
    voltage, current
        Measured curve, sorted ascending in voltage and clipped to the
        simulated window.
    """

    label: str
    weight: float
    voltage: np.ndarray
    current: np.ndarray

    def __len__(self) -> int:
        return int(self.voltage.size)


@dataclass(frozen=True)
class EqeMeasurement:
    """One experimental EQE spectrum at a fixed bias.

    Attributes
    ----------
    bias_label
        Column the spectrum was read from, e.g. ``"-2 V"``.
    wavelength_nm
        Wavelengths in nanometres, ascending.
    eqe
        External quantum efficiency, dimensionless.
    """

    bias_label: str
    wavelength_nm: np.ndarray
    eqe: np.ndarray


def load_jv_conditions(
    jv: JvConfig,
    root: str | Path,
) -> tuple[JvCondition, ...]:
    """Read every experimental JV file named by a study.

    Parameters
    ----------
    jv
        Voltage window and the list of data files.
    root
        Directory that relative file paths resolve against.

    Returns
    -------
    tuple[JvCondition, ...]

    Raises
    ------
    FileNotFoundError
        If a named file is missing.
    ValueError
        If clipping to the voltage window leaves fewer than three points.
    """
    root = Path(root)
    conditions = []
    for rel, weight, label in jv.data_files:
        path = Path(rel)
        if not path.is_absolute():
            path = root / path
        conditions.append(
            load_jv_file(path, jv.v_min, jv.v_max, weight, label or path.stem)
        )
    return tuple(conditions)


def load_jv_file(
    path: str | Path,
    v_min: float,
    v_max: float,
    weight: float = 1.0,
    label: str = "",
) -> JvCondition:
    """Read one two-column JV CSV.

    The files carry no header; column one is voltage in volts and column two
    is current density in A/m^2.

    Parameters
    ----------
    path
        CSV file.
    v_min, v_max
        Voltage window to clip to.
    weight
        Relative importance of this condition.
    label
        Name for reports and figures.

    Returns
    -------
    JvCondition

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If fewer than three points survive clipping.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"experimental JV file not found: {path}")

    frame = pd.read_csv(path, header=None, names=["V", "J"], comment="#")
    frame = frame.dropna()
    frame = frame[(frame["V"] >= v_min) & (frame["V"] <= v_max)]
    frame = frame.sort_values("V").reset_index(drop=True)

    if len(frame) < 3:
        raise ValueError(
            f"{path}: only {len(frame)} point(s) fall inside the voltage window "
            f"[{v_min}, {v_max}]; widen the window or check the file"
        )

    return JvCondition(
        label=label or path.stem,
        weight=float(weight),
        voltage=frame["V"].to_numpy(dtype=float),
        current=frame["J"].to_numpy(dtype=float),
    )


def load_eqe(eqe: EqeConfig, root: str | Path) -> EqeMeasurement | None:
    """Read the experimental EQE spectrum named by a study.

    Parameters
    ----------
    eqe
        EQE settings, including the CSV path and which bias column to read.
    root
        Directory that a relative path resolves against.

    Returns
    -------
    EqeMeasurement or None
        None when EQE is disabled for this study.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    KeyError
        If the requested bias column is absent, listing what is available.
    """
    if not eqe.enabled:
        return None

    path = Path(eqe.csv_path)
    if not path.is_absolute():
        path = Path(root) / path
    if not path.is_file():
        raise FileNotFoundError(f"experimental EQE file not found: {path}")

    frame = pd.read_csv(path)
    wavelength_column = _find_wavelength_column(frame, path)
    if eqe.bias_column not in frame.columns:
        raise KeyError(
            f"{path}: bias column {eqe.bias_column!r} not found; "
            f"available: {[c for c in frame.columns if c != wavelength_column]}"
        )

    frame = frame[[wavelength_column, eqe.bias_column]].dropna()
    frame = frame.sort_values(wavelength_column)
    return EqeMeasurement(
        bias_label=eqe.bias_column,
        wavelength_nm=frame[wavelength_column].to_numpy(dtype=float),
        eqe=frame[eqe.bias_column].to_numpy(dtype=float),
    )


def _find_wavelength_column(frame: pd.DataFrame, path: Path) -> str:
    """Locate the wavelength column, tolerating small header variations."""
    for column in frame.columns:
        if "wavelength" in str(column).lower() or str(column).strip().lower() in {
            "nm",
            "lambda",
        }:
            return column
    raise KeyError(
        f"{path}: no wavelength column found; columns are {list(frame.columns)}"
    )
