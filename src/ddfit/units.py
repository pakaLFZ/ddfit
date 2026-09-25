"""Units for every quantity this package reports.

A fitted parameter set is only meaningful with its units attached, and a
silent factor of ten is the easiest mistake to make and the hardest to spot.
So units are carried explicitly: read from the SIMsalabim parameter files
where possible, filled in from a table where not, and printed alongside every
value in every report.

Two conventions hold throughout and are never converted:

Current density is in **A/m^2**, matching both the experimental CSV files and
SIMsalabim's ``Jext`` column.

Parameters are in SIMsalabim's own SI-based units — metres, not centimetres.
A mobility of 1e-8 m^2/Vs is 1e-4 cm^2/Vs; the factor of 1e4 between the two
conventions is exactly the kind of error this module exists to prevent.
"""

from __future__ import annotations

import re
from pathlib import Path

from ddfit.simulate import devpar

FIXED_UNITS = {
    "V": "V",
    "J": "A/m^2",
    "Vext": "V",
    "Vint": "V",
    "Jext": "A/m^2",
    "Jint": "A/m^2",
    "loss": "dimensionless",
    "wavelength": "nm",
    "EQE": "dimensionless",
}
"""Units of the quantities this package handles directly."""

KNOWN_UNITS = {
    "mu_n": "m^2/Vs",
    "mu_p": "m^2/Vs",
    "mu_ratio": "dimensionless",
    "G_ehp": "m^-3 s^-1",
    "G_frac": "dimensionless",
    "N_c": "m^-3",
    "N_t_bulk": "m^-3",
    "N_t_int": "m^-2",
    "N_D": "m^-3",
    "N_A": "m^-3",
    "C_n_bulk": "m^3/s",
    "C_p_bulk": "m^3/s",
    "C_n_int": "m^3/s",
    "C_p_int": "m^3/s",
    "k_direct": "m^3/s",
    "nu_int_n": "m/s",
    "nu_int_p": "m/s",
    "gamma_n": "(m/V)^0.5",
    "gamma_p": "(m/V)^0.5",
    "W_L": "eV",
    "W_R": "eV",
    "E_c": "eV",
    "E_v": "eV",
    "E_t_bulk": "eV",
    "E_t_int": "eV",
    "R_series": "Ohm m^2",
    "R_shunt": "Ohm m^2",
    "L": "m",
    "eps_r": "dimensionless",
    "T": "K",
}
"""Fallback units, used when a parameter file carries no comment.

Taken from the SIMsalabim manual's parameter tables.
"""

_UNIT_FROM_COMMENT = re.compile(r"^\s*([^,]+?)\s*,")


class UnitTable:
    """Units for a study's parameters, resolved once.

    Parameters
    ----------
    units
        Parameter name to unit string.
    """

    def __init__(self, units: dict[str, str]) -> None:
        self._units = dict(units)

    @classmethod
    def from_data_dir(cls, data_dir: str | Path) -> "UnitTable":
        """Read units from the comments in a study's parameter files.

        Parameters
        ----------
        data_dir
            Directory holding ``simulation_setup.txt`` and the layer files.

        Returns
        -------
        UnitTable
            Units found in the files, with :data:`KNOWN_UNITS` filling gaps.
        """
        units = dict(KNOWN_UNITS)
        data_dir = Path(data_dir)
        if data_dir.is_dir():
            for path in sorted(data_dir.glob("*.txt")):
                for name, comment in devpar.read_comments(path).items():
                    unit = parse_unit(comment)
                    if unit:
                        units[name] = unit
        units.update(FIXED_UNITS)
        return cls(units)

    def of(self, name: str, default: str = "") -> str:
        """Return the unit of one quantity.

        Parameters
        ----------
        name
            Parameter name, either bare (``mu_n``) or qualified
            (``BHJ.mu_n``).
        default
            Returned when the unit is unknown.

        Returns
        -------
        str
        """
        if name in self._units:
            return self._units[name]
        bare = name.rsplit(".", 1)[-1]
        return self._units.get(bare, default)

    def label(self, name: str) -> str:
        """Return ``"name [unit]"`` for use as a column or axis label.

        Parameters
        ----------
        name
            Parameter name.

        Returns
        -------
        str
            The bare name when no unit is known, so labels never read
            ``mu_n []``.
        """
        unit = self.of(name)
        return f"{name} [{unit}]" if unit and unit != "dimensionless" else name

    def format(self, name: str, value: float, digits: int = 4) -> str:
        """Format one value with its unit.

        Parameters
        ----------
        name
            Parameter name.
        value
            Value to format.
        digits
            Significant digits.

        Returns
        -------
        str
        """
        unit = self.of(name)
        text = f"{value:.{digits}e}"
        return f"{text} {unit}" if unit and unit != "dimensionless" else text

    def as_dict(self) -> dict[str, str]:
        """Return the whole table."""
        return dict(self._units)


def parse_unit(comment: str) -> str:
    """Extract the unit from a SIMsalabim parameter comment.

    The convention is ``unit, description``, as in ``m^2/Vs, zero field
    mobility``. A comment with no comma is a description with no unit.

    Parameters
    ----------
    comment
        Comment text, without the leading asterisk.

    Returns
    -------
    str
        The unit, or an empty string when the comment carries none.
    """
    match = _UNIT_FROM_COMMENT.match(comment)
    if not match:
        return ""
    candidate = match.group(1).strip()
    # A long phrase before the comma is prose, not a unit.
    if not candidate or len(candidate) > 16 or " " in candidate.strip(" ^"):
        return ""
    return candidate
