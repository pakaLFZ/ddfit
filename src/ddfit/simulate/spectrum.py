"""Generate monochromatic illumination spectra.

An absolute EQE measurement illuminates the device one wavelength at a time
and asks what fraction of incident photons are collected. Reproducing that in
simulation means handing SIMsalabim a spectrum file containing a single
narrow line rather than the solar spectrum.

This is the alternative to the differential method, which adds a small
monochromatic perturbation on top of broadband illumination and infers the
response from the difference. That method assumes the device responds
linearly to intensity. A space-charge-limited device does not — photocurrent
grows roughly as the three-quarter power of intensity — so the differential
result is not the absolute EQE for the devices this package targets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PLANCK_J_S = 6.62607015e-34
SPEED_OF_LIGHT_M_S = 2.99792458e8
LINE_WIDTH_NM = 1.0
"""Width of the generated line.

A finite width is needed because SIMsalabim integrates the spectrum over
wavelength; a single sample would integrate to nothing.
"""

SAMPLES_PER_LINE = 9


def monochromatic(
    wavelength_nm: float,
    photon_flux_m2_s: float,
    width_nm: float = LINE_WIDTH_NM,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a narrow illumination line at one wavelength.

    Parameters
    ----------
    wavelength_nm
        Centre wavelength in nanometres.
    photon_flux_m2_s
        Total incident photon flux in photons per square metre per second.
        The line is scaled so its integral carries exactly this flux.
    width_nm
        Full width of the line in nanometres.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Wavelengths in metres and spectral irradiance in W m^-2 m^-1, the
        units SIMsalabim expects in a spectrum file.
    """
    half = 0.5 * float(width_nm)
    lambdas_nm = np.linspace(
        wavelength_nm - half, wavelength_nm + half, SAMPLES_PER_LINE
    )
    lambdas_m = lambdas_nm * 1e-9

    # Triangular line: smooth enough to integrate cleanly, narrow enough to
    # count as monochromatic against a 3 nm measurement grid.
    shape = 1.0 - np.abs(lambdas_nm - wavelength_nm) / half
    shape = np.clip(shape, 0.0, None)

    area = np.trapezoid(shape, lambdas_m)
    if area <= 0:
        raise ValueError("degenerate line shape; check width_nm")

    photon_energy_j = PLANCK_J_S * SPEED_OF_LIGHT_M_S / (wavelength_nm * 1e-9)
    irradiance_w_m2 = float(photon_flux_m2_s) * photon_energy_j
    spectral = shape * (irradiance_w_m2 / area)
    return lambdas_m, spectral


def write_spectrum(path: str | Path, lambdas_m: np.ndarray, spectral: np.ndarray) -> Path:
    """Write a spectrum in SIMsalabim's format.

    Parameters
    ----------
    path
        Destination file.
    lambdas_m
        Wavelengths in metres, ascending.
    spectral
        Spectral irradiance in W m^-2 m^-1.

    Returns
    -------
    pathlib.Path
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["lambda I"]
    lines.extend(
        f"{wavelength:.6E} {value:.6E}"
        for wavelength, value in zip(lambdas_m, spectral)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def photon_flux_from_irradiance(
    irradiance_w_m2: float,
    wavelength_nm: float,
) -> float:
    """Convert an irradiance to a photon flux at one wavelength.

    Parameters
    ----------
    irradiance_w_m2
        Incident power per unit area, in W/m^2.
    wavelength_nm
        Wavelength in nanometres.

    Returns
    -------
    float
        Photon flux in photons per square metre per second.
    """
    photon_energy_j = PLANCK_J_S * SPEED_OF_LIGHT_M_S / (float(wavelength_nm) * 1e-9)
    return float(irradiance_w_m2) / photon_energy_j


def wavelength_grid(
    lambda_min_nm: float,
    lambda_max_nm: float,
    step_nm: float,
) -> np.ndarray:
    """Build the wavelength grid an EQE sweep will simulate.

    Parameters
    ----------
    lambda_min_nm, lambda_max_nm
        Inclusive bounds in nanometres.
    step_nm
        Spacing in nanometres.

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    ValueError
        If the bounds or step are not usable.
    """
    if step_nm <= 0:
        raise ValueError("wavelength step must be positive")
    if lambda_max_nm <= lambda_min_nm:
        raise ValueError("lambda_max_nm must exceed lambda_min_nm")
    count = int(round((lambda_max_nm - lambda_min_nm) / step_nm)) + 1
    return np.linspace(lambda_min_nm, lambda_max_nm, count)
