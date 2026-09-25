"""External quantum efficiency by absolute monochromatic simulation.

One simulation per wavelength, each with a narrow illumination line, plus one
dark simulation at the same bias. The quantum efficiency at each wavelength
is the photocurrent divided by the incident photon flux, in elementary
charges per photon.

The wavelengths are independent of one another, which is the point. The
previous implementation ran them strictly in sequence — roughly 250 solver
calls one after another for every trial — because the library it used
rewrote parameter files per run and that was not safe to parallelise. Setting
parameters on the command line removes the shared state and with it the
reason to serialise.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ddfit.config.schema import EqeConfig, SimConfig
from ddfit.simulate.simss import SimssRunner
from ddfit.simulate.spectrum import (
    monochromatic,
    wavelength_grid,
    write_spectrum,
)

ELEMENTARY_CHARGE_C = 1.602176634e-19
SPECTRUM_SUBDIR = "spectra"


@dataclass
class EqeSpectrum:
    """A simulated quantum efficiency spectrum.

    Attributes
    ----------
    wavelength_nm
        Wavelengths simulated.
    eqe
        Quantum efficiency, in collected charges per incident photon.
    photocurrent
        Photocurrent density at each wavelength, in A/m^2.
    dark_current
        Dark current density at the same bias, in A/m^2.
    bias_v
        Applied bias in volts.
    failures
        How many wavelengths produced no usable simulation.
    """

    wavelength_nm: np.ndarray
    eqe: np.ndarray
    photocurrent: np.ndarray
    dark_current: float
    bias_v: float
    failures: int = 0

    @property
    def peak_wavelength_nm(self) -> float:
        """Wavelength of maximum response, NaN when nothing succeeded."""
        usable = np.isfinite(self.eqe)
        if not usable.any():
            return float("nan")
        return float(self.wavelength_nm[usable][int(np.argmax(self.eqe[usable]))])

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return the spectrum as named arrays for storage."""
        return {
            "eqe_wavelength_nm": self.wavelength_nm,
            "eqe": self.eqe,
            "eqe_photocurrent": self.photocurrent,
        }


class EqeSimulator:
    """Simulates absolute EQE spectra, one wavelength at a time, in parallel.

    Parameters
    ----------
    sim
        Simulation paths and solver settings.
    eqe
        EQE settings: wavelength range, step and source intensity.
    runner
        Solver driver. One is created if not supplied.
    n_threads
        How many wavelengths to run at once. Threads are used rather than
        processes because each one only waits on a subprocess.
    """

    def __init__(
        self,
        sim: SimConfig,
        eqe: EqeConfig,
        runner: SimssRunner | None = None,
        n_threads: int = 8,
    ) -> None:
        self._sim = sim
        self._eqe = eqe
        self._runner = runner or SimssRunner(sim)
        self._n_threads = max(1, int(n_threads))

    def run(
        self,
        key: str,
        overrides: list[str],
        bias_v: float | None = None,
        step_nm: float | None = None,
    ) -> EqeSpectrum:
        """Simulate a full EQE spectrum for one parameter set.

        Parameters
        ----------
        key
            Trial key, used to name this sweep's working files.
        overrides
            Parameter override arguments for the trial.
        bias_v
            Applied bias. Defaults to the study's ``loss_bias_v``.
        step_nm
            Wavelength spacing. Defaults to the study's search grid; pass the
            fine grid for a finalist. A coarse grid is enough to locate a
            response peak and measure its width, and costs a fifth as much.

        Returns
        -------
        EqeSpectrum
        """
        self._runner.prepare()
        bias = float(bias_v if bias_v is not None else self._eqe.loss_bias_v)
        grid = wavelength_grid(
            self._eqe.lambda_min_nm,
            self._eqe.lambda_max_nm,
            float(step_nm if step_nm is not None else self._eqe.lambda_step_nm),
        )

        dark = self._dark_current(key, overrides, bias)
        currents = self._sweep(key, overrides, bias, grid)

        photocurrent = currents - dark
        flux = float(self._eqe.mono_intensity)
        efficiency = np.where(
            np.isfinite(photocurrent),
            np.abs(photocurrent) / (ELEMENTARY_CHARGE_C * flux),
            np.nan,
        )
        return EqeSpectrum(
            wavelength_nm=grid,
            eqe=efficiency,
            photocurrent=photocurrent,
            dark_current=dark,
            bias_v=bias,
            failures=int(np.count_nonzero(~np.isfinite(currents))),
        )

    def _sweep(
        self,
        key: str,
        overrides: list[str],
        bias: float,
        grid: np.ndarray,
    ) -> np.ndarray:
        """Run every wavelength, concurrently, returning terminal currents."""
        with ThreadPoolExecutor(max_workers=self._n_threads) as pool:
            results = list(
                pool.map(
                    lambda item: self._one_wavelength(key, overrides, bias, *item),
                    enumerate(grid),
                )
            )
        return np.array(results, dtype=float)

    def _one_wavelength(
        self,
        key: str,
        overrides: list[str],
        bias: float,
        index: int,
        wavelength_nm: float,
    ) -> float:
        """Simulate one wavelength and return the terminal current density."""
        spectrum_path = self._write_line(key, index, wavelength_nm)
        half_window = max(2.0, 2.0 * float(self._eqe.lambda_step_nm))
        extra = {
            "-spectrum": spectrum_path.as_posix(),
            "-lambda_min": f"{(wavelength_nm - half_window) * 1e-9:.6E}",
            "-lambda_max": f"{(wavelength_nm + half_window) * 1e-9:.6E}",
            "-Vmin": f"{bias:.6g}",
            "-Vmax": f"{bias:.6g}",
            "-Vstep": "0.05",
            "-G_frac": "1",
        }
        result = self._runner.run(
            key=f"{key}-l{index:04d}", overrides=overrides, extra=extra
        )
        spectrum_path.unlink(missing_ok=True)
        return _current_at(result, bias)

    def _dark_current(self, key: str, overrides: list[str], bias: float) -> float:
        """Simulate the dark current at the measurement bias.

        Subtracted from every wavelength, so it is computed once rather than
        once per wavelength.
        """
        result = self._runner.run(
            key=f"{key}-dark",
            overrides=overrides,
            extra={
                "-G_frac": "0",
                "-Vmin": f"{bias:.6g}",
                "-Vmax": f"{bias:.6g}",
                "-Vstep": "0.05",
            },
        )
        current = _current_at(result, bias)
        return 0.0 if not np.isfinite(current) else current

    def _write_line(self, key: str, index: int, wavelength_nm: float) -> Path:
        """Write the monochromatic spectrum file for one wavelength."""
        lambdas_m, spectral = monochromatic(
            wavelength_nm, float(self._eqe.mono_intensity)
        )
        path = (
            self._runner.workdir.root
            / SPECTRUM_SUBDIR
            / f"{key[:12]}-{index:04d}.txt"
        )
        return write_spectrum(path, lambdas_m, spectral)


def _current_at(result, bias: float) -> float:
    """Extract the terminal current density at one bias from a result."""
    if not result.ok:
        return float("nan")
    voltage = result.curves.get("Vext")
    current = result.curves.get("Jext")
    if voltage is None or current is None or voltage.size == 0:
        return float("nan")
    nearest = int(np.argmin(np.abs(voltage - bias)))
    return float(current[nearest])
