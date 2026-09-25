"""Current-voltage sweeps.

Thin layer over :class:`ddfit.simulate.simss.SimssRunner` that applies the
study's voltage window. It exists so the voltage range lives in exactly one
place and so a sweep can be widened for a single call without disturbing the
study configuration.
"""

from __future__ import annotations

from ddfit.config.schema import JvConfig, SimConfig
from ddfit.simulate.results import SimResult
from ddfit.simulate.simss import SimssRunner
from ddfit.simulate.workdir import WorkDir


class JvSimulator:
    """Runs a JV sweep over the study's voltage window.

    Parameters
    ----------
    sim
        Simulation paths and solver settings.
    jv
        Voltage sweep settings.
    runner
        Solver driver. One is created if not supplied.
    """

    def __init__(
        self,
        sim: SimConfig,
        jv: JvConfig,
        runner: SimssRunner | None = None,
    ) -> None:
        self._sim = sim
        self._jv = jv
        self._runner = runner or SimssRunner(sim)

    @property
    def runner(self) -> SimssRunner:
        """The underlying solver driver."""
        return self._runner

    @property
    def workdir(self) -> WorkDir:
        """The staged working directory."""
        return self._runner.workdir

    def run(
        self,
        key: str,
        overrides: list[str],
        v_min: float | None = None,
        v_max: float | None = None,
        v_step: float | None = None,
        keep_outputs: bool = False,
    ) -> SimResult:
        """Simulate one JV sweep.

        Parameters
        ----------
        key
            Content hash identifying this run.
        overrides
            Parameter override arguments for this trial.
        v_min, v_max, v_step
            Override the study's voltage window for this call only.
        keep_outputs
            Leave output files on disk after parsing.

        Returns
        -------
        SimResult
            Parsed JV curves, or a failure status.
        """
        return self._runner.run(
            key=key,
            overrides=overrides,
            extra=self.sweep_args(v_min, v_max, v_step),
            keep_outputs=keep_outputs,
        )

    def sweep_args(
        self,
        v_min: float | None = None,
        v_max: float | None = None,
        v_step: float | None = None,
    ) -> dict[str, str]:
        """Build the voltage-window override arguments.

        Parameters
        ----------
        v_min, v_max, v_step
            Values to use instead of the study's.

        Returns
        -------
        dict[str, str]
            Flag to value, ready to merge into a run's extra arguments.
        """
        sweep_min = (
            self._jv.sim_v_min if self._jv.sim_v_min is not None else self._jv.v_min
        )
        sweep_max = (
            self._jv.sim_v_max if self._jv.sim_v_max is not None else self._jv.v_max
        )
        return {
            "-Vmin": _number(v_min if v_min is not None else sweep_min),
            "-Vmax": _number(v_max if v_max is not None else sweep_max),
            "-Vstep": _number(v_step if v_step is not None else self._jv.v_step),
        }


def _number(value: float) -> str:
    """Format a voltage for the command line without losing precision."""
    return f"{float(value):.10g}"
