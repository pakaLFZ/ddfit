"""Drive ``simss.exe`` through command-line overrides.

Every parameter SIMsalabim reads — including those inside layer files — can
be set with a ``-flag value`` argument, and every output file can be
redirected. That is the whole reason this package never rewrites a parameter
file to run a simulation: a run is one subprocess in a shared directory,
writing to its own uniquely named outputs.

Three guards matter. A wall-clock timeout stops a non-converging run from
holding a worker forever. Exit code 92 (unrecognised argument) is raised
rather than recorded, because it means a generated flag was wrong and the
parameter it was meant to set silently kept its file value. So is exit code
90 (unreadable parameter file), which means the device files disagree with
the solver's version or are missing something it requires.

Both of those condemn the study rather than the trial, so retrying cannot
help: every subsequent evaluation would fail the same way, and a long search
would end by reporting that nothing fitted. The solver explains itself on
standard output, naming the file or the missing variable, and that
explanation is carried into the exception.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from ddfit.config.schema import SimConfig
from ddfit.simulate.results import (
    EXIT_BAD_PARAM_FILE,
    STATUS_INVALID,
    STATUS_TIMEOUT,
    SimResult,
    classify_exit,
    explain_exit,
    read_scalars,
    read_table,
    solver_message,
)
from ddfit.simulate.workdir import WorkDir

TIMEOUT_MARGIN_S = 15.0
"""Extra seconds allowed on top of the solver's own ``timeout`` parameter."""


class SimssConfigError(RuntimeError):
    """Raised when a run fails for a reason no other trial can survive."""


class SimssInvalidArgument(SimssConfigError):
    """Raised when the solver rejects a generated command-line argument."""


class SimssParameterFileError(SimssConfigError):
    """Raised when the solver refuses to read a device parameter file.

    Almost always a version mismatch after the solver was updated: the files
    still carry the old ``** version:`` stamp. ``ddfit upgrade`` migrates
    them; editing the stamp by hand makes the error go away without making
    the files correct.
    """


class SimssRunner:
    """Runs the solver in one shared, pre-staged working directory.

    Parameters
    ----------
    sim
        Simulation paths and solver settings.
    workdir
        Staged working directory. Prepared on first use if needed.
    """

    def __init__(self, sim: SimConfig, workdir: WorkDir | None = None) -> None:
        self._sim = sim
        self._workdir = workdir or WorkDir(sim)
        self._env = self._build_env()
        self._prepared = False

    @property
    def workdir(self) -> WorkDir:
        """The staged working directory this runner uses."""
        return self._workdir

    def prepare(self) -> None:
        """Stage the working directory. Safe to call repeatedly."""
        if not self._prepared:
            self._workdir.prepare()
            self._prepared = True

    def run(
        self,
        key: str,
        overrides: list[str],
        extra: dict[str, str] | None = None,
        keep_outputs: bool = False,
    ) -> SimResult:
        """Run one simulation.

        Parameters
        ----------
        key
            Content hash identifying this run; used to name output files.
        overrides
            Flat ``["-flag", "value", ...]`` parameter overrides, as produced
            by :meth:`ddfit.space.ParameterSpace.cli_args`.
        extra
            Additional flag-to-value overrides merged on top, for example a
            per-run voltage window or monochromatic source settings.
        keep_outputs
            Leave the output files on disk instead of deleting them after
            parsing. Useful when inspecting a single run.

        Returns
        -------
        SimResult
            Parsed curves on success; a status and message on failure.

        Raises
        ------
        SimssInvalidArgument
            If the solver reports exit code 92.
        SimssParameterFileError
            If the solver reports exit code 90.
        """
        self.prepare()
        outputs = self._workdir.output_args(key)
        args = self._build_args(overrides, outputs, extra)

        started = time.perf_counter()
        exit_code, stderr, stdout = self._invoke(args)
        elapsed = time.perf_counter() - started

        status = classify_exit(exit_code, self._sim.ok_exit_codes)
        if status == STATUS_INVALID:
            raise self._fatal(exit_code, args, stdout)

        result = SimResult(
            key=key,
            status=status,
            exit_code=exit_code,
            wall_s=elapsed,
            args=tuple(args),
            error=self._error_message(status, exit_code, stderr, stdout),
        )
        if status != STATUS_TIMEOUT:
            self._attach_outputs(result, outputs)
        if not keep_outputs:
            self._workdir.cleanup(key)
        return result

    def _build_args(
        self,
        overrides: list[str],
        outputs: dict[str, str],
        extra: dict[str, str] | None,
    ) -> list[str]:
        """Assemble the full argument vector for one invocation."""
        args = [str(self._sim.simss_exe), self._sim.setup_file]
        args.extend(overrides)
        for flag, value in sorted(self._sim.extra_cli.items()):
            args.extend([_as_flag(flag), str(value)])
        for flag, value in sorted((extra or {}).items()):
            args.extend([_as_flag(flag), str(value)])
        for flag, value in sorted(outputs.items()):
            args.extend([flag, value])
        # Let the solver police its own run time as well as the subprocess.
        args.extend(["-timeout", f"{self._sim.timeout_s:.0f}"])
        return args

    def _fatal(
        self,
        exit_code: int | None,
        args: list[str],
        stdout: str,
    ) -> SimssConfigError:
        """Build the exception for an exit code that dooms every other trial."""
        detail = solver_message(stdout).rstrip(". ")
        if exit_code == EXIT_BAD_PARAM_FILE:
            return SimssParameterFileError(
                f"simss will not read a parameter file (exit 90): "
                f"{detail or 'no explanation given'}. The device files in "
                f"{self._sim.data_dir} do not match this solver build; run "
                f"'ddfit upgrade' to migrate them."
            )
        return SimssInvalidArgument(
            f"simss rejected an argument (exit 92)"
            f"{': ' + detail if detail else ''}. Run 'ddfit doctor' to see "
            f"which parameter names this build does not accept. "
            f"Arguments were: {' '.join(args)}"
        )

    def _invoke(self, args: list[str]) -> tuple[int | None, str, str]:
        """Run the subprocess, returning its exit code, stderr and stdout.

        Standard output is kept because SIMsalabim reports its errors there,
        not on standard error.
        """
        try:
            completed = subprocess.run(
                args,
                cwd=str(self._workdir.root),
                env=self._env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self._sim.timeout_s + TIMEOUT_MARGIN_S,
            )
        except subprocess.TimeoutExpired:
            margin = self._sim.timeout_s + TIMEOUT_MARGIN_S
            return None, f"killed after {margin:.0f} s", ""
        except OSError as exc:
            return -1, str(exc), ""
        return completed.returncode, (completed.stderr or "").strip(), completed.stdout or ""

    def _attach_outputs(self, result: SimResult, outputs: dict[str, str]) -> None:
        """Parse the JV table and solar-cell parameters into the result."""
        root = self._workdir.root
        result.curves = read_table(root / outputs["-JVFile"])
        result.scalars = read_scalars(root / outputs["-scParsFile"])
        if result.status == "ok" and not result.curves:
            result.status = "failed"
            result.error = result.error or "solver produced no JV rows"

    def _build_env(self) -> dict[str, str]:
        """Copy the environment with the solver directory on PATH.

        Windows does not search the working directory for an executable's own
        dependencies, so the solver must be able to find itself on PATH.
        """
        env = os.environ.copy()
        env["PATH"] = str(Path(self._sim.simss_dir)) + os.pathsep + env.get("PATH", "")
        return env

    @staticmethod
    def _error_message(
        status: str,
        exit_code: int | None,
        stderr: str,
        stdout: str = "",
    ) -> str | None:
        """Compose a short explanation for a non-ok status.

        The solver's own message is preferred where there is one: "Thickness L
        should be positive" says more than "invalid physics or input values".
        """
        if status == "ok":
            return None
        if status == STATUS_TIMEOUT:
            return stderr or "timed out"
        explanation = explain_exit(exit_code)
        detail = solver_message(stdout) or stderr
        return f"{explanation} ({detail})" if detail else explanation


def _as_flag(name: str) -> str:
    """Return ``name`` in ``-flag`` form, accepting it either way."""
    return name if name.startswith("-") else f"-{name}"
