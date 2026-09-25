"""Pre-flight checks.

A fitting run can occupy a machine for hours, so the failures worth catching
are the ones that would otherwise surface an hour in: a mistyped layer name,
an experimental file that does not overlap the voltage window, a parameter
name this solver build no longer accepts. Each check reports what is wrong and
what to do about it, rather than only that something is.

The checks themselves live in :mod:`ddfit.checks`; this module decides which
to run and how to present them.
"""

from __future__ import annotations

from dataclasses import dataclass

from ddfit.checks import (
    FAIL,
    OK,
    WARN,
    Check,
    check_data_dir,
    check_experiment,
    check_layers,
    check_loss_coverage,
    check_parameter_names,
    check_parameters,
    check_run,
    check_solver,
    check_versions,
)
from ddfit.config.schema import StudyConfig

__all__ = ["OK", "WARN", "FAIL", "Check", "Report", "run_checks"]


@dataclass
class Report:
    """The result of running every check."""

    checks: list[Check]
    seconds_per_run: float | None = None

    @property
    def ok(self) -> bool:
        """True when nothing failed."""
        return not any(check.level == FAIL for check in self.checks)

    @property
    def problems(self) -> list[Check]:
        """The checks that failed, in the order they were run."""
        return [check for check in self.checks if check.level == FAIL]

    def estimate(self, budget: int, n_parallel: int) -> str:
        """Lower bound on how long a search of a given size will take.

        Deliberately phrased as a floor. The one timed run behind it is the
        study's default parameters, which are a converged, well-behaved point
        and therefore among the fastest the solver will ever produce. A search
        spends much of its budget in regions that converge slowly or run to
        the timeout, so the true wall time is commonly several times this.
        Reporting it as an estimate rather than a floor invites the run to be
        left unattended for a tenth of the time it needs.

        Parameters
        ----------
        budget
            Number of evaluations planned.
        n_parallel
            Worker processes.

        Returns
        -------
        str
            A human-readable lower bound, or a note that timing is unknown.
        """
        if not self.seconds_per_run:
            return "unknown (no successful timing run)"
        hours = budget * self.seconds_per_run / max(n_parallel, 1) / 3600.0
        if hours < 1:
            amount = f"{hours * 60:.0f} minutes"
        else:
            amount = f"{hours:.1f} hours"
        return (
            f"at least {amount} (timed at the defaults, which converge "
            f"faster than most trials)"
        )

    def render(self) -> str:
        """Format the report for a terminal.

        Returns
        -------
        str
        """
        width = max(len(check.name) for check in self.checks) if self.checks else 10
        lines = []
        for check in self.checks:
            marker = {OK: "  ", WARN: " !", FAIL: " X"}[check.level]
            lines.append(f"{marker} {check.name:<{width}}  {check.message}")
            if check.advice:
                lines.append(f"{'':>{width + 5}}-> {check.advice}")
        return "\n".join(lines)

    def to_frame(self):
        """Return the checks as a table, for a notebook.

        Returns
        -------
        pandas.DataFrame
            Columns ``check``, ``level``, ``message`` and ``advice``.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "check": [c.name for c in self.checks],
                "level": [c.level for c in self.checks],
                "message": [c.message for c in self.checks],
                "advice": [c.advice for c in self.checks],
            }
        )

    def _repr_html_(self) -> str:
        """Render the report as a table in a notebook."""
        try:
            rows = "".join(
                f"<tr><td style='padding:2px 10px'>{_marker(c.level)}</td>"
                f"<td style='padding:2px 10px'><b>{c.name}</b></td>"
                f"<td style='padding:2px 10px'>{c.message}"
                + (
                    f"<br><span style='opacity:.65'>{c.advice}</span>"
                    if c.advice
                    else ""
                )
                + "</td></tr>"
                for c in self.checks
            )
            return f"<table style='border-collapse:collapse'>{rows}</table>"
        except Exception:
            return f"<pre>{self.render()}</pre>"


def _marker(level: str) -> str:
    """A short word standing in for a status, readable on any terminal."""
    return {OK: "ok", WARN: "warn", FAIL: "FAIL"}.get(level, level)


def run_checks(config: StudyConfig, simulate: bool = True) -> Report:
    """Check that a study is ready to run.

    The order matters: what the solver is, then whether its files agree with
    it, then whether the study's parameter names exist in those files, and
    only then anything that costs a simulation. Each answer makes the next
    question meaningful.

    Parameters
    ----------
    config
        Loaded study configuration.
    simulate
        Also run one real simulation at the default parameters, which is the
        only way to confirm the whole path works end to end.

    Returns
    -------
    Report
    """
    checks: list[Check] = [check_solver(config)]

    version_check = check_versions(config)
    if version_check is not None:
        checks.append(version_check)

    checks.append(check_data_dir(config))

    space, layer_check = check_layers(config)
    checks.append(layer_check)
    checks.append(check_parameter_names(config))

    checks.extend(check_parameters(config))
    conditions_check, conditions = check_experiment(config)
    checks.append(conditions_check)
    checks.extend(check_loss_coverage(config, conditions))

    seconds = None
    if simulate and space is not None and layer_check.level != FAIL:
        run_check, seconds = check_run(config, space, conditions)
        checks.append(run_check)

    return Report(checks=checks, seconds_per_run=seconds)
