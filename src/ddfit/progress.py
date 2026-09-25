"""Reporting progress during a search, and combining phase totals.

Separated from the study facade because it is presentation, not logic: how a
run is displayed should be changeable without touching what a run does.
"""

from __future__ import annotations

import sys

import numpy as np

from ddfit.optimise import SearchProgress

SEEDING_KEYS = ("seed_strategy", "seed_local_fraction", "seed_spread")


def _make_bar(budget: int):
    """Create a progress bar, or None when one would not be wanted.

    ``tqdm.auto`` picks the right front end for where it is running: a widget
    in a notebook, a terminal bar otherwise. ``disable=None`` is what makes
    this safe to leave on unconditionally — tqdm switches itself off when
    output is not a terminal, so a run redirected to a log file produces no
    control characters at all.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover - tqdm is a declared dependency
        return None
    return tqdm(
        total=budget,
        disable=None,
        unit="sim",
        dynamic_ncols=True,
        leave=False,
        bar_format="  {l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}",
    )


class SearchReporter:
    """Reports search progress, cumulatively across phases.

    Shows a progress bar with an estimated finish time when attached to a
    terminal or a notebook, and falls back to an occasional plain line
    otherwise, so a run logged to a file stays readable. The estimate is the
    point of it: solver runs on this problem range from about one second to
    fifteen, so how long a budget will take is not something a reader can
    work out from the count alone.

    Parameters
    ----------
    budget
        Total evaluations planned across all phases.
    """

    LOG_EVERY = 25

    def __init__(self, budget: int) -> None:
        self._budget = budget
        self._offset = 0
        self._seen = 0
        self._best = float("inf")
        self._tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._bar = _make_bar(budget)

    def update(self, progress: SearchProgress, record) -> None:
        """Refresh the progress display.

        Parameters
        ----------
        progress
            Running totals for the current phase.
        record
            The trial that just completed.
        """
        self._seen += 1
        if np.isfinite(progress.best_loss):
            self._best = min(self._best, progress.best_loss)

        done = self._offset + progress.total
        best = "none" if not np.isfinite(self._best) else f"{self._best:.5g}"

        if self._bar is not None and not self._bar.disable:
            self._bar.n = min(done, self._budget)
            self._bar.set_postfix_str(
                f"best {best}, failed {progress.failed}, cached {progress.cached}",
                refresh=False,
            )
            self._bar.refresh()
            return

        line = (
            f"  {done:>6}/{self._budget}  best {best:<12}"
            f"  failed {progress.failed:<6}  cached {progress.cached:<6}"
        )
        if self._tty:
            print(f"\r{line}", end="", flush=True)
        elif self._seen % self.LOG_EVERY == 0 or done >= self._budget:
            print(line, flush=True)

    def phase_done(self, label: str) -> None:
        """Roll the counter forward when one phase ends.

        Parameters
        ----------
        label
            Name of the phase that finished.
        """
        self._offset += self._seen
        self._seen = 0
        if self._bar is not None and not self._bar.disable:
            self._bar.write(f"  {label} complete")
        elif self._tty:
            print(f"\r{'':<80}\r  {label} complete", flush=True)

    def finish(self, progress: SearchProgress) -> None:
        """Close the display and print the summary.

        Parameters
        ----------
        progress
            Combined totals for the whole run.
        """
        self.close()
        print(f"  {progress.summary()}", flush=True)

    def close(self) -> None:
        """Tear down the progress bar. Safe to call more than once.

        Called by :meth:`finish` and again when a run is interrupted, since a
        bar left open writes over whatever is printed next.
        """
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        elif self._tty:
            print(f"\r{'':<80}\r", end="")


def search_settings(settings: dict) -> dict:
    """Strip seeding options before handing settings to a search backend.

    Parameters
    ----------
    settings
        The study's ``optimise.settings`` table.

    Returns
    -------
    dict
        The same settings without the keys that configure seeding.
    """
    return {k: v for k, v in settings.items() if k not in SEEDING_KEYS}


def merge_progress(first: SearchProgress, second: SearchProgress) -> SearchProgress:
    """Combine the totals of two consecutive search phases.

    Parameters
    ----------
    first, second
        Phase results, in order.

    Returns
    -------
    SearchProgress
        Summed counts, the better of the two bests, and merged failure
        reasons.
    """
    best_loss, best_u = first.best_loss, first.best_u
    if second.best_loss < best_loss:
        best_loss, best_u = second.best_loss, second.best_u

    reasons = dict(first.failure_reasons)
    for reason, count in second.failure_reasons.items():
        reasons[reason] = reasons.get(reason, 0) + count

    return SearchProgress(
        evaluated=first.evaluated + second.evaluated,
        cached=first.cached + second.cached,
        failed=first.failed + second.failed,
        best_loss=best_loss,
        best_u=best_u,
        solver_seconds=first.solver_seconds + second.solver_seconds,
        interrupted=first.interrupted or second.interrupted,
        history=first.history + second.history,
        failure_reasons=reasons,
    )
