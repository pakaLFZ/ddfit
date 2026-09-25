"""Current-voltage figures.

The overlay is the figure that settles whether a fit is any good, and when
several basins are in play it is also the figure that makes the problem
visible: several quite different parameter sets drawing the same curve
through the same data points is what non-identifiability looks like.
"""

from __future__ import annotations

import numpy as np

from ddfit.figures.style import EXPERIMENT_STYLE, basin_colour, new_figure, symlog_current


def overlay(
    experiment,
    simulations: list[tuple[str, np.ndarray, np.ndarray]],
    title: str = "",
    log_current: bool = True,
    axes=None,
    window: tuple[float, float] | None = None,
):
    """Plot experimental and simulated JV curves together.

    Parameters
    ----------
    experiment
        Object with ``voltage`` and ``current`` arrays, or a tuple of them.
    simulations
        One ``(label, voltage, current)`` entry per curve to overlay.
    title
        Figure title.
    log_current
        Use a symmetric log current axis, which is usually necessary: reverse
        leakage and forward injection differ by several decades.
    axes
        Draw onto existing axes instead of creating a figure.
    window
        ``(v_min, v_max)`` to show. The solver sweeps wider than the fitted
        window, and drawing the part that was never scored invites the fit to
        be judged where nothing asked it to agree. Pass the study's window to
        show only what was fitted.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    figure = None
    if axes is None:
        figure, axes = new_figure()
    else:
        figure = axes.figure

    exp_v, exp_j = _clip(*_as_arrays(experiment), window)
    axes.plot(exp_v, exp_j, **EXPERIMENT_STYLE)

    all_current = [exp_j]
    for index, (label, voltage, current) in enumerate(simulations):
        voltage, current = _clip(voltage, current, window)
        axes.plot(
            voltage,
            current,
            color=basin_colour(index),
            linewidth=1.6,
            label=label,
            zorder=3,
        )
        all_current.append(current)

    if window is not None:
        axes.set_xlim(float(window[0]), float(window[1]))
    axes.set_xlabel("applied voltage [V]")
    if log_current:
        symlog_current(axes, np.concatenate(all_current))
    else:
        axes.set_ylabel("current density [A/m^2]")
    if title:
        axes.set_title(title)
    axes.legend(frameon=False, fontsize=9)
    return figure, axes


def residuals(
    experiment,
    simulations: list[tuple[str, np.ndarray, np.ndarray]],
    axes=None,
    window: tuple[float, float] | None = None,
):
    """Plot relative differences between simulated and experimental current.

    Where the overlay shows that several parameter sets fit, this shows where
    they differ, which is usually a narrow region of the sweep.

    Parameters
    ----------
    experiment
        Object with ``voltage`` and ``current`` arrays, or a tuple of them.
    simulations
        One ``(label, voltage, current)`` entry per curve.
    axes
        Draw onto existing axes instead of creating a figure.
    window
        ``(v_min, v_max)`` to show, as in :func:`overlay`.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    if axes is None:
        figure, axes = new_figure(height=3.2)
    else:
        figure = axes.figure

    exp_v, exp_j = _clip(*_as_arrays(experiment), window)
    scale = np.maximum(np.abs(exp_j), 0.01 * np.max(np.abs(exp_j)))

    for index, (label, voltage, current) in enumerate(simulations):
        interpolated = np.interp(exp_v, voltage, current)
        axes.plot(
            exp_v,
            (interpolated - exp_j) / scale,
            color=basin_colour(index),
            linewidth=1.4,
            label=label,
        )

    axes.axhline(0.0, color="#111111", linewidth=0.8)
    if window is not None:
        axes.set_xlim(float(window[0]), float(window[1]))
    axes.set_xlabel("applied voltage [V]")
    axes.set_ylabel("relative difference")
    axes.legend(frameon=False, fontsize=9)
    return figure, axes


def convergence(losses: np.ndarray, axes=None):
    """Plot the best loss found against the number of evaluations.

    Parameters
    ----------
    losses
        Loss of each evaluation, in the order they completed.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    if axes is None:
        figure, axes = new_figure(height=3.6)
    else:
        figure = axes.figure

    values = np.asarray(losses, dtype=float)
    usable = np.where(np.isfinite(values), values, np.inf)
    running_best = np.minimum.accumulate(usable)

    evaluations = np.arange(1, len(values) + 1)
    axes.plot(evaluations, running_best, color="#1f4e79", linewidth=1.8, label="best so far")
    finite = np.isfinite(values)
    axes.plot(
        evaluations[finite],
        values[finite],
        ".",
        color="#7f8c8d",
        markersize=2.5,
        alpha=0.5,
        label="each evaluation",
    )

    axes.set_xlabel("evaluations")
    axes.set_ylabel("loss")
    axes.set_yscale("log")
    axes.legend(frameon=False, fontsize=9)
    return figure, axes


def _clip(
    voltage,
    current,
    window: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep only the points inside ``window``; ``None`` keeps everything."""
    voltage = np.asarray(voltage, dtype=float)
    current = np.asarray(current, dtype=float)
    if window is None:
        return voltage, current
    inside = (voltage >= float(window[0])) & (voltage <= float(window[1]))
    return voltage[inside], current[inside]


def _as_arrays(experiment) -> tuple[np.ndarray, np.ndarray]:
    """Accept either a condition object or a pair of arrays."""
    if hasattr(experiment, "voltage"):
        return (
            np.asarray(experiment.voltage, dtype=float),
            np.asarray(experiment.current, dtype=float),
        )
    voltage, current = experiment
    return np.asarray(voltage, dtype=float), np.asarray(current, dtype=float)
