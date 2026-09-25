"""Shared plotting conventions.

One place for the decisions that should not be made differently in each
figure: colours that stay distinguishable in greyscale, axis labels that carry
units, and a current axis that can show four decades of reverse-bias leakage
and a forward-bias knee on the same plot.
"""

from __future__ import annotations

import numpy as np

BASIN_COLOURS = (
    "#1f4e79",
    "#c0392b",
    "#2e7d32",
    "#8e44ad",
    "#d68910",
    "#0097a7",
    "#5d4037",
    "#7f8c8d",
)
"""Qualitative palette, ordered so the first few stay distinct in greyscale."""

EXPERIMENT_STYLE = {
    "color": "#111111",
    "marker": "o",
    "markersize": 3.5,
    "linestyle": "none",
    "label": "experiment",
    "zorder": 5,
}

FIGURE_SIZE = (7.0, 4.5)
DPI = 150


def basin_colour(index: int) -> str:
    """Return the colour for one basin.

    Parameters
    ----------
    index
        Basin index.

    Returns
    -------
    str
        Hex colour, cycling when there are more basins than colours.
    """
    return BASIN_COLOURS[index % len(BASIN_COLOURS)]


def new_figure(width: float = FIGURE_SIZE[0], height: float = FIGURE_SIZE[1]):
    """Create a figure and axes with the package defaults.

    Parameters
    ----------
    width, height
        Size in inches.

    Returns
    -------
    tuple
        ``(figure, axes)``.

    Raises
    ------
    ImportError
        If matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plotting needs matplotlib: pip install matplotlib") from exc

    figure, axes = plt.subplots(figsize=(width, height), dpi=DPI)
    axes.grid(True, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    return figure, axes


def symlog_current(axes, values: np.ndarray, unit: str = "A/m^2") -> None:
    """Configure a current-density axis that spans many decades and zero.

    A symmetric log scale is used because the interesting features sit at
    opposite extremes: reverse-bias leakage of order microamps and a forward
    knee of order amps, with a sign change in between.

    The linear threshold is put *below* the smallest current being drawn, so
    the whole curve is rendered on the logarithmic part of the axis. A
    threshold that lands inside the data instead puts a visible corner in a
    perfectly smooth curve, at whatever current the linear region starts —
    which reads as a defect in the fit and is not one. The floor at a
    ten-thousandth of the largest current stops a sweep that passes exactly
    through zero from stretching the axis over meaningless decades.

    Parameters
    ----------
    axes
        Axes to configure.
    values
        Current values, used to pick the linear threshold.
    unit
        Unit shown on the label.
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    magnitudes = np.abs(finite[finite != 0])
    if magnitudes.size:
        threshold = max(float(magnitudes.min()), float(magnitudes.max()) * 1e-4)
    else:
        threshold = 1e-6
    threshold = max(threshold, 1e-12)

    axes.set_yscale("symlog", linthresh=threshold)
    axes.set_ylabel(f"current density [{unit}]")
    if finite.size:
        axes.set_ylim(*_padded_symlog_limits(finite, threshold))


def _padded_symlog_limits(
    values: np.ndarray,
    threshold: float,
    fraction: float = 0.06,
) -> tuple[float, float]:
    """Axis limits that frame ``values`` with an even margin on a symlog axis.

    Matplotlib's autoscaling pads in data units, which on a symlog axis leaves
    a curve that never changes sign squashed into a corner with most of the
    height given to empty space on the other side of zero. Padding in the
    scale's own coordinates instead gives a margin that looks the same at both
    ends.

    Parameters
    ----------
    values
        Finite data being drawn.
    threshold
        Linear threshold of the axis.
    fraction
        Margin as a share of the transformed span.

    Returns
    -------
    tuple[float, float]
    """
    from matplotlib.scale import SymmetricalLogTransform

    transform = SymmetricalLogTransform(base=10, linthresh=threshold, linscale=1.0)
    low, high = float(np.min(values)), float(np.max(values))
    if low == high:
        return low - threshold, high + threshold

    ends = transform.transform(np.array([low, high], dtype=float))
    margin = fraction * (ends[1] - ends[0])
    padded = transform.inverted().transform(
        np.array([ends[0] - margin, ends[1] + margin])
    )
    return float(padded[0]), float(padded[1])


def save(figure, path, tight: bool = True):
    """Write a figure to disk, creating parent directories.

    Parameters
    ----------
    figure
        Figure to save.
    path
        Destination file.
    tight
        Trim surrounding whitespace.

    Returns
    -------
    pathlib.Path
        The written path.
    """
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight" if tight else None)
    return path
