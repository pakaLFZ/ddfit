"""Where on the curve each parameter acts.

Three views of one :class:`ddfit.analyse.sensitivity.SensitivityReport`. The
two heatmaps share a layout on purpose — same rows, same voltage axis, same
dashed line at zero bias — because the point of having both is to read one
against the other. A row that is dark under SHAP and pale under Pearson is a
parameter acting non-monotonically; a row pale in both is a parameter the
measurement does not constrain at any bias.
"""

from __future__ import annotations

import numpy as np

from ddfit.figures.style import new_figure


def sensitivity_heatmap(report, signed: bool = False, axes=None):
    """Draw per-voltage parameter influence from the surrogate's SHAP values.

    Parameters
    ----------
    report
        A :class:`ddfit.analyse.sensitivity.SensitivityReport`.
    signed
        Show the direction of the effect on a diverging scale instead of its
        magnitude. Red then means raising the parameter raises the current at
        that bias.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    if signed:
        data = report.shap_signed
        limit = _robust_limit(data)
        style = {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit}
        label = "mean SHAP (red: raises current)"
    else:
        data = report.shap_fraction
        style = {"cmap": "Blues", "vmin": 0.0, "vmax": _robust_limit(data)}
        label = "share of influence at this bias"

    figure, axes = _heatmap(report, data, style, label, axes)
    axes.set_title("what the current responds to, bias by bias", fontsize=11)
    return figure, axes


def pearson_heatmap(report, axes=None):
    """Draw the linear correlation between each parameter and the current.

    The honest companion to the SHAP figure: it assumes a monotone effect and
    nothing else, so where it agrees with SHAP the reading does not depend on
    a fitted surrogate at all.

    Parameters
    ----------
    report
        A :class:`ddfit.analyse.sensitivity.SensitivityReport`.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    figure, axes = _heatmap(
        report,
        report.pearson,
        {"cmap": "RdBu_r", "vmin": -1.0, "vmax": 1.0},
        "Pearson correlation with current",
        axes,
    )
    axes.set_title("linear correlation with the current, bias by bias", fontsize=11)
    return figure, axes


def importance_bar(report, axes=None):
    """Rank parameters by their total influence across the fitted window.

    Parameters
    ----------
    report
        A :class:`ddfit.analyse.sensitivity.SensitivityReport`.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    ranking = report.ranking().iloc[::-1]
    share = ranking["shap"] / max(ranking["shap"].sum(), 1e-30)

    height = max(3.0, 0.34 * len(ranking) + 1.2)
    figure, axes = (new_figure(width=6.5, height=height) if axes is None
                    else (axes.figure, axes))

    positions = np.arange(len(ranking))
    axes.barh(positions, share, color="#1f4e79", alpha=0.9)
    axes.set_yticks(positions)
    axes.set_yticklabels(ranking["parameter"], fontsize=8)
    axes.set_xlabel("share of total influence over the fitted window")
    axes.set_title("which parameters the data can speak about", fontsize=11)
    return figure, axes


def _heatmap(report, data: np.ndarray, style: dict, label: str, axes):
    """Draw one voltage-by-parameter matrix with the shared layout."""
    voltages = report.voltages
    step = float(voltages[1] - voltages[0]) if len(voltages) > 1 else 1.0
    height = max(3.2, 0.34 * len(report.names) + 1.4)
    figure, axes = (new_figure(width=9.0, height=height) if axes is None
                    else (axes.figure, axes))

    image = axes.imshow(
        data.T,
        aspect="auto",
        origin="lower",
        extent=[voltages[0] - step / 2, voltages[-1] + step / 2,
                -0.5, len(report.names) - 0.5],
        interpolation="nearest",
        **style,
    )
    axes.set_yticks(range(len(report.names)))
    axes.set_yticklabels(report.names, fontsize=8)
    axes.set_xlabel("bias voltage [V]")
    axes.axvline(0.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    axes.grid(False)
    figure.colorbar(image, ax=axes, label=label, fraction=0.04, pad=0.02)
    return figure, axes


def _robust_limit(data: np.ndarray) -> float:
    """Colour limit at the 98th percentile, so one outlier cell cannot flatten
    the rest of the map."""
    finite = np.abs(data[np.isfinite(data)])
    limit = float(np.percentile(finite, 98)) if finite.size else 1.0
    return limit if limit > 0 else 1.0
