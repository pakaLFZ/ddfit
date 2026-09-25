"""One picture of everything in the cache, and where the answers are.

This is the overview figure: every trial ever simulated for a study, projected
to two dimensions, shaded by loss, with the near-optimal region outlined and
any confirmed basins marked.

It is drawn with a linear projection — principal components — rather than a
neighbour embedding such as t-SNE or UMAP. Those place points by local
similarity, which is exactly what makes them misleading here: they can pull
unrelated regions together or tear one region apart, and a reader cannot tell
which has happened. The project's earlier UMAP landscape was even tuned with
``min_dist=0.4, spread=1.5`` and a comment saying the settings "merge
disconnected regions", which is the opposite of what this figure is for.

A linear projection distorts too, but predictably: it can overlap regions, and
never separates ones that are truly together. So overlapping blobs here are
not evidence of separate answers, and the figure never claims they are. That
question is settled by measuring barriers; this figure only displays the
answer.
"""

from __future__ import annotations

import numpy as np

from ddfit.figures.style import basin_colour, new_figure

FAILED_STYLE = {"marker": "x", "s": 9, "color": "#d5d8dc", "linewidths": 0.6}


def cache_landscape(
    u: np.ndarray,
    losses: np.ndarray,
    threshold: float | None = None,
    report=None,
    failed: np.ndarray | None = None,
    axes=None,
):
    """Plot every cached trial, shaded by loss, with the good region marked.

    Parameters
    ----------
    u
        Normalised coordinates of successful trials, shape ``(n, dim)``.
    losses
        Their losses, shape ``(n,)``.
    threshold
        Loss defining the near-optimal region. Points at or below it are
        outlined so the region is visible against the rest.
    report
        Optional :class:`ddfit.analyse.basins.BasinReport`. When given, each
        confirmed basin's representative is marked and labelled.
    failed
        Normalised coordinates of trials the solver could not evaluate. Drawn
        faintly: they map where the model is invalid, which bounds the search
        as surely as the loss does.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    losses = np.asarray(losses, dtype=float)
    if len(u) < 3:
        raise ValueError("need at least three successful trials to draw a landscape")

    if axes is None:
        figure, axes = new_figure(width=7.5, height=5.5)
    else:
        figure = axes.figure

    basis, centre = _projection(u)
    projected = (u - centre) @ basis

    if failed is not None and len(failed):
        axes.scatter(*(((np.atleast_2d(failed) - centre) @ basis).T), **FAILED_STYLE,
                     label="invalid physics", zorder=1)

    order = np.argsort(-losses)
    scatter = axes.scatter(
        projected[order, 0],
        projected[order, 1],
        c=np.log10(np.maximum(losses[order], 1e-12)),
        s=18,
        cmap="viridis_r",
        alpha=0.85,
        linewidths=0,
        zorder=2,
    )
    figure.colorbar(scatter, ax=axes, label="log10 loss")

    if threshold is not None:
        good = losses <= threshold
        if good.any():
            axes.scatter(
                projected[good, 0],
                projected[good, 1],
                s=46,
                facecolors="none",
                edgecolors="#c0392b",
                linewidths=1.0,
                label=f"loss <= {threshold:.3g}",
                zorder=3,
            )

    if report is not None:
        _mark_basins(axes, report, basis, centre)

    axes.set_xlabel("first principal component of parameter space")
    axes.set_ylabel("second principal component")
    axes.set_title(
        f"cache landscape: {len(u)} simulated trials", fontsize=11
    )
    axes.legend(frameon=False, fontsize=8, loc="best")
    _add_caveat(axes)
    return figure, axes


def region_extent(
    u: np.ndarray,
    losses: np.ndarray,
    threshold: float,
    names: tuple[str, ...],
    axes=None,
):
    """Show how wide the near-optimal region is in each parameter.

    A companion to the landscape that avoids projection entirely. Each
    parameter gets the full range searched and, within it, the range spanned
    by trials that fit. A parameter whose good region fills its whole bar is
    one the data does not constrain.

    Parameters
    ----------
    u
        Normalised coordinates of successful trials.
    losses
        Their losses.
    threshold
        Loss defining the near-optimal region.
    names
        Parameter names, in the order of the columns of ``u``.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    good = np.asarray(losses, dtype=float) <= threshold
    if not good.any():
        raise ValueError(f"no trials at or below the threshold {threshold:.4g}")

    height = max(3.0, 0.38 * len(names) + 1.0)
    if axes is None:
        figure, axes = new_figure(height=height)
    else:
        figure = axes.figure

    subset = u[good]
    for row, name in enumerate(names):
        axes.plot([0, 1], [row, row], color="#ecf0f1", linewidth=7,
                  solid_capstyle="butt", zorder=1)
        low, high = np.percentile(subset[:, row], [5, 95])
        axes.plot([low, high], [row, row], color="#1f4e79", linewidth=7,
                  solid_capstyle="butt", zorder=2,
                  label="fits the data" if row == 0 else None)
        best = subset[np.argmin(np.asarray(losses)[good]), row]
        axes.plot([best], [row], "o", color="#c0392b", markersize=5, zorder=3,
                  label="best fit" if row == 0 else None)

    axes.set_yticks(range(len(names)))
    axes.set_yticklabels(names, fontsize=8)
    axes.set_xlabel("position within the searched range")
    axes.set_xlim(-0.02, 1.02)
    axes.invert_yaxis()
    axes.legend(frameon=False, fontsize=9, loc="lower right")
    axes.set_title("how much of each range still fits", fontsize=11)
    return figure, axes


def _projection(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the two-component linear projection basis and the centre."""
    centre = u.mean(axis=0)
    _, _, components = np.linalg.svd(u - centre, full_matrices=False)
    return components[:2].T, centre


def _mark_basins(axes, report, basis: np.ndarray, centre: np.ndarray) -> None:
    """Mark each confirmed basin's representative on the projection."""
    for basin in report.basins:
        point = (np.asarray(basin.representative, dtype=float) - centre) @ basis
        axes.plot(
            point[0], point[1], marker="*", markersize=16,
            color=basin_colour(basin.index), markeredgecolor="white",
            markeredgewidth=0.8, linestyle="none", zorder=6,
            label=f"basin {basin.index} (loss {basin.loss_min:.3g})",
        )


def _add_caveat(axes) -> None:
    """State plainly what the projection can and cannot show."""
    axes.text(
        0.5, -0.16,
        "Linear projection: regions that overlap here are not necessarily "
        "one region.\nSeparateness is decided by measuring loss barriers, "
        "not by this figure.",
        transform=axes.transAxes, fontsize=7.5, color="#566573",
        ha="center", va="top",
    )
