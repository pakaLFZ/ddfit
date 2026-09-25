"""The searched space as a terrain, laid out by neighbour embedding.

:mod:`ddfit.figures.landscape` projects the cache linearly, which distorts
predictably and is the right default. This one lays the same points out with
UMAP instead, which preserves local neighbourhoods and so shows the *shape* of
the good region — whether it is one connected valley, a ridge, or several
pockets — far more legibly than two principal components can.

The price is that the layout is not a projection of anything. UMAP can pull
unrelated regions together and tear one region apart, and nothing in the
picture says which has happened. So this figure is for looking at, not for
concluding from: whether two low-loss pockets are genuinely separate answers
is settled by measuring the loss barrier between them, which is what
:func:`ddfit.study.Study.basins` does.

The embedding is stretched with a signed logarithm about its median, so the
densely packed refinement region spreads out instead of collapsing into a spot.

The background fills the whole frame and is smoothed, so the eye reads a
surface rather than a cloud of dots. Inside the trials' convex hull it is
interpolated linearly; outside it each grid point takes its nearest trial's
loss. A spline would extrapolate an invented basin into an empty corner, and a
smooth basin is read as a result; nearest-trial filling cannot create a
minimum that no trial reached.
"""

from __future__ import annotations

import numpy as np

from ddfit.figures.style import new_figure

GRID = 320
BLUR = 8.0

STRETCH_PERCENTILE = 25
"""Percentile of the distance from the median used as the signed-log scale.
Points closer than this stay roughly linear; farther ones are compressed
logarithmically, which spreads the dense core across the frame."""

UMAP_SETTINGS = {"n_neighbors": 30, "min_dist": 0.1, "metric": "euclidean"}
"""Deliberately not the settings that make the prettiest picture. A larger
``min_dist`` and ``spread`` merges disconnected regions into one smooth blob,
which is exactly the reading this figure must not invite."""


def umap_landscape(
    u: np.ndarray,
    losses: np.ndarray,
    seed: int = 42,
    axes=None,
):
    """Draw the cached trials as a loss terrain, embedded with UMAP.

    Parameters
    ----------
    u
        Normalised coordinates of successful trials, shape ``(n, dim)``.
    losses
        Their losses, shape ``(n,)``.
    seed
        Random seed for the embedding; fixed so the figure is reproducible.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.

    Raises
    ------
    ImportError
        If ``umap-learn`` is not installed; it is in the ``analyse`` extra.
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    losses = np.asarray(losses, dtype=float)
    if len(u) < 10:
        raise ValueError("need at least ten successful trials to embed")

    embedding = _stretch(_embed(u, seed))
    figure, axes = (new_figure(width=8.0, height=6.0) if axes is None
                    else (axes.figure, axes))

    log_loss = np.log10(np.maximum(losses, 1e-12))
    low, high = np.percentile(log_loss, [2, 98])
    levels = np.linspace(low, high, 24)

    grid_x, grid_y, surface = _surface(embedding, log_loss, low, high)
    axes.contourf(grid_x, grid_y, surface, levels=levels, cmap="viridis",
                  extend="both", zorder=1)
    axes.contour(grid_x, grid_y, surface, levels=levels, colors="white",
                 linewidths=0.4, alpha=0.25, zorder=2)

    scatter = axes.scatter(
        embedding[:, 0], embedding[:, 1], c=log_loss, cmap="viridis",
        vmin=low, vmax=high, s=8, linewidths=0, alpha=0.75, zorder=3,
    )

    best = int(np.argmin(losses))
    axes.plot(embedding[best, 0], embedding[best, 1], marker="*", markersize=17,
              color="crimson", markeredgecolor="white", markeredgewidth=0.9,
              linestyle="none", zorder=5, label=f"best (loss {losses[best]:.3g})")

    figure.colorbar(scatter, ax=axes, label="log10 loss (dark is a better fit)")
    axes.set_xlabel("UMAP 1 (signed log)")
    axes.set_ylabel("UMAP 2 (signed log)")
    axes.set_title(f"loss terrain: {len(u)} simulated trials", fontsize=11)
    axes.grid(False)
    axes.legend(frameon=False, fontsize=8, loc="best")
    _add_caveat(axes)
    return figure, axes


def _embed(u: np.ndarray, seed: int) -> np.ndarray:
    """Return the two-dimensional UMAP embedding of the trials."""
    try:
        from umap import UMAP
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            'the UMAP landscape needs umap-learn: pip install "ddfit[analyse]"'
        ) from exc
    return np.asarray(
        UMAP(n_components=2, random_state=seed, **UMAP_SETTINGS).fit_transform(u)
    )


def _stretch(points: np.ndarray) -> np.ndarray:
    """Apply a signed-log stretch about the median to each embedding axis.

    ``asinh(x / scale)`` is linear near the median and logarithmic far from
    it, so the dense core is expanded and distant outliers are pulled in.
    """
    centre = np.median(points, axis=0)
    offset = points - centre
    scale = np.percentile(np.abs(offset), STRETCH_PERCENTILE, axis=0)
    return np.arcsinh(offset / np.where(scale > 0, scale, 1.0))


def _surface(points: np.ndarray, values: np.ndarray, low: float, high: float):
    """Fill a regular grid over the whole frame with the loss and smooth it.

    Linear interpolation inside the convex hull of the trials, nearest trial
    outside it, then a Gaussian blur; clipped to the colour range.
    """
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter

    axes_grids = []
    for column in range(2):
        span = points[:, column].min(), points[:, column].max()
        pad = 0.06 * (span[1] - span[0])
        axes_grids.append(np.linspace(span[0] - pad, span[1] + pad, GRID))
    grid_x, grid_y = np.meshgrid(*axes_grids)

    nearest = griddata(points, values, (grid_x, grid_y), method="nearest")
    linear = griddata(points, values, (grid_x, grid_y), method="linear")
    surface = np.where(np.isnan(linear), nearest, linear)
    surface = gaussian_filter(surface, sigma=BLUR)

    return grid_x, grid_y, np.clip(surface, low, high)


def _add_caveat(axes) -> None:
    """State plainly what a neighbour embedding can and cannot show."""
    axes.text(
        0.5, -0.13,
        "Neighbour embedding: distance here is local similarity, not parameter "
        "distance.\nWhether two low-loss pockets are separate answers is "
        "settled by measuring barriers.",
        transform=axes.transAxes, fontsize=7.5, color="#566573",
        ha="center", va="top",
    )
