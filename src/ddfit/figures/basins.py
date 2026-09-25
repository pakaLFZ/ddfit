"""Figures for the degeneracy analysis.

Three views, answering three different questions.

``parameter_ranges`` answers the one that matters most: for this JV data,
which combinations of parameters fit? Each basin gets a row per parameter
showing its range, so two basins that disagree about mobility but agree about
work function are immediately legible.

``barrier_profile`` shows the evidence that two basins really are separate —
the measured loss along the line between them.

``landscape`` projects the near-optimal trials to two dimensions. It is drawn
last and deliberately labelled as illustration only: a projection can merge
or split regions that the barrier measurement has already settled, so it
displays conclusions rather than producing them.
"""

from __future__ import annotations

import numpy as np

from ddfit.figures.style import basin_colour, new_figure


def parameter_ranges(report, parameters: list[str] | None = None, axes=None):
    """Show each basin's range for every parameter, on a shared log scale.

    Parameters
    ----------
    report
        A :class:`ddfit.analyse.basins.BasinReport`.
    parameters
        Which parameters to show. Defaults to all, ordered as in the report.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    if not report.basins:
        raise ValueError("the report contains no basins to plot")

    names = parameters or [
        name for name in sorted(report.basins[0].physical) if not report.is_fixed(name)
    ]
    if not names:
        raise ValueError("every parameter was held constant; nothing was fitted")
    height = max(3.0, 0.42 * len(names) + 1.2)
    if axes is None:
        figure, axes = new_figure(height=height)
    else:
        figure = axes.figure

    count = max(len(report.basins), 1)
    spacing = 0.62 / count
    for row, name in enumerate(names):
        # The full searched range, drawn behind, so the reader sees both where
        # a basin sits and how much of the range the data has ruled out. It
        # also separates the rows, which otherwise run together.
        axes.plot(
            [0.0, 1.0], [row, row], color="#eceff1", linewidth=13,
            solid_capstyle="butt", zorder=0,
            label="searched range" if row == 0 else None,
        )
        for index, basin in enumerate(report.basins):
            lo, hi = basin.extent.get(name, (np.nan, np.nan))
            value = basin.physical.get(name, np.nan)
            offset = row + (index - (count - 1) / 2) * spacing
            span = _normalise(name, (lo, hi), report)
            centre = _normalise(name, (value, value), report)[0]
            axes.plot(
                span, [offset, offset],
                color=basin_colour(index), linewidth=3.4, solid_capstyle="butt",
                zorder=3, label=f"basin {basin.index}" if row == 0 else None,
            )
            axes.plot([centre], [offset], "o", color="white", markersize=4.5, zorder=4)
            axes.plot([centre], [offset], "o", color=basin_colour(index),
                      markersize=2.5, zorder=5)

    axes.set_yticks(range(len(names)))
    axes.set_yticklabels([_label(name, report) for name in names], fontsize=8)
    axes.set_xlabel(
        "position within the searched range "
        "(bar: 5th to 95th percentile, dot: best fit)"
    )
    axes.set_xlim(-0.02, 1.02)
    axes.set_ylim(len(names) - 0.5, -0.5)
    axes.grid(False, axis="y")
    # Above the axes, because any in-plot corner overlaps a parameter row.
    axes.legend(
        frameon=False, fontsize=8, ncol=min(count + 1, 5),
        loc="lower center", bbox_to_anchor=(0.5, 1.02),
    )
    title = "parameter combinations that fit the data"
    if report.fixed:
        # Stated on the figure itself, because a reader who sees only the
        # image would otherwise take these ranges for an unconstrained result.
        held = ", ".join(sorted(n.rsplit(".", 1)[-1] for n in report.fixed))
        title += f"\nheld constant: {held}"
    axes.set_title(title, pad=28, fontsize=10)
    return figure, axes


def barrier_profile(report, pair: tuple[int, int] | None = None, axes=None):
    """Plot the measured loss along the line between two basins.

    Parameters
    ----------
    report
        A :class:`ddfit.analyse.basins.BasinReport`.
    pair
        Which proposal pair to draw. Defaults to the first tested pair.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    if not report.barriers:
        raise ValueError("no barriers were measured; run basins() with confirmation on")

    selected = report.barriers[0]
    if pair is not None:
        for entry in report.barriers:
            if (entry[0], entry[1]) == pair:
                selected = entry
                break

    a, b, barrier = selected
    if axes is None:
        figure, axes = new_figure(height=3.4)
    else:
        figure = axes.figure

    losses = np.asarray(barrier.losses, dtype=float)
    position = np.linspace(0.0, 1.0, len(losses))
    finite = np.isfinite(losses)

    axes.plot(position[finite], losses[finite], "o-", color="#1f4e79", linewidth=1.6)
    if not finite.all():
        for x in position[~finite]:
            axes.axvline(x, color="#c0392b", linestyle=":", linewidth=1.2)
        axes.plot([], [], ":", color="#c0392b", label="no valid simulation")

    axes.axhline(
        barrier.threshold, color="#c0392b", linestyle="--", linewidth=1.0,
        label=f"threshold {barrier.threshold:.3g}",
    )
    axes.set_xlabel(f"position from basin {a} to basin {b}")
    axes.set_ylabel("loss")
    axes.set_title(barrier.describe(), fontsize=9)
    axes.legend(frameon=False, fontsize=9)
    return figure, axes


def landscape(u: np.ndarray, losses: np.ndarray, labels=None, axes=None):
    """Project near-optimal trials to two dimensions, coloured by basin.

    Illustration only. The projection is a linear one (principal components)
    rather than a neighbour-embedding, because a neighbour-embedding can
    place unrelated regions next to each other and invites exactly the
    misreading this package exists to avoid. Whether regions are separate has
    already been decided by measuring barriers.

    Parameters
    ----------
    u
        Normalised coordinates of the near-optimal trials.
    losses
        Their losses, used for shading when no labels are given.
    labels
        Basin index per trial; -1 marks unassigned points.
    axes
        Draw onto existing axes instead of creating a figure.

    Returns
    -------
    tuple
        ``(figure, axes)``.
    """
    if axes is None:
        figure, axes = new_figure()
    else:
        figure = axes.figure

    u = np.atleast_2d(np.asarray(u, dtype=float))
    centred = u - u.mean(axis=0)
    _, _, components = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ components[:2].T

    if labels is None:
        scatter = axes.scatter(
            projected[:, 0], projected[:, 1],
            c=np.asarray(losses, dtype=float), s=14, cmap="viridis_r",
        )
        figure.colorbar(scatter, ax=axes, label="loss")
    else:
        labels = np.asarray(labels)
        for index in sorted(set(labels.tolist())):
            mask = labels == index
            axes.scatter(
                projected[mask, 0], projected[mask, 1],
                s=16,
                color="#bdc3c7" if index < 0 else basin_colour(int(index)),
                label="unassigned" if index < 0 else f"basin {index}",
            )
        axes.legend(frameon=False, fontsize=9)

    axes.set_xlabel("first principal component of parameter space")
    axes.set_ylabel("second principal component")
    axes.set_title("near-optimal trials (projection, for illustration)", fontsize=10)
    return figure, axes


def _normalise(name: str, span: tuple[float, float], report) -> list[float]:
    """Map a physical span onto 0 to 1 across the range that was searched.

    Normalising against the searched bounds rather than against the basins'
    own spread is what makes the figure readable. Scaled to the basins, every
    extent collapses to a sliver at one end or the other and the picture says
    nothing; scaled to the search, each basin's width shows how much of the
    range the data actually rules out.
    """
    low, high = report.bounds.get(name, (np.nan, np.nan))
    if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
        return [0.5, 0.5]

    use_log = low > 0 and high / low > 100
    if use_log:
        low, high = np.log10(low), np.log10(high)
        span = tuple(np.log10(v) if v > 0 else low for v in span)
    return [float(np.clip((v - low) / (high - low), 0.0, 1.0)) for v in span]


def _label(name: str, report) -> str:
    """Axis label for a parameter, with its unit and whether it was fitted.

    The unit comes from the report's own lookup rather than a plain
    dictionary access, so a derived parameter such as ``BHJ.mu_p`` still
    finds the unit recorded against the bare name ``mu_p``.
    """
    unit = report._unit(name)
    label = name if not unit else f"{name} [{unit}]"
    return f"{label} (fixed)" if report.is_fixed(name) else label
