"""Is the degeneracy real, or did the loss weights create it?

The objective is a weighted sum of about eight terms, so two parameter
regions can end up with the same total in two quite different ways. Either
they fit the data equally well in the same way — the same errors, in the same
places — or one fits the reverse bias better while the other fits the curve
shape better, and the weights happen to balance the trade.

Those two cases call for different write-ups. The first is a genuine
non-identifiability: no reweighting will separate them, and both must be
reported as answers. The second is a choice the weights made on the analyst's
behalf, and the honest presentation is the trade-off itself.

The test is to compare the basins' term profiles. Near-identical profiles
mean the degeneracy is structural. Clearly different profiles mean the
weighting is what made the totals equal, and the regions sit at different
points of a trade-off front.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

STRUCTURAL_THRESHOLD = 0.10
"""Profile distance below which two basins count as fitting in the same way.

A cosine distance of 0.1 between normalised term vectors is a roughly 25
degree angle: noticeably more than run-to-run scatter, comfortably less than
a genuine trade-off between terms.
"""


@dataclass
class TermDiagnosis:
    """Whether the basins differ in how they fit, or only in where they sit."""

    verdict: str
    profiles: pd.DataFrame
    distances: pd.DataFrame
    max_distance: float
    dominant_terms: dict[int, str] = field(default_factory=dict)

    @property
    def structural(self) -> bool:
        """True when the basins fit the data in the same way."""
        return self.verdict == "structural"

    def describe(self) -> str:
        """Explain the verdict and what to do about it.

        Returns
        -------
        str
        """
        lines = [f"term-profile distance between basins: {self.max_distance:.3f}"]
        if self.verdict == "structural":
            lines += [
                "verdict: structural degeneracy.",
                "The basins fit the data in the same way, so no change to the loss",
                "weights will separate them. Report them as alternative answers and",
                "look to the sloppy directions for why the data cannot choose.",
            ]
        elif self.verdict == "weight-induced":
            lines += [
                "verdict: the weighting made these totals equal.",
                "The basins fit different features of the curve, and the weights",
                "balance the trade. Report the trade-off rather than a single best",
                "fit, or add a measurement that constrains the disputed feature.",
            ]
        else:
            lines.append("verdict: not enough basins to compare.")

        for index, term in sorted(self.dominant_terms.items()):
            lines.append(f"  basin {index}: loss dominated by {term}")
        return "\n".join(lines)


def profile_basins(report, terms: pd.DataFrame) -> pd.DataFrame:
    """Average each basin's loss-term breakdown.

    Parameters
    ----------
    report
        A :class:`ddfit.analyse.basins.BasinReport`.
    terms
        Per-trial term values, indexed by trial key, from
        :func:`ddfit.store.queries.terms_frame`.

    Returns
    -------
    pandas.DataFrame
        One row per basin, one column per term. Empty when no term data is
        available for the basins' members.
    """
    if terms.empty or not report.basins:
        return pd.DataFrame()

    rows = {}
    for basin in report.basins:
        members = [key for key in basin.members if key in terms.index]
        if members:
            rows[basin.index] = terms.loc[members].mean()
    return pd.DataFrame.from_dict(rows, orient="index")


def diagnose(report, terms: pd.DataFrame, weights: dict | None = None) -> TermDiagnosis:
    """Decide whether the basins' equal losses are structural or weight-induced.

    Parameters
    ----------
    report
        A :class:`ddfit.analyse.basins.BasinReport`.
    terms
        Per-trial term values from :func:`ddfit.store.queries.terms_frame`.
    weights
        Term weights, used to name each basin's dominant term.

    Returns
    -------
    TermDiagnosis
    """
    profiles = profile_basins(report, terms)
    if len(profiles) < 2:
        return TermDiagnosis("undetermined", profiles, pd.DataFrame(), 0.0)

    matrix = profiles.to_numpy(dtype=float)
    distances = _cosine_distances(matrix)
    frame = pd.DataFrame(distances, index=profiles.index, columns=profiles.index)

    upper = distances[np.triu_indices(len(distances), k=1)]
    worst = float(np.max(upper)) if upper.size else 0.0
    verdict = "structural" if worst < STRUCTURAL_THRESHOLD else "weight-induced"

    return TermDiagnosis(
        verdict=verdict,
        profiles=profiles,
        distances=frame,
        max_distance=worst,
        dominant_terms=_dominant(profiles, weights),
    )


def trade_off_front(
    terms: pd.DataFrame,
    groups: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Find the trials that are not beaten on every loss term at once.

    Reported over two or three aggregated groups rather than all eight terms.
    On eight objectives almost every trial is non-dominated, so the front
    stops meaning anything.

    Parameters
    ----------
    terms
        Per-trial term values, indexed by trial key.
    groups
        Named groups of terms to aggregate. Defaults to splitting the JV
        terms into how well the curve is matched and how well it is covered.

    Returns
    -------
    pandas.DataFrame
        The non-dominated trials, with one column per group.
    """
    if terms.empty:
        return pd.DataFrame()

    groups = groups or DEFAULT_GROUPS
    aggregated = pd.DataFrame(
        {
            name: terms[[c for c in members if c in terms.columns]].sum(axis=1)
            for name, members in groups.items()
            if any(c in terms.columns for c in members)
        }
    )
    if aggregated.empty:
        return pd.DataFrame()

    values = aggregated.to_numpy(dtype=float)
    keep = np.ones(len(values), dtype=bool)
    for index, row in enumerate(values):
        if not keep[index]:
            continue
        dominated = np.all(values <= row, axis=1) & np.any(values < row, axis=1)
        keep[dominated] = False
    return aggregated[keep].sort_values(list(aggregated.columns))


DEFAULT_GROUPS = {
    "curve_shape": [
        "reverse_curve_fit",
        "forward_curve_fit",
        "gradient_shape",
    ],
    "magnitude": [
        "reverse_current_too_small",
        "reverse_current_too_large",
        "anchor_point_fit",
    ],
    "coverage": ["reverse_coverage", "forward_coverage"],
}
"""Aggregation of the JV loss terms into three comparable concerns."""


def _cosine_distances(matrix: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance between rows, each normalised to unit sum."""
    totals = np.sum(np.abs(matrix), axis=1, keepdims=True)
    normalised = matrix / np.where(totals > 0, totals, 1.0)

    norms = np.linalg.norm(normalised, axis=1, keepdims=True)
    unit = normalised / np.where(norms > 0, norms, 1.0)
    similarity = np.clip(unit @ unit.T, -1.0, 1.0)
    return 1.0 - similarity


def _dominant(profiles: pd.DataFrame, weights: dict | None) -> dict[int, str]:
    """Name the term contributing most to each basin's loss."""
    if profiles.empty:
        return {}
    weighted = profiles.copy()
    if weights:
        for column in weighted.columns:
            weighted[column] = weighted[column] * float(weights.get(column, 0.0))
    return {int(index): str(row.idxmax()) for index, row in weighted.iterrows()}
