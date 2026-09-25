"""Sloppy directions: which parameter combinations the data does not pin down.

Degeneracy in a drift-diffusion fit is usually not a matter of isolated
basins. Far more often the loss is nearly flat along some direction in
parameter space, so a whole continuum of parameter sets fits equally well —
only the product of electron mobility and mobility ratio is constrained, say,
while each factor separately is not. This is the sloppy-model picture
(Gutenkunst and Sethna, 2007): the eigenvalues of the loss curvature span
many decades, and the directions belonging to the smallest ones are the
unconstrained combinations.

Finding them needs the local curvature. Rather than spend simulations on
finite differences, which would cost order ``dim^2`` runs per basin, this
fits a quadratic surface to the trials already stored inside the basin. The
data is there; it only has to be used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SloppyDirection:
    """One eigendirection of the local loss curvature.

    Attributes
    ----------
    rank
        Position when ordered from flattest to stiffest.
    eigenvalue
        Curvature along this direction. Small means unconstrained.
    loadings
        Contribution of each parameter, keyed by name, normalised so the
        squares sum to one.
    stiffness_ratio
        Curvature relative to the stiffest direction. A value of 1e-4 means
        this combination is ten thousand times less constrained.
    """

    rank: int
    eigenvalue: float
    loadings: dict[str, float]
    stiffness_ratio: float

    def describe(self, top: int = 4) -> str:
        """Name the parameters that dominate this direction.

        Parameters
        ----------
        top
            How many parameters to name.

        Returns
        -------
        str
        """
        ordered = sorted(self.loadings.items(), key=lambda kv: -abs(kv[1]))[:top]
        parts = [f"{value:+.2f} {name}" for name, value in ordered]
        return f"lambda={self.eigenvalue:.3g} ({self.stiffness_ratio:.1e}): " + ", ".join(
            parts
        )


@dataclass
class CurvatureReport:
    """Local curvature of the loss around one basin representative."""

    directions: list[SloppyDirection]
    fitted_points: int
    method: str
    condition_number: float

    @property
    def sloppiest(self) -> SloppyDirection | None:
        """The least constrained direction, if any was found."""
        return self.directions[0] if self.directions else None

    def describe(self, n: int = 3) -> str:
        """Summarise the flattest directions.

        Parameters
        ----------
        n
            How many directions to list.

        Returns
        -------
        str
        """
        if not self.directions:
            return "not enough trials in this basin to estimate curvature"
        lines = [
            f"curvature from {self.fitted_points} trials ({self.method}), "
            f"spanning {self.condition_number:.1e} in stiffness",
            "flattest directions (least constrained by the data):",
        ]
        lines.extend(f"  {d.describe()}" for d in self.directions[:n])
        return "\n".join(lines)


def analyse_curvature(
    u: np.ndarray,
    losses: np.ndarray,
    centre: np.ndarray,
    names: tuple[str, ...],
    radius: float | None = None,
) -> CurvatureReport:
    """Estimate the loss curvature around a point from nearby trials.

    Parameters
    ----------
    u
        Normalised coordinates of trials, shape ``(n, dim)``.
    losses
        Their losses, shape ``(n,)``.
    centre
        Point to expand around, usually a basin representative.
    names
        Parameter names, for labelling the loadings.
    radius
        Only use trials within this normalised distance. None uses all of
        them, which is right when the input is already one basin's members.

    Returns
    -------
    CurvatureReport
        A full quadratic fit when there are enough trials, a diagonal fit
        when there are not, and an empty report when there are too few for
        either.
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    losses = np.asarray(losses, dtype=float).ravel()
    centre = np.asarray(centre, dtype=float).ravel()
    dim = u.shape[1]

    delta = u - centre
    if radius is not None:
        keep = np.linalg.norm(delta, axis=1) <= radius
        delta, losses = delta[keep], losses[keep]

    finite = np.isfinite(losses)
    delta, losses = delta[finite], losses[finite]

    full_needed = (dim + 1) * (dim + 2) // 2
    if len(delta) >= full_needed:
        hessian, method = _fit_full(delta, losses, dim), "full quadratic"
    elif len(delta) >= 2 * dim + 1:
        hessian, method = _fit_diagonal(delta, losses, dim), "diagonal only"
    else:
        return CurvatureReport([], len(delta), "insufficient data", float("nan"))

    return _report(hessian, names, len(delta), method)


def _fit_full(delta: np.ndarray, losses: np.ndarray, dim: int) -> np.ndarray:
    """Least-squares fit of a full quadratic, returning its Hessian."""
    columns = [np.ones(len(delta)), *(delta[:, i] for i in range(dim))]
    pairs = []
    for i in range(dim):
        for j in range(i, dim):
            columns.append(delta[:, i] * delta[:, j])
            pairs.append((i, j))

    design = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(design, losses, rcond=None)
    quadratic = coefficients[1 + dim :]

    hessian = np.zeros((dim, dim), dtype=float)
    for value, (i, j) in zip(quadratic, pairs):
        if i == j:
            hessian[i, i] = 2.0 * value
        else:
            hessian[i, j] = hessian[j, i] = value
    return hessian


def _fit_diagonal(delta: np.ndarray, losses: np.ndarray, dim: int) -> np.ndarray:
    """Fit only the diagonal curvature, for basins with few trials.

    Cross terms are the first thing to become unreliable when data is thin,
    and a wrong cross term invents a sloppy direction that is not there.
    """
    design = np.column_stack(
        [np.ones(len(delta)), *(delta[:, i] for i in range(dim)),
         *(delta[:, i] ** 2 for i in range(dim))]
    )
    coefficients, *_ = np.linalg.lstsq(design, losses, rcond=None)
    return np.diag(2.0 * coefficients[1 + dim :])


def _report(
    hessian: np.ndarray,
    names: tuple[str, ...],
    fitted: int,
    method: str,
) -> CurvatureReport:
    """Turn a Hessian into an ordered list of eigendirections."""
    symmetric = 0.5 * (hessian + hessian.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)

    order = np.argsort(np.abs(eigenvalues))
    stiffest = float(np.max(np.abs(eigenvalues))) or 1.0

    directions = []
    for rank, index in enumerate(order):
        vector = eigenvectors[:, index]
        directions.append(
            SloppyDirection(
                rank=rank,
                eigenvalue=float(eigenvalues[index]),
                loadings={
                    name: float(value) for name, value in zip(names, vector)
                },
                stiffness_ratio=float(abs(eigenvalues[index]) / stiffest),
            )
        )

    smallest = float(np.min(np.abs(eigenvalues))) or 1e-300
    return CurvatureReport(
        directions=directions,
        fitted_points=fitted,
        method=method,
        condition_number=stiffest / smallest,
    )
