"""What a degeneracy analysis reports, and how it renders.

Kept apart from the pipeline that produces it so that the shape of the result
can be read without the algorithm, and so the rendering can change without
touching the analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ddfit.analyse.hillvalley import Barrier


@dataclass
class Basin:
    """One confirmed region of parameter space that fits the data.

    Attributes
    ----------
    index
        Position in the report, ordered by best loss.
    key
        Trial key of the representative, the best point in the basin.
    representative
        Normalised coordinates of that point.
    physical
        Its physical parameter values, keyed by ``"<file>.<name>"``.
    size
        How many near-optimal trials fall in this basin.
    loss_min, loss_median
        Loss statistics over its members.
    extent
        Per-parameter 5th to 95th percentile range, in physical units.
    spread
        Mean distance of members from the representative, in normalised units.
    members
        Trial keys belonging to the basin.
    """

    index: int
    key: str
    representative: np.ndarray
    physical: dict[str, float]
    size: int
    loss_min: float
    loss_median: float
    extent: dict[str, tuple[float, float]] = field(default_factory=dict)
    spread: float = 0.0
    members: list[str] = field(default_factory=list)
    loss_terms: dict[str, float] = field(default_factory=dict)


@dataclass
class BasinReport:
    """The outcome of a degeneracy analysis."""

    basins: list[Basin]
    threshold: float
    best_loss: float
    n_candidates: int
    n_proposed: int
    barriers: list[tuple[int, int, Barrier]] = field(default_factory=list)
    simulations_used: int = 0
    units: dict[str, str] = field(default_factory=dict)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    fixed: dict[str, float] = field(default_factory=dict)
    """Parameters held constant during the search, keyed as in ``physical``.

    Reported alongside the basins because the answer to "which parameters fit
    this data" is only meaningful together with what the fit was not allowed
    to change. Two basins found under different assumptions are not
    comparable, and this is the record of which assumptions applied.
    """

    @property
    def count(self) -> int:
        """How many distinct basins survived confirmation."""
        return len(self.basins)

    def is_fixed(self, name: str) -> bool:
        """Whether a parameter was held constant rather than fitted."""
        return name in self.fixed

    def _unit(self, name: str) -> str:
        """Unit of one parameter, blank when unknown.

        Falls back to the bare parameter name so a qualified key such as
        ``BHJ.mu_p`` still finds the unit recorded against ``mu_p``.
        """
        unit = self.units.get(name) or self.units.get(name.rsplit(".", 1)[-1], "")
        return "" if unit == "dimensionless" else unit

    def units_frame(self) -> pd.DataFrame:
        """Return the unit of every parameter in the report.

        Kept as a separate table so :meth:`to_frame` has clean, machine-usable
        column names while the units are still explicit and exportable.

        Returns
        -------
        pandas.DataFrame
            Columns ``parameter`` and ``unit``.
        """
        names = sorted(self.basins[0].physical) if self.basins else []
        return pd.DataFrame(
            {
                "parameter": names,
                "unit": [self.units.get(name, "") for name in names],
            }
        )

    def fixed_frame(self) -> pd.DataFrame:
        """Return the parameters that were held constant during the search.

        Returns
        -------
        pandas.DataFrame
            Columns ``parameter``, ``value`` and ``unit``; empty when the
            search was unconstrained.
        """
        names = sorted(self.fixed)
        return pd.DataFrame(
            {
                "parameter": names,
                "value": [self.fixed[name] for name in names],
                "unit": [self._unit(name) for name in names],
            },
            columns=["parameter", "value", "unit"],
        )

    def to_frame(self) -> pd.DataFrame:
        """Render the basins as a table, one row per basin.

        Column names carry no units; call :meth:`units_frame` for those.

        Returns
        -------
        pandas.DataFrame
            Physical parameter values of each representative, its loss
            statistics, size, and the per-parameter extent as ``<name>_lo``
            and ``<name>_hi`` columns.
        """
        rows = []
        for basin in self.basins:
            row = {
                "basin": basin.index,
                "key": basin.key,
                "size": basin.size,
                "loss_min": basin.loss_min,
                "loss_median": basin.loss_median,
                "spread": basin.spread,
            }
            row.update(basin.physical)
            for name, (lo, hi) in basin.extent.items():
                row[f"{name}_lo"] = lo
                row[f"{name}_hi"] = hi
            rows.append(row)
        return pd.DataFrame(rows)

    def barrier_frame(self) -> pd.DataFrame:
        """Render the measured barriers as a table.

        Returns
        -------
        pandas.DataFrame
            One row per tested pair of proposals.
        """
        return pd.DataFrame(
            [
                {
                    "proposal_a": a,
                    "proposal_b": b,
                    "separate": barrier.separate,
                    "peak_loss": barrier.peak_loss,
                    "peak_position": barrier.peak_position,
                    "endpoint_loss": barrier.endpoint_loss,
                    "barrier_height": barrier.height,
                    "threshold": barrier.threshold,
                    "points_evaluated": barrier.evaluated,
                }
                for a, b, barrier in self.barriers
            ]
        )

    def describe(self) -> str:
        """Format the report for a terminal.

        Returns
        -------
        str
        """
        lines = [
            f"near-optimal trials : {self.n_candidates} "
            f"(loss <= {self.threshold:.4g}, best {self.best_loss:.4g})",
            f"clusters proposed   : {self.n_proposed}",
            f"basins confirmed    : {self.count}",
            f"simulations used    : {self.simulations_used}",
        ]
        if self.fixed:
            lines.append("")
            lines.append(f"held constant ({len(self.fixed)}), not fitted:")
            for name, value in sorted(self.fixed.items()):
                lines.append(f"    {name:28s} {value:12.4e}   {self._unit(name)}")
            lines.append(
                "    these regions are the ones that fit given those values"
            )
        if self.count <= 1:
            lines.append("")
            lines.append(
                "One basin means the near-optimal trials form a single connected"
            )
            lines.append(
                "region. That is a result, not a failure: within this budget and"
            )
            lines.append("these bounds, the fit has one answer.")
        for basin in self.basins:
            lines.append("")
            lines.append(
                f"basin {basin.index}: {basin.size} trials, "
                f"loss {basin.loss_min:.4g} to {basin.loss_median:.4g} (median), "
                f"spread {basin.spread:.3f}"
            )
            lines.append(
                f"    {'parameter':28s} {'value':>12s}   "
                f"{'5th to 95th percentile':>26s}  unit"
            )
            for name, value in sorted(basin.physical.items()):
                if self.is_fixed(name):
                    continue
                lo, hi = basin.extent.get(name, (value, value))
                lines.append(
                    f"    {name:28s} {value:12.4e}   "
                    f"[{lo:11.3e}, {hi:11.3e}]  {self._unit(name)}"
                )
        return "\n".join(lines)
