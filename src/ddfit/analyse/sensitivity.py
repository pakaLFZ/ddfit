"""Which parameter moves the current, and where on the curve.

The basin analysis answers "which parameter sets fit?". This answers the
question underneath it: at each bias, which parameters does the simulated
current actually respond to? A parameter the current ignores over the whole
measured window cannot be identified from that window however long the search
runs, and the voltage at which a parameter does bite says what physics the
measurement is constraining.

Both measures here are read off the trials already in the cache, so nothing is
re-simulated. They answer the same question two ways and disagree usefully:

``pearson``
    Linear correlation between a parameter and the current at one voltage,
    taken across trials. Cheap, assumption-free, and blind to anything that
    is not monotone — a parameter that raises the current at one end of its
    range and lowers it at the other reads as zero.
``shap``
    Shapley values of a gradient-boosted surrogate fitted to the current at
    that voltage. Attributes non-monotone and interacting effects correctly,
    at the cost of depending on a fitted model.

Where the two agree the reading is safe. Where SHAP is large and Pearson is
near zero, the parameter matters in a way a correlation cannot see.

Currents are compared as ``asinh(J / scale)``: the sweep crosses zero and
spans two decades on either side, so neither the raw current nor its logarithm
is a sensible target for a surrogate.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ddfit.store.curves import sample_curves
from ddfit.store.queries import normalised_matrix

TARGET_VOLTAGES = 40
"""Roughly how many voltages the default grid covers the window with. One
surrogate is fitted per voltage, so this is the cost knob; forty is dense
enough to see where a parameter starts to bite."""

MIN_TRIALS = 40
"""Fewest usable trials at one voltage before that voltage is left out. A
surrogate fitted on fewer is describing its own variance."""

SURROGATE = {
    "n_estimators": 220,
    "max_depth": 4,
    "learning_rate": 0.08,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 1.0,
    "n_jobs": 1,
    "verbosity": 0,
}
"""Gradient-boosted tree settings. Shallow and well regularised on purpose:
the surrogate exists to be explained, not to win on held-out error."""


@dataclass(frozen=True)
class SensitivityReport:
    """Per-voltage parameter influence, by SHAP and by correlation.

    Attributes
    ----------
    voltages
        Bias voltages the analysis was run at, shape ``(n_v,)``.
    names
        Parameter names, in the order of the columns of every matrix.
    shap
        Mean absolute SHAP value per voltage and parameter, shape
        ``(n_v, n_p)``. Magnitude only: how much the parameter moves the
        transformed current there.
    shap_signed
        Mean signed SHAP value, same shape. Positive means raising the
        parameter raises the current at that bias.
    pearson
        Pearson correlation between the normalised parameter and the
        transformed current, same shape.
    n_used
        Trials contributing at each voltage, shape ``(n_v,)``.
    scale
        Current scale used by the ``asinh`` transform, in A/m^2.
    """

    voltages: np.ndarray
    names: tuple[str, ...]
    shap: np.ndarray
    shap_signed: np.ndarray
    pearson: np.ndarray
    n_used: np.ndarray
    scale: float

    @property
    def shap_fraction(self) -> np.ndarray:
        """Mean absolute SHAP, normalised to sum to one at each voltage.

        This is the form worth reading across a heatmap: absolute SHAP falls
        wherever the curve is flat, which makes a row look empty when it only
        means the current is small there.
        """
        total = np.nansum(self.shap, axis=1, keepdims=True)
        return self.shap / np.where(total == 0, 1.0, total)

    def ranking(self) -> pd.DataFrame:
        """Rank parameters by total influence over the whole window.

        Returns
        -------
        pandas.DataFrame
            Columns ``parameter``, ``shap``, ``peak_voltage`` and
            ``max_pearson``, ordered by ``shap`` descending.
        """
        total = np.nansum(self.shap, axis=0)
        peak = np.nanargmax(np.where(np.isfinite(self.shap), self.shap, -np.inf), axis=0)
        strongest = np.nanmax(np.abs(self.pearson), axis=0)
        frame = pd.DataFrame(
            {
                "parameter": list(self.names),
                "shap": total,
                "peak_voltage": self.voltages[peak],
                "max_pearson": strongest,
            }
        )
        return frame.sort_values("shap", ascending=False).reset_index(drop=True)

    def to_frame(self, measure: str = "shap") -> pd.DataFrame:
        """Return one measure as a voltage-by-parameter table.

        Parameters
        ----------
        measure
            ``shap``, ``shap_signed``, ``shap_fraction`` or ``pearson``.

        Returns
        -------
        pandas.DataFrame
            Indexed by voltage, one column per parameter.
        """
        data = {
            "shap": self.shap,
            "shap_signed": self.shap_signed,
            "shap_fraction": self.shap_fraction,
            "pearson": self.pearson,
        }
        if measure not in data:
            raise KeyError(f"unknown measure {measure!r}; try one of {list(data)}")
        return pd.DataFrame(
            data[measure], index=pd.Index(self.voltages, name="V"), columns=list(self.names)
        )

    def describe(self) -> str:
        """Summarise the ranking as text."""
        ranking = self.ranking()
        share = ranking["shap"] / max(ranking["shap"].sum(), 1e-30)
        lines = [
            f"sensitivity over {len(self.voltages)} voltages, "
            f"{int(np.nanmax(self.n_used))} trials, asinh scale {self.scale:.3g} A/m^2",
            "",
            f"  {'parameter':<24s} {'share':>7s} {'peak V':>8s} {'|pearson|':>10s}",
        ]
        for (_, row), fraction in zip(ranking.iterrows(), share):
            lines.append(
                f"  {row['parameter']:<24s} {fraction:>6.1%} "
                f"{row['peak_voltage']:>8.2f} {row['max_pearson']:>10.2f}"
            )
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        return f"<pre>{self.describe()}</pre>"


def analyse_sensitivity(
    study,
    voltages: np.ndarray | None = None,
    max_loss: float | None = None,
    limit: int | None = None,
    n_threads: int = 8,
) -> SensitivityReport:
    """Measure per-voltage parameter influence from the cached trials.

    Parameters
    ----------
    study
        Open study. Only its cache is read; nothing is simulated.
    voltages
        Voltages to analyse. Defaults to about :data:`TARGET_VOLTAGES` points
        across the fitted window, snapped to whole fitting steps.
    max_loss
        Ignore trials worse than this. Leaving it None uses every successful
        trial, which is usually right: influence is being measured across the
        searched space, not inside the answer.
    limit
        Use at most this many trials, lowest loss first.
    n_threads
        Surrogates fitted concurrently.

    Returns
    -------
    SensitivityReport

    Raises
    ------
    ImportError
        If ``xgboost`` and ``shap`` are not installed; they are in the
        ``analyse`` extra rather than the core dependencies.
    """
    explain = _load_backend()

    u, _losses, keys = normalised_matrix(study.store, status="ok", max_loss=max_loss)
    if limit is not None:
        u, keys = u[:limit], keys[:limit]
    if len(keys) < MIN_TRIALS:
        raise ValueError(
            f"need at least {MIN_TRIALS} successful trials, found {len(keys)}"
        )

    voltages = _default_voltages(study) if voltages is None else np.asarray(voltages, float)
    current = sample_curves(study.store, keys, voltages)
    scale = _current_scale(current)
    target = np.arcsinh(current / scale)

    names = tuple(p.key for p in study.config.active_params)
    shape = (len(voltages), len(names))
    shap_abs = np.full(shape, np.nan)
    shap_signed = np.full(shape, np.nan)
    pearson = np.full(shape, np.nan)
    n_used = np.zeros(len(voltages), dtype=int)

    def one(index: int):
        valid = np.isfinite(target[:, index])
        if valid.sum() < MIN_TRIALS:
            return index, None
        return index, explain(u[valid], target[valid, index])

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for index, result in pool.map(one, range(len(voltages))):
            if result is None:
                continue
            signed, magnitude = result
            valid = np.isfinite(target[:, index])
            shap_signed[index] = signed
            shap_abs[index] = magnitude
            pearson[index] = _pearson(u[valid], target[valid, index])
            n_used[index] = int(valid.sum())

    return SensitivityReport(
        voltages=voltages,
        names=names,
        shap=shap_abs,
        shap_signed=shap_signed,
        pearson=pearson,
        n_used=n_used,
        scale=scale,
    )


def _default_voltages(study) -> np.ndarray:
    """About :data:`TARGET_VOLTAGES` points across the fitted window.

    Snapped to a whole multiple of the fitting step, so the analysis lands on
    voltages the loss itself is evaluated at rather than between them.
    """
    low, high = study.window
    fit_step = float(study.config.jv.v_step)
    multiple = max(1, round((high - low) / (TARGET_VOLTAGES * fit_step)))
    step = multiple * fit_step
    return np.round(np.arange(low, high + 0.5 * step, step), 6)


def _current_scale(current: np.ndarray) -> float:
    """Median absolute non-zero current, the natural scale of this sweep."""
    finite = np.abs(current[np.isfinite(current) & (current != 0.0)])
    return float(np.median(finite)) if len(finite) else 1.0


def _pearson(u: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Correlation of each column of ``u`` with ``y``, 0 for a constant column."""
    centred_u = u - u.mean(axis=0)
    centred_y = y - y.mean()
    denominator = np.linalg.norm(centred_u, axis=0) * np.linalg.norm(centred_y)
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = (centred_u.T @ centred_y) / denominator
    return np.where(np.isfinite(correlation), correlation, 0.0)


def _load_backend():
    """Return a function that fits one surrogate and explains it.

    Imported on demand so that a study which never asks for sensitivity does
    not need the gradient-boosting stack installed.
    """
    try:
        import shap
        import xgboost
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "sensitivity analysis needs xgboost and shap: "
            'pip install "ddfit[analyse]"'
        ) from exc

    def explain(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        model = xgboost.XGBRegressor(**SURROGATE)
        model.fit(x, y)
        values = shap.TreeExplainer(model).shap_values(x)
        return np.mean(values, axis=0), np.mean(np.abs(values), axis=0)

    return explain
