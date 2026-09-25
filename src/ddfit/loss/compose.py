"""Turn simulated curves into a loss vector and a scalar.

Weights live here, not inside the terms, for one reason: the loss is a
hand-tuned weighted sum of eight terms, so two parameter regions scoring the
same can mean either that they fit the data equally well or that the weights
happen to trade their errors against each other. Keeping the vector alongside
the scalar is what lets :mod:`ddfit.analyse.terms` tell those apart.

Every loss carries the hash of the configuration that produced it. A cached
loss whose hash no longer matches is recomputed from the stored curves, so
reweighting a study costs arithmetic rather than simulation time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from ddfit.config.schema import JvConfig
from ddfit.data import JvCondition
from ddfit.loss.jv_terms import DEFAULT_OPTIONS, DEFAULT_WEIGHTS, TERM_NAMES, jv_terms


@dataclass(frozen=True)
class LossValue:
    """The outcome of scoring one simulation.

    Attributes
    ----------
    scalar
        The weighted objective, including any invalidity penalty.
    terms
        Unweighted term values, averaged across conditions.
    penalty
        Flat penalty applied because the curve could not be scored normally.
    """

    scalar: float
    terms: dict[str, float] = field(default_factory=dict)
    penalty: float = 0.0

    @property
    def valid(self) -> bool:
        """True when the curve was scored normally rather than penalised."""
        return self.penalty == 0.0

    def weighted(self, weights: dict[str, float]) -> dict[str, float]:
        """Return each term's contribution to the scalar.

        Parameters
        ----------
        weights
            Term weights used for the scalar.

        Returns
        -------
        dict[str, float]
        """
        return {name: weights.get(name, 0.0) * value
                for name, value in self.terms.items()}


class JvLossModel:
    """Scores simulated JV curves against one or more experimental conditions.

    Parameters
    ----------
    jv
        Voltage window, term weights and loss options.
    conditions
        Experimental measurements to fit.
    """

    def __init__(self, jv: JvConfig, conditions: tuple[JvCondition, ...]) -> None:
        if not conditions:
            raise ValueError("at least one experimental JV condition is required")
        self._conditions = conditions
        self._weights = {**DEFAULT_WEIGHTS, **(jv.weights or {})}
        self._options = {**DEFAULT_OPTIONS, **(jv.options or {})}
        self._hash = self._compute_hash()

    @property
    def weights(self) -> dict[str, float]:
        """Term weights in use."""
        return dict(self._weights)

    @property
    def options(self) -> dict:
        """Loss options in use."""
        return dict(self._options)

    @property
    def hash(self) -> str:
        """Short hash identifying this loss configuration."""
        return self._hash

    @property
    def term_names(self) -> tuple[str, ...]:
        """Names of the terms this model produces."""
        return TERM_NAMES

    def score(self, curves: dict[str, np.ndarray]) -> LossValue:
        """Score one simulation against every condition.

        Parameters
        ----------
        curves
            Simulated output columns; ``Vext`` and ``Jext`` are required.

        Returns
        -------
        LossValue
            Fully penalised when the required columns are missing, which is
            what a failed or empty simulation looks like.
        """
        sim_v = curves.get("Vext")
        sim_j = curves.get("Jext")
        if sim_v is None or sim_j is None or len(sim_v) == 0:
            penalty = float(self._options["invalid_penalty"])
            return LossValue(scalar=penalty, terms=dict.fromkeys(TERM_NAMES, 0.0),
                             penalty=penalty)

        total_weight = sum(condition.weight for condition in self._conditions)
        if total_weight <= 0:
            raise ValueError("condition weights must sum to a positive number")

        summed = dict.fromkeys(TERM_NAMES, 0.0)
        penalty = 0.0
        for condition in self._conditions:
            terms, condition_penalty = jv_terms(
                sim_v, sim_j, condition.voltage, condition.current, self._options
            )
            share = condition.weight / total_weight
            for name, value in terms.items():
                summed[name] += share * value
            penalty += share * condition_penalty

        scalar = penalty + sum(
            self._weights.get(name, 0.0) * value for name, value in summed.items()
        )
        return LossValue(scalar=float(scalar), terms=summed, penalty=float(penalty))

    def _compute_hash(self) -> str:
        """Hash the weights, options and experimental data behind this loss."""
        payload = {
            "weights": {k: float(v) for k, v in sorted(self._weights.items())},
            "options": {k: _jsonable(v) for k, v in sorted(self._options.items())},
            "conditions": [
                {
                    "label": condition.label,
                    "weight": condition.weight,
                    "n": len(condition),
                    "v": [float(condition.voltage[0]), float(condition.voltage[-1])],
                    "j": float(np.sum(np.abs(condition.current))),
                }
                for condition in self._conditions
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _jsonable(value):
    """Convert a loss option into something JSON can represent."""
    if isinstance(value, (tuple, list)):
        return [float(item) for item in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)
