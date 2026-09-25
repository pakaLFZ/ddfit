"""Evaluate one point: parameters in, scored trial out.

This is the unit of work sent to a worker process. Each worker builds its
simulator and loss model once, on first use, and then reuses them, so the
per-call cost is the solver and nothing else. Workers never touch the trial
store; they return records and the parent writes them.
"""

from __future__ import annotations

import numpy as np

from ddfit.config.schema import StudyConfig
from ddfit.data import load_jv_conditions
from ddfit.loss.compose import JvLossModel
from ddfit.simulate.jv import JvSimulator
from ddfit.simulate.simss import SimssInvalidArgument
from ddfit.space import ParameterSpace
from ddfit.store.record import TrialRecord

_CONTEXT: "Evaluator | None" = None


class Evaluator:
    """Simulates and scores points for one study.

    Parameters
    ----------
    config
        Loaded study configuration.
    store_curves
        Keep the simulated curves on the returned record. Turning this off
        halves the data sent back from a worker, at the cost of not being
        able to rescore or plot the trial later.
    """

    def __init__(self, config: StudyConfig, store_curves: bool = True) -> None:
        self.config = config
        self.store_curves = store_curves
        self.space = ParameterSpace.from_config(config)
        self.conditions = load_jv_conditions(config.jv, config.root)
        self.loss_model = JvLossModel(config.jv, self.conditions)
        self.simulator = JvSimulator(config.sim, config.jv)
        self._signature_id = ""

    @property
    def signature_id(self) -> str:
        """Study signature identifier stamped onto every record."""
        return self._signature_id

    @signature_id.setter
    def signature_id(self, value: str) -> None:
        self._signature_id = value

    def prepare(self) -> None:
        """Stage the working directory before the first evaluation."""
        self.simulator.runner.prepare()

    def evaluate(
        self,
        u: np.ndarray,
        phase: str = "",
        source: str = "",
    ) -> TrialRecord:
        """Simulate and score one point.

        Parameters
        ----------
        u
            Normalised coordinate of shape ``(dim,)``.
        phase
            Label recorded with the trial, e.g. ``seed``, ``search`` or ``map``.
        source
            Which optimiser proposed the point.

        Returns
        -------
        TrialRecord
            Always returned, including for failed simulations: a failure is
            information about the landscape, not an error to discard.

        Raises
        ------
        SimssInvalidArgument
            If the solver rejects a generated flag. This is a bug in the
            study configuration, not a property of the point, so it is raised
            rather than recorded.
        """
        u = np.asarray(u, dtype=float).ravel()
        key = self.space.trial_key(u)
        result = self.simulator.run(key, self.space.cli_args(u))
        value = self.loss_model.score(result.curves)

        return TrialRecord(
            key=key,
            u=u,
            physical=self.space.to_physical(u),
            status=result.status,
            exit_code=result.exit_code,
            wall_s=result.wall_s,
            loss=value.scalar,
            loss_terms=value.terms,
            loss_hash=self.loss_model.hash,
            curves=result.curves if self.store_curves else {},
            scalars=result.scalars,
            phase=phase,
            source=source,
            signature_id=self._signature_id,
            error=result.error,
        )

    def rescore(self, record: TrialRecord) -> TrialRecord:
        """Recompute a stored trial's loss under the current configuration.

        This is why raw curves are stored rather than only losses: retuning
        the weights costs arithmetic instead of solver time.

        Parameters
        ----------
        record
            Trial loaded from the store, with curves attached.

        Returns
        -------
        TrialRecord
            The same record with ``loss``, ``loss_terms`` and ``loss_hash``
            refreshed.
        """
        value = self.loss_model.score(record.curves)
        record.loss = value.scalar
        record.loss_terms = value.terms
        record.loss_hash = self.loss_model.hash
        return record


def worker_init(config: StudyConfig, signature_id: str, store_curves: bool) -> None:
    """Build this worker process's evaluator once.

    Parameters
    ----------
    config
        Study configuration, shipped from the parent.
    signature_id
        Study signature to stamp onto records.
    store_curves
        Whether workers should return simulated curves.
    """
    global _CONTEXT
    _CONTEXT = Evaluator(config, store_curves=store_curves)
    _CONTEXT.signature_id = signature_id
    _CONTEXT.prepare()


def worker_evaluate(payload: tuple) -> TrialRecord | str:
    """Evaluate one point inside a worker process.

    Parameters
    ----------
    payload
        ``(u, phase, source)`` as produced by the driver.

    Returns
    -------
    TrialRecord or str
        A record on success, or an error message when the worker was not
        initialised or the solver rejected the arguments. Returning rather
        than raising keeps one bad point from killing the pool.
    """
    if _CONTEXT is None:
        return "worker was not initialised"
    u, phase, source = payload
    try:
        return _CONTEXT.evaluate(np.asarray(u, dtype=float), phase, source)
    except SimssInvalidArgument as exc:
        return str(exc)
