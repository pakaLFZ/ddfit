"""The search space: normalised coordinates, physical values, CLI arguments.

One object owns every conversion between the three representations a trial
has: the unit hypercube the optimiser searches, the physical values a
scientist reads, and the ``-flag value`` arguments SIMsalabim consumes.

Keeping the command-line form here is what removes per-run file copying. The
solver accepts ``-W_L 4.31`` for setup parameters and ``-l2.mu_n 1e-8`` for
layer parameters (``Units/DDRoutines.pas``), so a run needs no private copy of
the parameter files at all.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from ddfit.config.schema import SETUP_FILE_KEY, ParamSpec, StudyConfig
from ddfit.expr import evaluate
from ddfit.simulate import devpar


def _expression_names(expression: str) -> set[str]:
    """Names referenced by a derive expression."""
    import ast

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return set()
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}

VALUE_FORMAT = "{:.6e}"
"""Formatting of physical values passed to SIMsalabim.

Matched to the historical ``f"{val:.6e}"`` so that a parameter vector maps to
the same argument strings, and therefore the same cache key, as before.
"""


class ParameterSpace:
    """Converts between normalised, physical and command-line forms.

    Parameters
    ----------
    params
        All parameter specs, active and inactive, in declaration order.
    layer_index
        Mapping from layer file stem to SIMsalabim layer number, as returned
        by :func:`ddfit.simulate.devpar.read_layer_files`.
    """

    def __init__(
        self,
        params: tuple[ParamSpec, ...],
        layer_index: dict[str, int],
    ) -> None:
        self._all = tuple(params)
        self._active = tuple(p for p in params if p.active)
        self._layer_index = dict(layer_index)
        self._lo = np.array([p.lo for p in self._active], dtype=float)
        self._hi = np.array([p.hi for p in self._active], dtype=float)
        self._log = np.array([p.log for p in self._active], dtype=bool)
        self._check_log_bounds()

    @classmethod
    def from_config(cls, config: StudyConfig) -> "ParameterSpace":
        """Build a space from a study, reading layer numbers from the setup file.

        Parameters
        ----------
        config
            Loaded study configuration.

        Returns
        -------
        ParameterSpace
        """
        setup_path = Path(config.sim.data_dir) / config.sim.setup_file
        return cls(config.params, devpar.read_layer_files(setup_path))

    @property
    def names(self) -> tuple[str, ...]:
        """Keys of the active parameters, in search order."""
        return tuple(p.key for p in self._active)

    @property
    def dim(self) -> int:
        """Number of active parameters."""
        return len(self._active)

    @property
    def bounds(self) -> np.ndarray:
        """Physical bounds as an array of shape ``(dim, 2)``."""
        return np.column_stack([self._lo, self._hi])

    def to_physical(self, u: np.ndarray) -> np.ndarray:
        """Map normalised coordinates to physical values.

        Parameters
        ----------
        u
            Array of shape ``(dim,)`` or ``(n, dim)`` with values in [0, 1].

        Returns
        -------
        numpy.ndarray
            Physical values with the same shape as ``u``.
        """
        u = np.asarray(u, dtype=float)
        linear = self._lo + u * (self._hi - self._lo)
        if not self._log.any():
            return linear
        log_lo = np.log10(np.where(self._log, self._lo, 1.0))
        log_hi = np.log10(np.where(self._log, self._hi, 1.0))
        logarithmic = 10.0 ** (log_lo + u * (log_hi - log_lo))
        return np.where(self._log, logarithmic, linear)

    def to_normalised(self, physical: np.ndarray) -> np.ndarray:
        """Map physical values back to normalised coordinates.

        Parameters
        ----------
        physical
            Array of shape ``(dim,)`` or ``(n, dim)`` in physical units.

        Returns
        -------
        numpy.ndarray
            Normalised values, not clipped, so out-of-bounds input is visible.
        """
        physical = np.asarray(physical, dtype=float)
        linear = (physical - self._lo) / (self._hi - self._lo)
        if not self._log.any():
            return linear
        # Non-log entries are given a unit span so the shared expression never
        # divides by zero; their result is discarded by the final selection.
        safe = np.where(self._log, np.maximum(physical, np.finfo(float).tiny), 1.0)
        log_lo = np.log10(np.where(self._log, self._lo, 1.0))
        log_hi = np.log10(np.where(self._log, self._hi, 10.0))
        logarithmic = (np.log10(safe) - log_lo) / (log_hi - log_lo)
        return np.where(self._log, logarithmic, linear)

    def physical_map(self, u: np.ndarray) -> dict[str, float]:
        """Return active physical values keyed by parameter name.

        Parameters
        ----------
        u
            Normalised coordinate of shape ``(dim,)``.

        Returns
        -------
        dict[str, float]
        """
        values = self.to_physical(np.asarray(u, dtype=float).ravel())
        return dict(zip(self.names, (float(v) for v in values)))

    def resolved_values(self, u: np.ndarray) -> dict[str, float]:
        """Physical values of every parameter, including inactive and derived.

        Inactive parameters contribute their ``default``. Derived parameters
        contribute the value of their ``derive_target``, computed from
        ``derive_expr`` over the other parameters.

        Parameters
        ----------
        u
            Normalised coordinate of shape ``(dim,)``.

        Returns
        -------
        dict[str, float]
            Keyed by ``"<file>.<simsalabim_name>"``.
        """
        return {
            self.qualified_name(spec): value
            for spec, value in self._specs_with_values(u)
        }

    def cli_args(self, u: np.ndarray) -> list[str]:
        """Build the SIMsalabim command-line override arguments.

        Parameters
        ----------
        u
            Normalised coordinate of shape ``(dim,)``.

        Returns
        -------
        list[str]
            Flat ``["-flag", "value", ...]`` list, sorted by flag so that the
            same parameter vector always produces the same argument sequence.
        """
        overrides = {
            self.cli_flag(spec): value
            for spec, value in self._specs_with_values(u)
        }
        args: list[str] = []
        for flag in sorted(overrides):
            args.extend([flag, VALUE_FORMAT.format(overrides[flag])])
        return args

    def resolved_bounds(self) -> dict[str, tuple[float, float]]:
        """Physical range of every written parameter, keyed as in results.

        For a searched parameter this is simply its bounds. For a parameter
        held constant it is a single point, so a figure can show that the
        data was never asked about it. For a derived parameter it is the
        range its expression can reach, evaluated at every combination of the
        extremes of the *searched* parameters it references, with anything
        held constant contributing its fixed value. That is exact for the
        monotone products these expressions use, and it is what lets a figure
        show where a basin sits *within what was searched* rather than merely
        relative to the other basins.

        Returns
        -------
        dict[str, tuple[float, float]]
            Keyed by ``"<file>.<name>"``.
        """
        bounds: dict[str, tuple[float, float]] = {}
        for spec in self._all:
            if not spec.is_written:
                continue
            name = self.qualified_name(spec)
            if spec.is_derived:
                bounds[name] = self._derived_range(spec)
            elif spec.is_fixed:
                bounds[name] = (float(spec.default), float(spec.default))
            else:
                bounds[name] = (float(spec.lo), float(spec.hi))
        return bounds

    def _derived_range(self, spec: ParamSpec) -> tuple[float, float]:
        """Range a derived expression spans over its searched inputs' extremes.

        Only parameters with role ``fit`` are varied. Sweeping a parameter
        that the study holds constant would report a range the study cannot
        reach, which is exactly the impression fixing a parameter is meant to
        dispel.
        """
        varying = {p.key for p in self._active}
        referenced = sorted(_expression_names(spec.derive_expr) & varying)
        base = {p.key: p.default for p in self._all}
        by_key = {p.key: p for p in self._all}

        values: list[float] = []
        for mask in range(1 << len(referenced)):
            namespace = dict(base)
            for position, key in enumerate(referenced):
                param = by_key[key]
                namespace[key] = param.hi if (mask >> position) & 1 else param.lo
            try:
                values.append(evaluate(spec.derive_expr, namespace))
            except Exception:
                continue
        if not values:
            return (float("nan"), float("nan"))
        return (float(min(values)), float(max(values)))

    def qualified_name(self, spec: ParamSpec) -> str:
        """Return the ``"<file>.<name>"`` label used in result tables."""
        return f"{spec.file}.{spec.written_name}"

    def cli_flag(self, spec: ParamSpec) -> str:
        """Return the SIMsalabim command-line flag for one parameter.

        Setup-file parameters use a bare ``-name``; layer parameters use the
        ``-lN.name`` form, where the layer number comes from the ``l1``/``l2``
        declarations in the setup file.

        Raises
        ------
        KeyError
            If the spec names a layer file that the setup file does not load.
        """
        if spec.file in ("", SETUP_FILE_KEY):
            return f"-{spec.written_name}"
        try:
            index = self._layer_index[spec.file]
        except KeyError as exc:
            known = sorted(k for k in self._layer_index if not k.endswith(".txt"))
            raise KeyError(
                f"parameter {spec.key!r} targets layer file {spec.file!r}, "
                f"which is not declared in the setup file (known: {known})"
            ) from exc
        return f"-l{index}.{spec.written_name}"

    def trial_key(self, u: np.ndarray) -> str:
        """Content hash of a trial's command-line arguments.

        Two parameter vectors that produce identical solver input share a key
        and therefore a cached result.

        Parameters
        ----------
        u
            Normalised coordinate of shape ``(dim,)``.

        Returns
        -------
        str
            Hex SHA-256 digest.
        """
        payload = "\x00".join(self.cli_args(u)).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def fixed_values(self) -> dict[str, float]:
        """Physical value of every parameter held constant, keyed as written.

        Returns
        -------
        dict[str, float]
            Empty when nothing is held constant.
        """
        return {
            self.qualified_name(spec): float(spec.default)
            for spec in self._all
            if spec.is_fixed
        }

    def _specs_with_values(self, u: np.ndarray) -> list[tuple[ParamSpec, float]]:
        """Pair every written spec with its resolved physical value.

        Searched parameters take their value from ``u``; parameters held
        constant take ``default``. Both are written, so a run is fully
        described by its arguments and a held value is visible in the trial
        key rather than implied by whatever the device files happened to
        contain.
        """
        namespace = {p.key: p.default for p in self._all}
        namespace.update(self.physical_map(u))

        pairs: list[tuple[ParamSpec, float]] = []
        for spec in self._all:
            if not spec.is_written:
                continue
            value = (
                evaluate(spec.derive_expr, namespace)
                if spec.is_derived
                else namespace[spec.key]
            )
            pairs.append((spec, value))
        return pairs

    def _check_log_bounds(self) -> None:
        """Reject log-scaled parameters whose bounds are not strictly positive."""
        for spec in self._active:
            if spec.log and not (spec.lo > 0 and spec.hi > 0):
                raise ValueError(
                    f"{spec.key}: log scale needs positive bounds, "
                    f"got [{spec.lo}, {spec.hi}]"
                )
            if spec.log and math.isclose(spec.lo, spec.hi):
                raise ValueError(f"{spec.key}: log bounds are degenerate")
