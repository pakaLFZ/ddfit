"""The JV loss, decomposed into its individual terms.

The original implementation returned a single weighted number. This one
returns every term separately and leaves the weighting to
:mod:`ddfit.loss.compose`. The scalar it produces is identical, but keeping
the vector makes two things possible that the scalar cannot: telling a
weighting artefact from a real degeneracy when two parameter regions score
the same, and reweighting a whole study without re-simulating anything.
"""

from __future__ import annotations

import numpy as np

from ddfit.loss.primitives import (
    INVALID_PENALTY,
    anchor_error,
    asinh_transform,
    coverage_mask,
    pseudo_huber_rms,
    safe_rms,
    smooth_signal,
)
from ddfit.loss.shape import curvature_error, s_shape_error

TERM_NAMES = (
    "reverse_coverage",
    "forward_coverage",
    "reverse_curve_fit",
    "reverse_current_too_small",
    "reverse_current_too_large",
    "forward_curve_fit",
    "gradient_shape",
    "anchor_point_fit",
    "s_shape_match",
    "forward_curvature",
)

DEFAULT_WEIGHTS = {
    "reverse_coverage": 10.0,
    "forward_coverage": 2.0,
    "reverse_curve_fit": 3.0,
    "reverse_current_too_small": 4.0,
    "reverse_current_too_large": 4.0,
    "forward_curve_fit": 1.0,
    "gradient_shape": 0.75,
    "anchor_point_fit": 2.0,
    "s_shape_match": 2.0,
    "forward_curvature": 1.0,
}
"""Default weights.

``s_shape_match`` and ``forward_curvature`` are weighted comparably to the
pointwise terms on purpose. The S-kink occupies a small part of the sweep, so
under a pointwise-only objective an optimiser scores well by drawing a smooth
curve through it. Since the kink is the signature of the space-charge physics
being fitted, reproducing it has to be worth something on its own.
"""

DEFAULT_OPTIONS = {
    "invalid_penalty": INVALID_PENALTY,
    "transform_current_scale": 1.0,
    "pseudo_huber_delta": 0.1,
    "gradient_smoothing_window": 5,
    "coverage_voltage_tolerance": 0.03,
    "reverse_bias_max_voltage": 0.0,
    "gradient_min_voltage": -0.2,
    "relative_current_floor": 1e-8,
    "relative_current_floor_fraction": 0.01,
    "require_full_reverse_coverage": True,
    "reverse_anchor_voltages": (-1.0, -0.5, -0.1),
    "forward_anchor_voltages": (),
    "s_shape_min_voltage": 0.0,
}


def jv_terms(
    sim_v: np.ndarray,
    sim_j: np.ndarray,
    exp_v: np.ndarray,
    exp_j: np.ndarray,
    options: dict | None = None,
) -> tuple[dict[str, float], float]:
    """Compute the unweighted JV loss terms for one condition.

    Parameters
    ----------
    sim_v, sim_j
        Simulated voltage and current density. Need not be sorted.
    exp_v, exp_j
        Experimental voltage and current density, ascending in voltage.
    options
        Overrides for :data:`DEFAULT_OPTIONS`.

    Returns
    -------
    tuple[dict[str, float], float]
        The term values, and a flat penalty to add to the weighted sum. The
        penalty is zero for a normally scored curve and ``invalid_penalty``
        when the simulation cannot be scored, which keeps a failed run far
        above any real fit without discarding the terms that did evaluate.
    """
    cfg = {**DEFAULT_OPTIONS, **(options or {})}
    penalty = float(cfg["invalid_penalty"])
    empty = dict.fromkeys(TERM_NAMES, 0.0)

    exp_v = np.asarray(exp_v, dtype=float)
    exp_j = np.asarray(exp_j, dtype=float)
    sim_v = np.asarray(sim_v, dtype=float)
    sim_j = np.asarray(sim_j, dtype=float)
    if exp_v.size < 3 or sim_v.size < 3:
        return empty, penalty

    order = np.argsort(sim_v)
    sim_v, sim_j = sim_v[order], sim_j[order]

    tolerance = float(cfg["coverage_voltage_tolerance"])
    coverage_lo, coverage_hi = float(sim_v.min()), float(sim_v.max())
    covered = coverage_mask(exp_v, coverage_lo, coverage_hi, tolerance)

    reverse = exp_v <= float(cfg["reverse_bias_max_voltage"])
    missing_reverse = 1.0 - (
        np.count_nonzero(reverse & covered) / max(int(np.count_nonzero(reverse)), 1)
    )
    missing_forward = 1.0 - (
        np.count_nonzero(~reverse & covered) / max(int(np.count_nonzero(~reverse)), 1)
    )

    if bool(cfg["require_full_reverse_coverage"]) and missing_reverse > 0:
        return {**empty, "reverse_coverage": missing_reverse}, penalty
    if not np.any(covered):
        return empty, penalty

    terms = dict(empty)
    terms["reverse_coverage"] = missing_reverse
    terms["forward_coverage"] = missing_forward

    covered_v = exp_v[covered]
    covered_exp = exp_j[covered]
    covered_sim = np.interp(covered_v, sim_v, sim_j)

    in_reverse = covered_v <= float(cfg["reverse_bias_max_voltage"])
    floor = float(cfg["relative_current_floor"])
    fraction = float(cfg["relative_current_floor_fraction"])

    if in_reverse.any():
        scale = max(floor, fraction * float(np.max(np.abs(covered_exp[in_reverse]))))
        terms.update(
            _reverse_terms(
                covered_exp[in_reverse],
                covered_sim[in_reverse],
                scale,
                float(cfg["pseudo_huber_delta"]),
            )
        )

    if (~in_reverse).any():
        terms["forward_curve_fit"] = _forward_term(
            covered_exp[~in_reverse],
            covered_sim[~in_reverse],
            float(cfg["transform_current_scale"]),
            float(cfg["pseudo_huber_delta"]),
        )

    gradient_region = covered_v >= float(cfg["gradient_min_voltage"])
    if np.count_nonzero(gradient_region) >= 5:
        terms["gradient_shape"] = _gradient_term(
            covered_v[gradient_region],
            covered_exp[gradient_region],
            covered_sim[gradient_region],
            float(cfg["transform_current_scale"]),
            int(cfg["gradient_smoothing_window"]),
            float(cfg["pseudo_huber_delta"]),
        )

    anchor_scale = max(floor, fraction * float(np.max(np.abs(covered_exp))))
    terms["anchor_point_fit"] = _anchor_term(
        cfg, exp_v, exp_j, sim_v, sim_j, coverage_lo, coverage_hi, anchor_scale
    )

    terms.update(
        _shape_terms(
            covered_v,
            covered_exp,
            sim_v,
            sim_j,
            float(cfg["s_shape_min_voltage"]),
            float(cfg["transform_current_scale"]),
            int(cfg["gradient_smoothing_window"]),
        )
    )
    return terms, 0.0


def _shape_terms(
    voltage: np.ndarray,
    exp_j: np.ndarray,
    sim_v: np.ndarray,
    sim_j: np.ndarray,
    v_min: float,
    transform_scale: float,
    window: int,
) -> dict[str, float]:
    """Measure agreement in the S-kink and in forward-bias curvature.

    Separated from the pointwise terms because they answer a different
    question: not how far apart the curves are, but whether they have the
    same shape. A device whose current stalls before open circuit is showing
    space-charge-limited collection, and a fit that smooths that away has
    missed the mechanism even when its average error is small.
    """
    return {
        "s_shape_match": s_shape_error(
            voltage, exp_j, sim_v, sim_j, v_min, transform_scale, window
        ),
        "forward_curvature": curvature_error(
            voltage, exp_j, sim_v, sim_j, v_min, transform_scale, window
        ),
    }


def _reverse_terms(
    exp_j: np.ndarray,
    sim_j: np.ndarray,
    scale: float,
    delta: float,
) -> dict[str, float]:
    """Fit quality under reverse bias, split by the sign of the error.

    Under-shooting and over-shooting the reverse current are penalised
    separately because they mean different things physically: too little
    current points at over-strong recombination, too much at a leaky contact.
    """
    denominator = np.abs(exp_j) + scale
    error = (sim_j - exp_j) / denominator
    too_small = np.maximum(0.0, sim_j - exp_j) / denominator
    too_large = np.maximum(0.0, exp_j - sim_j) / denominator
    return {
        "reverse_curve_fit": pseudo_huber_rms(error, delta=delta),
        "reverse_current_too_small": pseudo_huber_rms(too_small, delta=delta),
        "reverse_current_too_large": pseudo_huber_rms(too_large, delta=delta),
    }


def _forward_term(
    exp_j: np.ndarray,
    sim_j: np.ndarray,
    transform_scale: float,
    delta: float,
) -> float:
    """Fit quality under forward bias on an asinh-compressed current axis."""
    error = asinh_transform(sim_j, transform_scale) - asinh_transform(
        exp_j, transform_scale
    )
    return pseudo_huber_rms(error, delta=delta)


def _gradient_term(
    voltage: np.ndarray,
    exp_j: np.ndarray,
    sim_j: np.ndarray,
    transform_scale: float,
    window: int,
    delta: float,
) -> float:
    """Agreement in curve shape, via the smoothed gradient of asinh current."""
    smooth_exp = smooth_signal(asinh_transform(exp_j, transform_scale), window)
    smooth_sim = smooth_signal(asinh_transform(sim_j, transform_scale), window)
    grad_exp = np.gradient(smooth_exp, voltage)
    grad_sim = np.gradient(smooth_sim, voltage)
    return pseudo_huber_rms((grad_sim - grad_exp) / safe_rms(grad_exp), delta=delta)


def _anchor_term(
    cfg: dict,
    exp_v: np.ndarray,
    exp_j: np.ndarray,
    sim_v: np.ndarray,
    sim_j: np.ndarray,
    coverage_lo: float,
    coverage_hi: float,
    scale: float,
) -> float:
    """Combined relative error at the configured anchor voltages."""
    anchors = list(cfg["reverse_anchor_voltages"]) + list(
        cfg["forward_anchor_voltages"]
    )
    if not anchors:
        return 0.0

    errors = [
        anchor_error(
            float(anchor),
            exp_v,
            exp_j,
            sim_v,
            sim_j,
            coverage_lo,
            coverage_hi,
            float(cfg["coverage_voltage_tolerance"]),
            scale,
        )
        for anchor in anchors
    ]
    return pseudo_huber_rms(
        np.asarray(errors, dtype=float), delta=float(cfg["pseudo_huber_delta"])
    )
