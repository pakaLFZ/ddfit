"""Shared building blocks of the JV and EQE losses.

Ported unchanged from the original ``utils/loss_function.py`` so that a loss
computed by this package matches the historical value exactly. The numbers
these produce are what every archived result was scored with; changing them
would silently invalidate comparisons against earlier work.
"""

from __future__ import annotations

import numpy as np

INVALID_PENALTY = 100.0
"""Loss assigned to a simulation that cannot be scored at all."""


def asinh_transform(values: np.ndarray, scale: float) -> np.ndarray:
    """Compress a signed, many-decade quantity onto a comparable scale.

    Parameters
    ----------
    values
        Values to transform, typically current density.
    scale
        Characteristic magnitude; values well below it stay roughly linear.

    Returns
    -------
    numpy.ndarray
    """
    scale = max(float(scale), 1e-12)
    return np.arcsinh(values / scale)


def pseudo_huber_rms(
    errors: np.ndarray,
    weights: np.ndarray | None = None,
    delta: float = 0.1,
) -> float:
    """Root-mean-square error under a pseudo-Huber penalty.

    Quadratic for errors below ``delta`` and linear above it, so a handful of
    badly fitted points cannot dominate the objective.

    Parameters
    ----------
    errors
        Error values.
    weights
        Per-point weights; uniform when omitted.
    delta
        Transition scale between quadratic and linear behaviour.

    Returns
    -------
    float
        Zero for an empty input or non-positive total weight.
    """
    errors = np.asarray(errors, dtype=float)
    if errors.size == 0:
        return 0.0

    delta = max(float(delta), 1e-12)
    weights = (
        np.ones_like(errors, dtype=float)
        if weights is None
        else np.asarray(weights, dtype=float)
    )

    total_weight = float(np.sum(weights))
    if total_weight <= 0:
        return 0.0

    scaled = errors / delta
    rho = delta**2 * (np.sqrt(1.0 + scaled**2) - 1.0)
    return float(np.sqrt(np.sum(weights * (2.0 * rho)) / total_weight))


def safe_rms(values: np.ndarray, eps: float = 1e-12) -> float:
    """Root mean square with a floor, for use as a denominator.

    Parameters
    ----------
    values
        Values to reduce.
    eps
        Floor added to the result.

    Returns
    -------
    float
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return eps
    return float(np.sqrt(np.mean(values**2)) + eps)


def smooth_signal(values: np.ndarray, window: int) -> np.ndarray:
    """Moving average with edge padding and an odd window.

    Parameters
    ----------
    values
        Signal to smooth.
    window
        Requested window length; rounded up to odd and clipped to the signal.

    Returns
    -------
    numpy.ndarray
        Same length as the input; unchanged when too short to smooth.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 3:
        return values.copy()

    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    window = min(window, n if n % 2 == 1 else n - 1)
    if window < 3:
        return values.copy()

    pad = window // 2
    padded = np.pad(values, pad_width=pad, mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid")


def coverage_mask(
    axis: np.ndarray,
    lower: float,
    upper: float,
    tolerance: float,
) -> np.ndarray:
    """Mark the experimental points that the simulation actually spans.

    Parameters
    ----------
    axis
        Experimental axis values, e.g. voltage or wavelength.
    lower, upper
        Range the simulation produced.
    tolerance
        Slack allowed at each end.

    Returns
    -------
    numpy.ndarray
        Boolean mask over ``axis``.
    """
    return (axis >= lower - tolerance) & (axis <= upper + tolerance)


def anchor_error(
    anchor_axis: float,
    exp_axis: np.ndarray,
    exp_values: np.ndarray,
    sim_axis: np.ndarray,
    sim_values: np.ndarray,
    coverage_lo: float,
    coverage_hi: float,
    tolerance: float,
    value_floor: float,
) -> float:
    """Relative error at one nominated position on the curve.

    Anchors pin the fit at physically meaningful points so a curve cannot
    match on average while missing where it matters.

    Parameters
    ----------
    anchor_axis
        Position to compare at.
    exp_axis, exp_values
        Experimental curve.
    sim_axis, sim_values
        Simulated curve.
    coverage_lo, coverage_hi
        Range the simulation produced.
    tolerance
        Slack allowed at each end of the coverage range.
    value_floor
        Added to the denominator so near-zero values do not explode.

    Returns
    -------
    float
        Zero when the anchor lies outside the experimental data, one when the
        simulation failed to reach it, otherwise the relative difference.
    """
    if anchor_axis < exp_axis.min() or anchor_axis > exp_axis.max():
        return 0.0
    if anchor_axis < coverage_lo - tolerance or anchor_axis > coverage_hi + tolerance:
        return 1.0

    exp_anchor = float(np.interp(anchor_axis, exp_axis, exp_values))
    sim_anchor = float(np.interp(anchor_axis, sim_axis, sim_values))
    return abs(sim_anchor - exp_anchor) / (abs(exp_anchor) + value_floor)
