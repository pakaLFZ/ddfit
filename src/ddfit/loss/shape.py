"""Matching the S-kink, rather than averaging it away.

Thick organic devices with imbalanced mobilities show an S-shaped JV curve:
between the maximum power point and open circuit the current stalls, then
rises again. The kink is not cosmetic. It is the signature of space charge
building where the slow carrier accumulates, which is the same physics that
produces charge collection narrowing, so a parameter set that reproduces the
current but not the kink has not reproduced the device.

A pointwise fit will not insist on it. The kink occupies a small part of the
sweep and contributes little to an average error, so an optimiser can score
well while drawing a smooth curve straight through it — and will, because
smooth curves are easier to reach.

These terms measure the kink directly: where the current stalls, how hard it
stalls, and whether the curvature changes sign in the same place. They are
expressed as relative differences so a device with no kink and a simulation
with no kink agree at zero, and a simulation that invents one is penalised.
"""

from __future__ import annotations

import numpy as np

from ddfit.loss.primitives import asinh_transform, smooth_signal

MIN_POINTS = 7
POSITION_SCALE_V = 0.25
"""Voltage difference in the stall position counted as a full unit of error."""


def stall_features(
    voltage: np.ndarray,
    current: np.ndarray,
    transform_scale: float = 1.0,
    window: int = 5,
) -> dict[str, float]:
    """Locate and measure the stall in a JV curve.

    The S-kink appears as a local minimum of the slope on an asinh-compressed
    current axis: the curve flattens, then steepens again towards open
    circuit. The depth of that minimum relative to the surrounding slope says
    how pronounced the kink is.

    Parameters
    ----------
    voltage
        Voltages, ascending.
    current
        Current density at those voltages, in A/m^2.
    transform_scale
        Scale of the asinh compression.
    window
        Smoothing window applied before differentiating.

    Returns
    -------
    dict[str, float]
        ``position`` (volts), ``depth`` (dimensionless, zero when there is no
        stall) and ``slope`` (the slope at the stall). All NaN when the curve
        is too short to measure.
    """
    voltage = np.asarray(voltage, dtype=float)
    current = np.asarray(current, dtype=float)
    if voltage.size < MIN_POINTS:
        return {"position": np.nan, "depth": np.nan, "slope": np.nan}

    # Measured on the current itself, scaled to its own range, rather than on
    # a compressed axis. An asinh axis is right for comparing curves that span
    # decades, but it turns dJ/dV into (dJ/dV)/J, which spikes wherever the
    # current crosses zero and buries the stall under that spike. The S-kink
    # is a feature of the current, so it is measured there.
    scale = float(np.max(np.abs(current)))
    if not np.isfinite(scale) or scale <= 0:
        return {"position": np.nan, "depth": np.nan, "slope": np.nan}

    smoothed = smooth_signal(current / scale, window)
    slope = np.gradient(smoothed, voltage)

    # Ignore the ends: a boundary point is not an interior stall.
    interior = slice(2, -2)
    inner_slope = slope[interior]
    inner_voltage = voltage[interior]
    if inner_slope.size < 3:
        return {"position": np.nan, "depth": np.nan, "slope": np.nan}

    best = _deepest_dip(inner_slope)
    if best is None:
        # No dip between two rises: an ordinary curve whose slope climbs and
        # then falls has no stall, however low its slope gets at the ends.
        index = int(np.argmin(inner_slope))
        return {
            "position": float(inner_voltage[index]),
            "depth": 0.0,
            "slope": float(inner_slope[index]),
        }

    index, depth = best
    return {
        "position": float(inner_voltage[index]),
        "depth": depth,
        "slope": float(inner_slope[index]),
    }


def _deepest_dip(slope: np.ndarray) -> tuple[int, float] | None:
    """Find the most pronounced local minimum that sits between two rises.

    The distinction this draws is the whole test. A stall is a dip *between*
    two peaks: the current slows, then speeds up again. The lowest slope on a
    curve is usually not that — it is the flat approach at one end — and
    taking a global minimum would report every ordinary curve as kinked.

    Parameters
    ----------
    slope
        Slope samples across the region of interest.

    Returns
    -------
    tuple[int, float] or None
        Index and depth of the deepest qualifying dip, or None when the slope
        never dips between two rises. Depth is measured against the smaller
        of the two flanking peaks, so a dip only counts when both sides
        genuinely rise above it.
    """
    best: tuple[int, float] | None = None
    for index in range(1, slope.size - 1):
        if slope[index] > slope[index - 1] or slope[index] > slope[index + 1]:
            continue
        shoulder = min(float(np.max(slope[:index])), float(np.max(slope[index + 1 :])))
        if shoulder <= 0:
            continue
        depth = float(np.clip((shoulder - slope[index]) / shoulder, 0.0, 1.0))
        if best is None or depth > best[1]:
            best = (index, depth)
    return best


def s_shape_error(
    exp_v: np.ndarray,
    exp_j: np.ndarray,
    sim_v: np.ndarray,
    sim_j: np.ndarray,
    v_min: float,
    transform_scale: float = 1.0,
    window: int = 5,
) -> float:
    """Relative disagreement in the S-kink between two curves.

    Parameters
    ----------
    exp_v, exp_j
        Experimental curve.
    sim_v, sim_j
        Simulated curve, interpolated onto the experimental voltages.
    v_min
        Only voltages at or above this are considered. The kink lives between
        the maximum power point and open circuit, so the reverse-bias plateau
        is excluded.
    transform_scale
        Scale of the asinh compression.
    window
        Smoothing window.

    Returns
    -------
    float
        Zero when both curves agree about the kink, including when neither
        has one. Rises towards one as they disagree about its depth or
        position.
    """
    exp_v = np.asarray(exp_v, dtype=float)
    mask = exp_v >= float(v_min)
    if np.count_nonzero(mask) < MIN_POINTS:
        return 0.0

    voltage = exp_v[mask]
    experiment = np.asarray(exp_j, dtype=float)[mask]
    simulated = np.interp(voltage, np.asarray(sim_v, dtype=float),
                          np.asarray(sim_j, dtype=float))

    exp_features = stall_features(voltage, experiment, transform_scale, window)
    sim_features = stall_features(voltage, simulated, transform_scale, window)
    if not np.isfinite(exp_features["depth"]) or not np.isfinite(sim_features["depth"]):
        return 0.0

    depth_error = abs(exp_features["depth"] - sim_features["depth"])

    # Only ask where the stall is if the measurement actually has one;
    # otherwise the position of a non-existent feature is meaningless.
    position_error = 0.0
    if exp_features["depth"] > 0.05 and sim_features["depth"] > 0.05:
        offset = abs(exp_features["position"] - sim_features["position"])
        position_error = float(min(offset / POSITION_SCALE_V, 1.0))

    return float(np.clip(0.6 * depth_error + 0.4 * position_error, 0.0, 1.0))


def curvature_error(
    exp_v: np.ndarray,
    exp_j: np.ndarray,
    sim_v: np.ndarray,
    sim_j: np.ndarray,
    v_min: float,
    transform_scale: float = 1.0,
    window: int = 5,
) -> float:
    """Disagreement in where the curve bends, over the forward region.

    Complements :func:`s_shape_error`. That one measures a single feature;
    this one asks whether the curvature has the same sign at the same
    voltages, which catches a simulation that bends the right amount in the
    wrong places.

    Parameters
    ----------
    exp_v, exp_j
        Experimental curve.
    sim_v, sim_j
        Simulated curve.
    v_min
        Lower voltage bound of the comparison.
    transform_scale
        Scale of the asinh compression.
    window
        Smoothing window.

    Returns
    -------
    float
        Fraction of the compared region where the curvature signs disagree,
        from zero to one.
    """
    exp_v = np.asarray(exp_v, dtype=float)
    mask = exp_v >= float(v_min)
    if np.count_nonzero(mask) < MIN_POINTS:
        return 0.0

    voltage = exp_v[mask]
    experiment = np.asarray(exp_j, dtype=float)[mask]
    simulated = np.interp(voltage, np.asarray(sim_v, dtype=float),
                          np.asarray(sim_j, dtype=float))

    exp_curvature = _curvature(voltage, experiment, transform_scale, window)
    sim_curvature = _curvature(voltage, simulated, transform_scale, window)

    scale = np.maximum(np.abs(exp_curvature).max(), 1e-12)
    significant = np.abs(exp_curvature) > 0.05 * scale
    if not significant.any():
        return 0.0

    disagree = np.sign(exp_curvature[significant]) != np.sign(
        sim_curvature[significant]
    )
    return float(np.count_nonzero(disagree) / np.count_nonzero(significant))


def _curvature(
    voltage: np.ndarray,
    current: np.ndarray,
    transform_scale: float,
    window: int,
) -> np.ndarray:
    """Second derivative of asinh current with respect to voltage."""
    transformed = smooth_signal(asinh_transform(current, transform_scale), window)
    return np.gradient(np.gradient(transformed, voltage), voltage)
