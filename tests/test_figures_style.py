"""The current axis must not put a corner in a smooth curve.

A symmetric log axis is linear below its threshold and logarithmic above it.
If the threshold lands inside the data, the join shows up as a kink in a
curve that has none, at whatever current the linear region begins — which
reads as a defect in the fit. The threshold therefore goes below everything
being drawn.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from ddfit.figures.style import symlog_current  # noqa: E402


@pytest.fixture
def axes():
    figure, axes = plt.subplots()
    yield axes
    plt.close(figure)


def _linthresh(axes) -> float:
    return axes.yaxis.get_transform().linthresh


def test_the_linear_region_sits_below_the_data(axes):
    """Nothing drawn should land on the linear part of the axis."""
    values = -np.logspace(np.log10(0.59), np.log10(43.0), 40)

    symlog_current(axes, values)

    assert _linthresh(axes) <= np.abs(values).min()


def test_a_curve_through_zero_does_not_stretch_the_axis(axes):
    """An exact zero must not drag the threshold to the floor."""
    values = np.array([-43.0, -1.0, 0.0, 1.0, 80.0])

    symlog_current(axes, values)

    assert _linthresh(axes) >= 80.0 * 1e-4


def test_limits_frame_a_single_sided_curve(axes):
    """A curve that never changes sign should fill the axis, not a corner of it."""
    values = -np.logspace(np.log10(0.59), np.log10(43.0), 40)

    symlog_current(axes, values)
    low, high = axes.get_ylim()

    assert low < values.min() < values.max() < high
    assert high < 0.0, "the axis should not reach up into empty positive space"
    assert low > -200.0, "nor stretch far below the data"


def test_empty_input_is_survivable(axes):
    """A failed simulation gives an empty array; the figure still has to draw."""
    symlog_current(axes, np.array([]))

    assert _linthresh(axes) > 0.0
