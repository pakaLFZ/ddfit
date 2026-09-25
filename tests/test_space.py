"""The parameter space is where a silent error would do the most damage.

A wrong command-line flag sets nothing and the solver runs happily with the
file's own value; a wrong log transform shifts a whole search. These check the
conversions and the flag construction rather than trusting them.
"""

from __future__ import annotations

import numpy as np
import pytest

from ddfit.config.schema import ParamSpec
from ddfit.space import ParameterSpace

LAYERS = {"ZnO-1": 1, "BHJ": 2, "MoOx": 3}


def spec(key, file="BHJ", lo=1.0, hi=10.0, log=False, **kwargs):
    """Build a ParamSpec with sensible defaults for testing."""
    return ParamSpec(
        key=key,
        file=file,
        param_name=kwargs.pop("param_name", key),
        default=kwargs.pop("default", lo),
        lo=lo,
        hi=hi,
        log=log,
        **kwargs,
    )


def test_linear_and_log_round_trip():
    """Physical to normalised and back must be the identity."""
    space = ParameterSpace(
        (
            spec("linear", lo=3.9, hi=4.5),
            spec("logged", lo=1e-10, hi=3e-8, log=True),
        ),
        LAYERS,
    )
    physical = np.array([4.2, 5e-9])
    recovered = space.to_physical(space.to_normalised(physical))
    assert recovered == pytest.approx(physical, rel=1e-12)


def test_log_scaling_places_the_geometric_mean_at_the_midpoint():
    """A log-scaled parameter must search decades evenly, not values."""
    space = ParameterSpace((spec("x", lo=1e-10, hi=1e-6, log=True),), LAYERS)
    assert float(space.to_physical(np.array([0.5]))[0]) == pytest.approx(1e-8)


def test_layer_parameters_use_the_layer_prefix():
    """A layer parameter must be addressed as -lN.name, not -name.

    Getting this wrong is silent: the solver would use the file's value.
    """
    space = ParameterSpace(
        (
            spec("mu_n", file="BHJ"),
            spec("W_L", file="simulation_setup", lo=3.9, hi=4.5),
            spec("nu", file="ZnO-1", param_name="nu_int_n"),
        ),
        LAYERS,
    )
    flags = [space.cli_flag(s) for s in (space._all)]
    assert flags == ["-l2.mu_n", "-W_L", "-l1.nu_int_n"]


def test_unknown_layer_file_is_rejected_with_a_useful_message():
    """A typo in the 'file' column must fail loudly, naming what exists."""
    space = ParameterSpace((spec("mu_n", file="BJH"),), LAYERS)
    with pytest.raises(KeyError) as info:
        space.cli_flag(space._all[0])
    assert "BJH" in str(info.value)
    assert "BHJ" in str(info.value)


def test_derived_parameter_writes_its_target_not_itself():
    """mu_ratio is searched, but mu_p is what reaches the solver."""
    space = ParameterSpace(
        (
            spec("mu_n", lo=1e-9, hi=1e-7, log=True),
            spec(
                "mu_ratio",
                lo=10.0,
                hi=100.0,
                derive_target="mu_p",
                derive_expr="mu_n * mu_ratio",
            ),
        ),
        LAYERS,
    )
    u = np.array([0.5, 0.0])
    values = space.resolved_values(u)

    assert "BHJ.mu_ratio" not in values
    assert values["BHJ.mu_p"] == pytest.approx(values["BHJ.mu_n"] * 10.0)

    args = space.cli_args(u)
    assert "-l2.mu_p" in args
    assert "-l2.mu_ratio" not in args


def test_parameters_switched_off_are_not_sent_to_the_solver():
    """An 'off' row keeps its file value; it is not overridden."""
    space = ParameterSpace(
        (spec("mu_n"), spec("N_c", role="off")),
        LAYERS,
    )
    assert space.names == ("mu_n",)
    assert "-l2.N_c" not in space.cli_args(np.array([0.5]))


def test_fixed_parameters_are_written_at_their_default():
    """A known value must reach the solver, not merely be left to the file.

    This is the whole point of the distinction: 'off' trusts the device file,
    'fixed' states the value, so a trial's arguments record what was assumed.
    """
    space = ParameterSpace(
        (spec("mu_n"), spec("N_c", role="fixed", default=4.5)),
        LAYERS,
    )
    args = space.cli_args(np.array([0.5]))

    assert space.names == ("mu_n",), "a fixed parameter is not searched"
    assert "-l2.N_c" in args
    assert args[args.index("-l2.N_c") + 1] == "4.500000e+00"
    assert space.fixed_values() == {"BHJ.N_c": 4.5}


def test_fixing_a_parameter_changes_the_trial_key():
    """Two runs that send different arguments must not share a cache entry."""
    searched = ParameterSpace((spec("mu_n"), spec("N_c", role="off")), LAYERS)
    held = ParameterSpace((spec("mu_n"), spec("N_c", role="fixed", default=4.5)), LAYERS)
    assert searched.trial_key(np.array([0.5])) != held.trial_key(np.array([0.5]))


def test_fixed_parameters_still_feed_derive_expressions():
    """A held parameter can still be a factor in a derived one."""
    space = ParameterSpace(
        (
            spec("mu_n", lo=1e-9, hi=1e-7, log=True, role="fixed", default=2e-9),
            spec(
                "mu_ratio",
                lo=10.0,
                hi=100.0,
                derive_target="mu_p",
                derive_expr="mu_n * mu_ratio",
            ),
        ),
        LAYERS,
    )
    values = space.resolved_values(np.array([0.0]))
    assert values["BHJ.mu_p"] == pytest.approx(2e-9 * 10.0)


def test_derived_range_ignores_parameters_held_constant():
    """A fixed input must not widen the range a derived parameter can reach."""
    params = (
        spec("mu_n", lo=1e-9, hi=1e-7, log=True, default=1e-9),
        spec(
            "mu_ratio",
            lo=10.0,
            hi=100.0,
            role="fixed",
            default=30.0,
            derive_target="mu_p",
            derive_expr="mu_n * mu_ratio",
        ),
    )
    bounds = ParameterSpace(params, LAYERS).resolved_bounds()

    # mu_p spans mu_n's two decades at the one fixed ratio, not both ratios.
    assert bounds["BHJ.mu_p"][0] == pytest.approx(1e-9 * 30.0)
    assert bounds["BHJ.mu_p"][1] == pytest.approx(1e-7 * 30.0)


def test_trial_key_depends_only_on_solver_input():
    """Two points producing identical solver arguments share a cache entry."""
    space = ParameterSpace((spec("mu_n", lo=1.0, hi=10.0),), LAYERS)
    # The value format keeps six decimal places, so these round identically.
    a = space.trial_key(np.array([0.3333333333]))
    b = space.trial_key(np.array([0.33333333331]))
    assert a == b
    assert a != space.trial_key(np.array([0.4]))


def test_argument_order_is_stable():
    """Stable ordering is what makes the content hash reproducible."""
    space = ParameterSpace(
        (spec("z_param"), spec("a_param"), spec("m_param")), LAYERS
    )
    u = np.array([0.1, 0.2, 0.3])
    assert space.cli_args(u) == space.cli_args(u)
    flags = space.cli_args(u)[::2]
    assert flags == sorted(flags)


def test_log_bounds_must_be_positive():
    """A log-scaled parameter with a zero bound is a configuration error."""
    with pytest.raises(ValueError, match="positive bounds"):
        ParameterSpace((spec("x", lo=0.0, hi=10.0, log=True),), LAYERS)


def test_batch_conversion_matches_single_conversion():
    """Vectorised conversion must agree with converting one point at a time."""
    space = ParameterSpace(
        (spec("a", lo=1.0, hi=5.0), spec("b", lo=1e-9, hi=1e-5, log=True)),
        LAYERS,
    )
    batch = np.array([[0.0, 0.0], [0.25, 0.5], [1.0, 1.0]])
    stacked = space.to_physical(batch)
    for row, point in enumerate(batch):
        assert stacked[row] == pytest.approx(space.to_physical(point))
