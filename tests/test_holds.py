"""Holding parameters constant: the roles, the overrides, the cache guard.

The failure this guards against is quiet rather than loud. A parameter that
was meant to be pinned at a measured value but is instead left to the device
file produces a perfectly plausible fit to the wrong question, and nothing in
the output says so. These check that a held value reaches the solver, that it
is recorded, and that its trials cannot be mixed with trials from a different
search space.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ddfit.config import overrides
from ddfit.config.loader import ConfigError, load_params, validate
from ddfit.config.schema import ROLE_FIT, ROLE_FIXED, ROLE_OFF, ParamSpec, StudyConfig
from ddfit.config.schema import JvConfig, SimConfig
from ddfit.space import ParameterSpace
from ddfit.store.store import StoreError, TrialStore, suggest_store_path

LAYERS = {"BHJ": 2}

HEADER = "key,file,param_name,default,min,max,log,derive_target,derive_expr,role,unit\n"


def write_params(tmp_path, body: str):
    """Write a params.csv and return its path."""
    path = tmp_path / "params.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def make_config(params, tmp_path):
    """Build a minimal StudyConfig around a set of parameter specs."""
    return StudyConfig(
        name="test",
        root=tmp_path,
        params=tuple(params),
        sim=SimConfig(
            data_dir=tmp_path, simss_dir=tmp_path, nk_data_dir=tmp_path,
            work_dir=tmp_path,
        ),
        jv=JvConfig(v_min=-2.0, v_max=1.2, v_step=0.05),
        eqe=None,
        opt=None,
        analyse=None,
        store_path=tmp_path / "trials.db",
        output_dir=tmp_path,
    )


def spec(key, role=ROLE_FIT, default=2.0, **kwargs):
    """Build a ParamSpec for testing."""
    return ParamSpec(
        key=key, file="BHJ", param_name=key, default=default,
        lo=kwargs.pop("lo", 1.0), hi=kwargs.pop("hi", 10.0),
        log=kwargs.pop("log", False), role=role, **kwargs,
    )


# -- the role column -------------------------------------------------------


def test_role_column_accepts_the_words_people_actually_type(tmp_path):
    """A spreadsheet is edited by hand, so several spellings are accepted."""
    path = write_params(
        tmp_path,
        "a,BHJ,,2,1,10,false,,,fit,\n"
        "b,BHJ,,2,1,10,false,,,constant,\n"
        "c,BHJ,,2,1,10,false,,,skip,\n",
    )
    roles = {p.key: p.role for p in load_params(path)}
    assert roles == {"a": ROLE_FIT, "b": ROLE_FIXED, "c": ROLE_OFF}


def test_unknown_role_is_refused_with_the_accepted_words(tmp_path):
    """A typo in this column would silently change what the study fits."""
    path = write_params(tmp_path, "a,BHJ,,2,1,10,false,,,maybe,\n")
    with pytest.raises(ConfigError, match="not recognised"):
        load_params(path)


def test_legacy_active_column_still_means_what_it_meant(tmp_path):
    """Old studies must not change behaviour by being reloaded.

    ``active=0`` never wrote the parameter, so it maps to ``off`` rather than
    to ``fixed``; mapping it to ``fixed`` would start sending forty extra
    flags to the solver for every scaffolded study.
    """
    path = tmp_path / "legacy.csv"
    path.write_text(
        "key,file,param_name,default,min,max,log,derive_target,derive_expr,active,unit\n"
        "a,BHJ,,2,1,10,false,,,1,\n"
        "b,BHJ,,2,1,10,false,,,0,\n",
        encoding="utf-8",
    )
    roles = {p.key: p.role for p in load_params(path)}
    assert roles == {"a": ROLE_FIT, "b": ROLE_OFF}


# -- applying overrides ----------------------------------------------------


def test_parse_holds_reads_names_and_values():
    """``--fix mu_n=1e-8`` and a bare ``--fix W_L`` are both valid."""
    assert overrides.parse_holds(["mu_n=1e-8", "W_L"]) == {"mu_n": 1e-8, "W_L": None}


def test_parse_holds_rejects_a_non_numeric_value():
    """A mistyped value must fail before any simulation runs."""
    with pytest.raises(ValueError, match="not a number"):
        overrides.parse_holds(["mu_n=fast"])


def test_fix_pins_the_value_and_shrinks_the_search(tmp_path):
    """Fixing removes the parameter from the search and sets its value."""
    config = make_config([spec("a"), spec("b")], tmp_path)
    held = overrides.apply(config, fix={"b": 7.0})

    assert config.dim == 2, "the original configuration is untouched"
    assert held.dim == 1
    assert held.param("b").role == ROLE_FIXED
    assert held.param("b").default == 7.0
    assert held.param("b").hi == 10.0, "bounds survive so freeing needs no edit"


def test_free_returns_a_parameter_to_the_search(tmp_path):
    """A parameter held in the table can be freed without editing it."""
    config = make_config([spec("a"), spec("b", role=ROLE_FIXED)], tmp_path)
    assert config.dim == 1
    assert overrides.apply(config, free={"b": None}).dim == 2


def test_unknown_parameter_names_the_closest_match(tmp_path):
    """The usual cause is a typo, so the message should point at it."""
    config = make_config([spec("mu_n"), spec("mu_ratio")], tmp_path)
    with pytest.raises(KeyError, match="mu_n"):
        overrides.apply(config, fix={"mu_nn": None})


def test_fixing_everything_is_refused(tmp_path):
    """A study with nothing left to fit is a mistake, not an empty search."""
    config = make_config([spec("a"), spec("b")], tmp_path)
    with pytest.raises(ConfigError, match="nothing left to fit"):
        overrides.apply(config, fix={"a": None, "b": None})


def test_derive_expression_may_not_depend_on_an_unwritten_parameter(tmp_path):
    """The expression would use the CSV default; the solver would not.

    Those two agree only by luck. Refusing is better than a fit whose
    mobility ratio silently means something other than it says.
    """
    params = [
        spec("mu_n", role=ROLE_OFF),
        spec("mu_ratio", derive_target="mu_p", derive_expr="mu_n * mu_ratio"),
    ]
    config = make_config(params, tmp_path)
    with pytest.raises(ConfigError, match="role 'off'"):
        validate(config)


# -- the cache guard -------------------------------------------------------


def test_store_refuses_trials_from_a_different_search_space(tmp_path):
    """Coordinate vectors mean whatever the store's parameter list says.

    Appending trials from a smaller search space would leave rows whose
    columns are different quantities, and a later clustering would compare
    them without complaint.
    """
    path = tmp_path / "trials.db"
    TrialStore(path, param_names=("a", "b", "c")).close()

    with pytest.raises(StoreError, match="different set of fitted"):
        TrialStore(path, param_names=("a", "b"))


def test_store_error_names_a_usable_alternative(tmp_path):
    """The message has to say what to do, not only what went wrong."""
    path = tmp_path / "trials.db"
    TrialStore(path, param_names=("a", "b", "c")).close()
    with pytest.raises(StoreError) as info:
        TrialStore(path, param_names=("a", "b"))

    assert "--store" in str(info.value)
    assert "no longer fitted: c" in str(info.value)


def test_suggested_store_path_is_stable_for_the_same_parameters(tmp_path):
    """Re-running a constrained study must reuse its cache, not start a third."""
    base = tmp_path / "trials.db"
    first = suggest_store_path(base, ("a", "b"))
    assert first == suggest_store_path(base, ("a", "b"))
    assert first != suggest_store_path(base, ("a", "c"))
    assert first.parent == base.parent and first.suffix == ".db"


def test_reopening_with_the_same_parameters_is_allowed(tmp_path):
    """The guard must not obstruct the ordinary case of resuming a run."""
    path = tmp_path / "trials.db"
    TrialStore(path, param_names=("a", "b")).close()
    store = TrialStore(path, param_names=("a", "b"))
    store.close()


# -- end to end through the space -----------------------------------------


def test_a_fixed_value_reaches_the_command_line(tmp_path):
    """The behaviour the whole feature exists for."""
    config = make_config([spec("mu_n"), spec("N_c", default=1.5)], tmp_path)
    held = overrides.apply(config, fix={"N_c": 3.25})
    space = ParameterSpace(held.params, LAYERS)

    args = space.cli_args(np.zeros(space.dim))
    assert args[args.index("-l2.N_c") + 1] == "3.250000e+00"
    assert space.fixed_values() == {"BHJ.N_c": 3.25}


# -- the notebook-facing surface -------------------------------------------


def test_the_pieces_are_importable_from_the_package_root():
    """A notebook should not have to know the internal module layout."""
    import ddfit

    for name in (
        "Study", "ROLE_FIT", "ROLE_FIXED", "ROLE_OFF",
        "parse_holds", "apply_overrides", "suggest_store_path",
    ):
        assert hasattr(ddfit, name), name
        assert name in ddfit.__all__, name


def test_root_exports_are_not_divergent_copies():
    """The convenience name must be the function itself, not a reimplementation."""
    import ddfit
    from ddfit.config import overrides as module

    assert ddfit.parse_holds is module.parse_holds
    assert ddfit.apply_overrides is module.apply


def test_study_html_repr_states_what_is_held(tmp_path):
    """A constrained study and a free one must not look alike in a notebook."""
    from ddfit.constraining import summary_html

    class FakeStudy:
        config = make_config(
            [spec("a"), spec("b", role=ROLE_FIXED, default=7.0)], tmp_path
        )
        space = type("S", (), {"dim": 1})()
        units = type("U", (), {"of": lambda self, key: "m^2/Vs"})()
        store_path = tmp_path / "trials.db"

    html = summary_html(FakeStudy())
    assert "Held constant (1)" in html
    assert "7.0000e+00" in html
    assert "m^2/Vs" in html


def test_html_repr_says_so_when_nothing_is_held(tmp_path):
    """Silence would read as 'not applicable' rather than 'nothing assumed'."""
    from ddfit.constraining import summary_html

    class FakeStudy:
        config = make_config([spec("a"), spec("b")], tmp_path)
        space = type("S", (), {"dim": 2})()
        units = type("U", (), {"of": lambda self, key: ""})()
        store_path = tmp_path / "trials.db"

    assert "Nothing held constant" in summary_html(FakeStudy())


def test_html_repr_never_raises():
    """A repr that throws makes the object unusable in a notebook."""
    from ddfit.constraining import summary_html

    class Broken:
        @property
        def config(self):
            raise RuntimeError("device files are missing")

    assert "<pre>" in summary_html(Broken())


@pytest.mark.parametrize(
    "form",
    [
        ["mu_n=1e-8", "W_L"],
        ("mu_n=1e-8", "W_L"),
        {"mu_n": 1e-8, "W_L": None},
        [["mu_n=1e-8"], {"W_L": None}],
        [{"mu_n": 1e-8}, "W_L"],
    ],
)
def test_parse_holds_accepts_every_natural_spelling(form):
    """The same request arrives from a CLI, a notebook and a script.

    A list passed as one positional argument used to be read as a single
    parameter name, which failed with a message about the whole list rather
    than about anything the caller had done wrong.
    """
    assert overrides.parse_holds(form) == {"mu_n": 1e-8, "W_L": None}


def test_parse_holds_refuses_input_that_cannot_name_a_parameter():
    """Silently ignoring it would mean the parameter was never held."""
    with pytest.raises(ValueError, match="cannot read"):
        overrides.parse_holds(42)


def test_keyword_values_win_over_positional_ones(tmp_path):
    """``fix("mu_n=1", mu_n=2)`` should take the more explicit of the two."""
    holds = {
        **overrides.parse_holds(["mu_n=1"]),
        **overrides.parse_holds({"mu_n": 2.0}),
    }
    assert holds == {"mu_n": 2.0}


# -- named lists of measured values ----------------------------------------


def test_a_known_group_can_be_a_table_or_a_list_of_names(tmp_path):
    """Both spellings occur naturally, so both are read.

    A table records what was measured; a list says "hold these wherever the
    parameter table already puts them", which is what you want when the
    defaults came from the device files in the first place.
    """
    config = make_config(
        [spec("mu_n"), spec("W_L"), spec("L")],
        tmp_path,
    )
    config = replace(
        config,
        known_groups={
            "sclc": {"mu_n": 8.1e-10},
            "measured": ["W_L", "L"],
        },
    )
    assert overrides.resolve_known(config, "sclc") == {"mu_n": 8.1e-10}
    assert overrides.resolve_known(config, ["measured"]) == {"W_L": None, "L": None}
    assert overrides.resolve_known(config, None) == {}


def test_several_known_groups_combine(tmp_path):
    """Measured values accumulate rather than replacing one another."""
    config = replace(
        make_config([spec("mu_n"), spec("W_L")], tmp_path),
        known_groups={"a": {"mu_n": 1e-9}, "b": {"W_L": 4.3}},
    )
    assert overrides.resolve_known(config, ["a", "b"]) == {"mu_n": 1e-9, "W_L": 4.3}


def test_an_unknown_group_lists_the_ones_that_exist(tmp_path):
    """The whole point of naming a set is not having to remember its name."""
    config = replace(
        make_config([spec("mu_n")], tmp_path),
        known_groups={"sclc": {"mu_n": 1e-9}},
    )
    with pytest.raises(KeyError, match="available: sclc"):
        overrides.resolve_known(config, "scl")


def test_a_derived_parameter_says_which_row_writes_it(tmp_path):
    """Asking for mu_p when the table fits mu_ratio is a natural mistake.

    The answer is precise and worth giving: name the row that decides it,
    rather than offering the nearest-looking key.
    """
    config = make_config(
        [spec("mu_n"), spec("mu_ratio", derive_target="mu_p", derive_expr="mu_n * mu_ratio")],
        tmp_path,
    )
    with pytest.raises(KeyError, match="written by 'mu_ratio'"):
        config.param("mu_p")
