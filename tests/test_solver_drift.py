"""Surviving a SIMsalabim update.

The solver changes often -- roughly fifteen to thirty-five version bumps a
year -- and most of those change nothing about the parameters. The failure
that matters is therefore not a wrong answer but a wasted night: every
evaluation failing identically while the explanation goes unread. These
checks cover the three things that turn that into one line before anything
runs: reading the solver's version, noticing files stamped for another build,
and rejecting parameter names this build does not accept.

Nothing here invokes the solver, so it all runs on a machine with no
SIMsalabim build at all.
"""

from __future__ import annotations

import pytest

from ddfit.config.schema import ROLE_FIT, ROLE_FIXED, ParamSpec, StudyConfig
from ddfit.config.schema import EqeConfig, JvConfig, SimConfig
from ddfit.simulate import version as solver_version
from ddfit.simulate.manifest import Manifest, rejected_parameters
from ddfit.simulate.results import (
    EXIT_BAD_PARAM_FILE,
    EXIT_INVALID_CLI,
    STATUS_FAILED,
    STATUS_INVALID,
    classify_exit,
    solver_message,
)
from ddfit.upgrade import BUILT_IN_RENAMES, plan, scrape_renames

SETUP = """\
* SIMsalabim setup file
** version: 5.28

l1 = ZnO.txt                  * parameter file for layer 1
l2 = BHJ.txt                  * parameter file for layer 2
T = 295                       * K, temperature
W_L = 4.31                    * eV, work function left
"""

LAYER = """\
* layer file
** version: 5.28

L = 1e-6                      * m, thickness
mu_n = 5e-10                  * m^2/Vs, electron mobility
N_t_bulk = 1e20               * m^-3, bulk trap density
"""


@pytest.fixture
def data_dir(tmp_path):
    """A minimal but realistic set of device parameter files."""
    (tmp_path / "simulation_setup.txt").write_text(SETUP, encoding="utf-8")
    (tmp_path / "BHJ.txt").write_text(LAYER, encoding="utf-8")
    (tmp_path / "ZnO.txt").write_text(LAYER, encoding="utf-8")
    return tmp_path


def make_config(data_dir, params, eqe_enabled=False, extra_cli=None):
    """Build a StudyConfig pointing at a directory of parameter files."""
    return StudyConfig(
        name="test",
        root=data_dir,
        params=tuple(params),
        sim=SimConfig(
            data_dir=data_dir, simss_dir=data_dir, nk_data_dir=data_dir,
            work_dir=data_dir, extra_cli=dict(extra_cli or {}),
        ),
        jv=JvConfig(v_min=-2.0, v_max=1.2, v_step=0.05),
        eqe=EqeConfig(enabled=eqe_enabled),
        opt=None,
        analyse=None,
        store_path=data_dir / "trials.db",
        output_dir=data_dir,
    )


def spec(key, file="BHJ", role=ROLE_FIT, **kwargs):
    """Build a ParamSpec addressed at a file."""
    return ParamSpec(
        key=key, file=file, param_name=kwargs.pop("param_name", key),
        default=1.0, lo=0.1, hi=10.0, log=False, role=role, **kwargs,
    )


# -- reading versions ------------------------------------------------------


def test_the_version_stamp_is_read_from_a_parameter_file(data_dir):
    """Every SIMsalabim input file carries its version on a comment line."""
    assert solver_version.file_version(data_dir / "BHJ.txt") == "5.28"
    assert solver_version.file_versions(data_dir) == {
        "BHJ.txt": "5.28",
        "ZnO.txt": "5.28",
        "simulation_setup.txt": "5.28",
    }


def test_a_missing_solver_is_not_an_error(tmp_path):
    """Stored results must stay readable where there is no solver to probe."""
    assert solver_version.solver_version(tmp_path / "nothing.exe") is None


def test_a_stale_stamp_is_reported_against_the_solver(data_dir):
    """This is exactly what the solver refuses to run, so it is caught first."""
    (data_dir / "BHJ.txt").write_text(
        LAYER.replace("5.28", "5.27"), encoding="utf-8"
    )
    problems = solver_version.mismatches("5.28", solver_version.file_versions(data_dir))
    assert problems == ["BHJ.txt is stamped 5.27, solver is 5.28"]


def test_nothing_is_concluded_when_the_solver_version_is_unknown(data_dir):
    """An unreadable binary must not turn every file into a false problem."""
    assert solver_version.mismatches(None, solver_version.file_versions(data_dir)) == []


# -- exit codes ------------------------------------------------------------


def test_an_unreadable_parameter_file_condemns_the_study_not_the_trial():
    """Without this, a solver update becomes a search that silently finds nothing.

    Exit 90 does not depend on the values being tried, so recording it as an
    ordinary failed trial means every evaluation fails identically and the run
    ends by reporting that nothing fitted.
    """
    assert classify_exit(EXIT_BAD_PARAM_FILE, (0, 95)) == STATUS_INVALID
    assert classify_exit(EXIT_INVALID_CLI, (0, 95)) == STATUS_INVALID
    # 91 means the sampled parameters were unphysical, which is a normal
    # outcome of searching and must stay recoverable.
    assert classify_exit(91, (0, 95)) == STATUS_FAILED


def test_the_solvers_own_explanation_is_recovered_from_stdout():
    """SIMsalabim reports errors on stdout, after a fixed sentinel."""
    stdout = (
        "Welcome to SimSS version 5.28.\n"
        "Reading parameters of layer 1 from file ZnO.txt\n"
        "Program will be terminated.\n"
        "Version of SIMsalabim and simulation_setup.txt do not match.\n"
    )
    assert "do not match" in solver_message(stdout)
    assert "Welcome" not in solver_message(stdout)
    assert solver_message("no sentinel here") == ""


# -- the accepted-name manifest --------------------------------------------


def test_the_manifest_is_read_from_the_device_files(data_dir):
    """The files enumerate what the binary accepts; there is no other schema."""
    manifest = Manifest.from_data_dir(data_dir)
    assert manifest.accepts("BHJ", "mu_n")
    assert manifest.accepts("simulation_setup", "W_L")
    assert not manifest.accepts("BHJ", "mun_0")


def test_an_unreadable_manifest_blocks_nothing(tmp_path):
    """A study with no device files to hand must still open."""
    manifest = Manifest.from_data_dir(tmp_path)
    assert not manifest
    assert manifest.accepts("BHJ", "anything at all")


def test_a_renamed_parameter_is_caught_before_the_solver_sees_it(data_dir):
    """The failure this replaces is exit 92, which does not say which flag."""
    config = make_config(data_dir, [spec("mu_n", param_name="mun_0")])
    problems = rejected_parameters(config)
    assert len(problems) == 1
    assert "mun_0" in problems[0].message


def test_a_parameter_addressed_to_the_wrong_layer_says_so(data_dir):
    """Misfiling a real name is as common as misspelling one."""
    config = make_config(data_dir, [spec("W_L", file="BHJ")])
    problems = rejected_parameters(config)
    assert "exists in simulation_setup" in problems[0].advice


def test_a_held_parameter_is_checked_too(data_dir):
    """A held name is sent to the solver like any other, and fails like one."""
    config = make_config(data_dir, [spec("mu_n", param_name="mun_0", role=ROLE_FIXED)])
    assert rejected_parameters(config)


def test_a_flag_ddfit_already_sends_is_a_collision(data_dir):
    """Passing the same flag twice is rejected with exit code 92."""
    config = make_config(data_dir, [spec("T", file="simulation_setup")], extra_cli={"Vmin": "-1"})
    problems = rejected_parameters(config)
    assert any("Vmin" in problem.message for problem in problems)


def test_g_frac_is_only_a_collision_once_eqe_is_on(data_dir):
    """It is an ordinary fitted JV parameter until monochromatic runs set it.

    Flagging it unconditionally made the package's own worked example fail
    its checks, which is the shape of a rule that is too eager.
    """
    (data_dir / "simulation_setup.txt").write_text(
        SETUP + "G_frac = 1.0                  * relative generation rate\n",
        encoding="utf-8",
    )
    params = [spec("G_frac", file="simulation_setup")]

    assert rejected_parameters(make_config(data_dir, params)) == []
    assert rejected_parameters(make_config(data_dir, params, eqe_enabled=True))


# -- upgrading -------------------------------------------------------------


def test_the_rename_map_covers_the_5_02_renaming(data_dir):
    """Version 5.02 renamed the whole parameter set in one step."""
    assert BUILT_IN_RENAMES["mun_0"] == "mu_n"
    assert BUILT_IN_RENAMES["Bulk_tr"] == "N_t_bulk"
    assert BUILT_IN_RENAMES["CB"] == "E_c"


def test_a_rename_is_named_rather_than_merely_noticed(data_dir):
    """Fuzzy matching cannot get from Bulk_tr to N_t_bulk; the map can."""
    config = make_config(data_dir, [spec("N_t_bulk", param_name="Bulk_tr")])
    report = plan(config)
    assert [c.new for c in report.changes] == ["N_t_bulk"]
    assert report.can_apply


def test_an_unknown_name_is_not_guessed_at(data_dir):
    """A wrong claim about a rename is worse than admitting ignorance."""
    config = make_config(data_dir, [spec("zzz", param_name="zzz")])
    report = plan(config)
    assert report.changes[0].new == ""
    assert not report.can_apply


def test_ambiguous_rename_chains_are_dropped(tmp_path):
    """A name that is both a source and a target has an order-dependent result.

    SIMsalabim's Updater applies substitutions in sequence, so ``a -> b``
    followed by ``b -> c`` does not mean ``a -> b``. Reporting it as such
    would put a confidently wrong name in someone's parameter table.
    """
    source = tmp_path / "Updater.pas"
    source.write_text(
        "buffer:=StringReplace(buffer, 'nu_int', 'nu_int_p',[rfReplaceAll]);\n"
        "buffer:=StringReplace(buffer, 'nu_int_p', 'nu_int_n',[rfReplaceAll]);\n"
        "buffer:=StringReplace(buffer, 'Bulk_tr', 'N_t_bulk',[rfReplaceAll]);\n",
        encoding="utf-8",
    )
    scraped = scrape_renames(source)
    assert scraped == {"Bulk_tr": "N_t_bulk"}


def test_a_partial_rewrite_is_refused(data_dir):
    """Half-renamed, a parameter table matches no solver at all."""
    from ddfit.upgrade import apply

    config = make_config(
        data_dir,
        [spec("N_t_bulk", param_name="Bulk_tr"), spec("zzz", param_name="zzz")],
    )
    with pytest.raises(ValueError, match="no replacement known"):
        apply(config, plan(config))
