"""Staging one shared run directory, from twelve processes at once.

Every worker calls ``prepare`` when it starts, so on a cold study all of them
stage simultaneously. Staging copies a file and then rewrites it, which is not
safe to read halfway through: a worker that read a file another had just
truncated used to write the nothing it read straight back, and every
evaluation in the study then failed with exit 90 -- a whole night lost to a
race in four file copies. These checks cover the two defences, the lock around
staging and the atomic write underneath it.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from ddfit.config.schema import SimConfig
from ddfit.simulate import devpar
from ddfit.simulate.workdir import WorkDir

SETUP = """\
** SimSS Simulation Setup:
** version: 5.28

l1 = BHJ.txt                   * parameter file for layer 1
W_L = 4.31                     * eV, work function left electrode
autoTidy = 1                   * rewrite this file after reading it
outputRatio = 1                * write the internal-variable file
"""

LAYER = """\
** SIMsalabim Layer parameters:
** version: 5.28

L = 1e-6                       * m, device length
nkLayer = optical/BHJ.txt      * name of file with n,k values
"""


@pytest.fixture
def case(tmp_path):
    """A data directory holding a setup file, one layer file and its n,k data."""
    data = tmp_path / "data"
    (data / "optical").mkdir(parents=True)
    (data / "simulation_setup.txt").write_text(SETUP, encoding="utf-8")
    (data / "BHJ.txt").write_text(LAYER, encoding="utf-8")
    (data / "optical" / "BHJ.txt").write_text("400 1.8 0.2\n", encoding="utf-8")
    return SimConfig(
        data_dir=data,
        simss_dir=tmp_path / "simss",
        nk_data_dir=data,
        work_dir=tmp_path / "run",
    )


def test_staging_rewrites_the_unsafe_settings(case):
    """``autoTidy`` races between processes and the variable file is not wanted."""
    root = WorkDir(case).prepare()

    values = devpar.read_values(root / "simulation_setup.txt")
    assert values["autoTidy"] == "0"
    assert values["outputRatio"] == "0"


def test_staging_absolutises_the_n_k_path(case):
    """The optical files stay where they are, so the path must survive the move."""
    root = WorkDir(case).prepare()

    nk = devpar.read_values(root / "BHJ.txt")["nkLayer"]
    assert nk.endswith("optical/BHJ.txt")
    assert (case.data_dir / "optical" / "BHJ.txt").exists()
    assert nk != "optical/BHJ.txt"


def test_concurrent_staging_leaves_every_file_intact(case):
    """Twelve stagings at once must produce what one staging produces.

    This is the regression: without the lock the losers of the race read a
    file mid-copy and wrote the empty result back, leaving a two-byte
    ``simulation_setup.txt`` and a study in which nothing could run.
    """
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda _: WorkDir(case).prepare(), range(12)))

    root = WorkDir(case).root
    for name in ("simulation_setup.txt", "BHJ.txt"):
        values = devpar.read_values(root / name)
        assert values, f"{name} was staged empty"
    assert devpar.read_values(root / "simulation_setup.txt")["autoTidy"] == "0"
    assert not (root / ".stage.lock").exists()


def test_a_lock_left_by_a_dead_process_is_taken_over(case, monkeypatch):
    """A crash must not make the run directory permanently unstageable."""
    from ddfit.simulate import workdir

    monkeypatch.setattr(workdir, "LOCK_TIMEOUT", 0.0)
    root = WorkDir(case).root
    root.mkdir(parents=True)
    (root / ".stage.lock").write_text("9999", encoding="utf-8")

    WorkDir(case).prepare()

    assert devpar.read_values(root / "simulation_setup.txt")["autoTidy"] == "0"


def test_a_rewrite_never_leaves_the_file_empty(case):
    """The writer moves a finished file into place rather than truncating."""
    path = case.data_dir / "simulation_setup.txt"
    original = path.read_text(encoding="utf-8")

    devpar.write_values(path, {"W_L": "4.10"})

    assert devpar.read_values(path)["W_L"] == "4.10"
    assert len(path.read_text(encoding="utf-8")) > len(original) - 10
    assert not list(case.data_dir.glob("*.tmp"))
