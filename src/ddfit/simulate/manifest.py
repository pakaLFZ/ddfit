"""What parameter names will this SIMsalabim build actually accept?

The solver is strict about its command line and permissive about its files.
An unknown ``-flag`` halts the run with exit code 92 and the unhelpful message
*the command line contains invalid arguments*, which does not say which one;
an unknown ``key = value`` line inside a parameter file is ignored in silence.
So a renamed parameter is caught, but only at the last possible moment and
without naming itself.

It need not be. Every key present in ``simulation_setup.txt`` and the layer
files is a valid command-line override name — measured by sending all 191 of
them back to a 5.28 build, none rejected — and nothing else is. The staged
device files are therefore a complete, version-accurate manifest of what this
particular binary accepts, and a study's parameter table can be checked
against it before anything is simulated.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path

from ddfit.config.schema import SETUP_FILE_KEY, ParamSpec, StudyConfig
from ddfit.simulate import devpar

RESERVED = frozenset(
    {
        # Output redirection and its suppression, from WorkDir.output_args.
        "JVFile",
        "scParsFile",
        "logFile",
        "varFile",
        "outputRatio",
        # The voltage sweep, from JvSimulator.sweep_args.
        "Vmin",
        "Vmax",
        "Vstep",
        # The solver's own run-time guard, from SimssRunner.
        "timeout",
    }
)
"""Names this package sends on every run.

Passing any flag twice is rejected with exit code 92, so a study that puts one
of these in ``params.csv`` or ``sim.extra_cli`` fails every run for a reason
that looks nothing like its cause.
"""

RESERVED_EQE = frozenset({"spectrum", "lambda_min", "lambda_max", "G_frac"})
"""Names sent only when simulating EQE.

Kept apart because ``G_frac`` in particular is an ordinary fitted parameter of
a JV study -- it scales the generation rate -- and only becomes a collision
once monochromatic runs start setting it themselves.
"""


@dataclass(frozen=True)
class Problem:
    """One parameter that the solver would reject.

    Attributes
    ----------
    key
        The row's key in ``params.csv``.
    message
        What is wrong.
    advice
        What to do about it, where there is an obvious answer.
    """

    key: str
    message: str
    advice: str = ""

    def __str__(self) -> str:
        return f"{self.message} ({self.advice})" if self.advice else self.message


@dataclass(frozen=True)
class Manifest:
    """The parameter names one SIMsalabim build accepts, per file.

    Attributes
    ----------
    names
        File stem to the set of names that file declares. The setup file is
        keyed by :data:`ddfit.config.schema.SETUP_FILE_KEY`.
    """

    names: dict[str, frozenset[str]] = field(default_factory=dict)

    @classmethod
    def from_data_dir(
        cls,
        data_dir: str | Path,
        setup_file: str = "simulation_setup.txt",
    ) -> "Manifest":
        """Read the manifest from a study's parameter files.

        Parameters
        ----------
        data_dir
            Folder holding the setup file and the layer files.
        setup_file
            Name of the setup file within it.

        Returns
        -------
        Manifest
            Empty when the setup file is absent, so a study can still be
            opened on a machine with no device files to read.
        """
        root = Path(data_dir)
        setup = root / setup_file
        if not setup.is_file():
            return cls()

        names: dict[str, frozenset[str]] = {
            SETUP_FILE_KEY: frozenset(devpar.read_values(setup))
        }
        for stem, _index in sorted(devpar.read_layer_files(setup).items()):
            layer = root / f"{Path(stem).stem}.txt"
            if layer.is_file():
                names[Path(stem).stem] = frozenset(devpar.read_values(layer))
        return cls(names=names)

    def __bool__(self) -> bool:
        return bool(self.names)

    def accepts(self, file: str, name: str) -> bool:
        """Whether a file declares a parameter name.

        Parameters
        ----------
        file
            File stem, or the setup-file key.
        name
            SIMsalabim parameter name.

        Returns
        -------
        bool
            True when unknown, so an unreadable manifest never blocks a run.
        """
        known = self.names.get(self._normalise(file))
        return True if known is None else name in known

    def suggest(self, file: str, name: str) -> str:
        """Suggest what a rejected name was probably meant to be.

        Looks first inside the file the study named, then across every other
        file, because addressing a real parameter to the wrong layer is at
        least as common as misspelling it.

        Parameters
        ----------
        file
            File stem, or the setup-file key.
        name
            The name that is not accepted.

        Returns
        -------
        str
            Advice, or an empty string when nothing close was found.
        """
        file = self._normalise(file)
        close = difflib.get_close_matches(name, sorted(self.names.get(file, ())), n=3)
        if close:
            return f"did you mean {', '.join(close)}?"

        elsewhere = sorted(other for other, ns in self.names.items() if name in ns)
        if elsewhere:
            return f"{name} exists in {', '.join(elsewhere)}, not in {file}"
        return ""

    def _normalise(self, file: str) -> str:
        """Map a blank or file-name form of ``file`` onto a manifest key."""
        if file in ("", SETUP_FILE_KEY):
            return SETUP_FILE_KEY
        return Path(file).stem


def rejected_parameters(
    config: StudyConfig,
    manifest: Manifest | None = None,
) -> list[Problem]:
    """Find parameters this solver build would reject.

    Checks every parameter the study actually writes — those being fitted and
    those held constant — since a name held at a measured value is sent to the
    solver just like a fitted one and fails just as hard.

    Parameters
    ----------
    config
        Loaded study configuration.
    manifest
        Accepted names, read from the study's ``data_dir`` when not given.

    Returns
    -------
    list[Problem]
        Empty when every written parameter is accepted, or when no manifest
        could be read.
    """
    manifest = manifest or Manifest.from_data_dir(
        config.sim.data_dir, config.sim.setup_file
    )
    if not manifest:
        return []

    eqe_on = bool(getattr(config.eqe, "enabled", False))
    reserved = RESERVED | (RESERVED_EQE if eqe_on else frozenset())

    problems: list[Problem] = []
    for spec in config.params:
        if spec.is_written:
            problems.extend(_check_one(spec, manifest, reserved))
    problems.extend(_check_extra_cli(config, reserved))
    return problems


def _check_one(
    spec: ParamSpec,
    manifest: Manifest,
    reserved: frozenset[str],
) -> list[Problem]:
    """Check one written parameter against the manifest."""
    name = spec.written_name
    found: list[Problem] = []

    if not manifest.accepts(spec.file, name):
        where = spec.file or SETUP_FILE_KEY
        found.append(
            Problem(
                spec.key,
                f"{spec.key}: {where} has no parameter {name!r}",
                manifest.suggest(spec.file, name)
                or "the solver would reject this with exit code 92",
            )
        )

    # Reserved names only collide on the bare -name form; a layer parameter is
    # addressed as -lN.name and cannot clash with an output flag.
    if spec.file in ("", SETUP_FILE_KEY) and name in reserved:
        where = "on every EQE run" if name in RESERVED_EQE else "on every run"
        found.append(
            Problem(
                spec.key,
                f"{spec.key}: {name!r} is sent by ddfit {where}",
                "passing a flag twice is rejected with exit code 92; "
                "set it in study.toml instead of params.csv",
            )
        )
    return found


def _check_extra_cli(config: StudyConfig, reserved: frozenset[str]) -> list[Problem]:
    """Check hand-written extra flags for collisions with reserved names."""
    problems = []
    for flag in sorted(config.sim.extra_cli):
        name = flag.lstrip("-")
        if name in reserved:
            problems.append(
                Problem(
                    name,
                    f"sim.extra_cli sets {name!r}, which ddfit also sends",
                    "passing a flag twice is rejected with exit code 92",
                )
            )
    return problems
