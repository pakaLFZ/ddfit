"""Move a study onto a newer SIMsalabim build.

Updating the solver breaks a study in two separate places, and fixing only
one of them is what makes the process feel dangerous. The device files carry a
``** version:`` stamp that the new binary rejects, and ``params.csv`` holds
parameter names that the new binary may no longer accept. SIMsalabim ships a
migration tool for the first — ``Tools/Updater``, one procedure per version
step — and nothing at all for the second.

So the job here is to report both, and to name what changed rather than merely
that something did. The Updater's own source contains the rename history as
literal string substitutions, which makes it possible to say "``mu_n`` was
previously ``mun_0``" instead of "one name vanished and another appeared".

What this deliberately does not do is edit a version stamp. That is the one
change that makes the error disappear without making the files correct, and it
is exactly what a hurried user reaches for.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from ddfit.config.loader import PARAM_COLUMNS
from ddfit.config.schema import SETUP_FILE_KEY, StudyConfig
from ddfit.simulate import version as solver_version_module
from ddfit.simulate.manifest import Manifest

BUILT_IN_RENAMES: dict[str, str] = {
    # Version 5.02 (26 January 2024) applied a naming convention across the
    # whole project in one step: snake_case for physical quantities,
    # lowerCamelCase for everything else. It is by far the largest such event.
    "St": "N_t_int",
    "CB": "E_c",
    "VB": "E_v",
    "Nc": "N_c",
    "n_0": "N_D",
    "p_0": "N_A",
    "mun_0": "mu_n",
    "mup_0": "mu_p",
    "mob_n_dep": "mobnDep",
    "mob_p_dep": "mobpDep",
    "ETrapInt": "E_t_int",
    "EtrapSingle": "E_t_int",
    "IntTrapFile": "intTrapFile",
    "Tr_type_Int": "intTrapType",
    "CnInt": "C_n_int",
    "CpInt": "C_p_int",
    "CNI": "N_anion",
    "CPI": "N_cation",
    "mobnion": "mu_anion",
    "mobpion": "mu_cation",
    "IonsMayEnter": "ionsMayEnter",
    "nk_layer": "nkLayer",
    "Field_dep_G": "fieldDepG",
    "ThermLengDist": "thermLengDist",
    "kf": "k_f",
    "kdirect": "k_direct",
    "Lang_pre": "preLangevin",
    "UseLangevin": "useLangevin",
    "Bulk_tr": "N_t_bulk",
    "ETrapBulk": "E_t_bulk",
    "BulkTrapFile": "bulkTrapFile",
    "Tr_type_B": "bulkTrapType",
    "CnBulk": "C_n_bulk",
    "CpBulk": "C_p_bulk",
    # Version 5.09.
    "rmsMode": "fitMode",
    "rmsThreshold": "fitThreshold",
    # Version 5.00 split one device file into a setup file plus one file per
    # layer, and 5.02 renamed the output-file parameters at the same time.
    "Gehp": "G_ehp",
    "Gfrac": "G_frac",
    "Rshunt": "R_shunt",
    "Rseries": "R_series",
}
"""Historical parameter renames, as a hint for explaining a diff.

Scraped from the substitutions in SIMsalabim's own ``Tools/Updater``, which
is the authoritative migration ladder. Chains where one step's new name is
another step's old name are omitted rather than guessed: a wrong claim about
a rename is worse than no claim.
"""

_SUBSTITUTION = re.compile(
    r"StringReplace\(\s*\w+\s*,\s*(?:LineEnding\s*\+\s*)?'([^']+)'\s*,"
    r"\s*(?:LineEnding\s*\+\s*)?'([^']+)'"
)
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def scrape_renames(updater_source: str | Path) -> dict[str, str]:
    """Read the rename history out of SIMsalabim's ``Updater.pas``.

    Preferred over the built-in table when the solver's source tree is to
    hand, because it is the history of *that* build rather than of the one
    this package was written against.

    Parameters
    ----------
    updater_source
        Path to ``Tools/Updater/Updater.pas``.

    Returns
    -------
    dict[str, str]
        Old name to new name. Empty when the file cannot be read. Ambiguous
        chains are dropped.
    """
    try:
        text = Path(updater_source).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}

    pairs: list[tuple[str, str]] = []
    for old, new in _SUBSTITUTION.findall(text):
        old, new = old.strip(), new.strip()
        if old != new and _IDENTIFIER.match(old) and _IDENTIFIER.match(new):
            pairs.append((old, new))

    # The substitutions are applied in sequence to the whole file, so a pair
    # whose target is another pair's source is one link of a chain: 'a -> b'
    # followed by 'b -> c' leaves a as c, not as b. Both links are dropped,
    # not just one -- keeping either would put a confidently wrong name in
    # someone's parameter table.
    sources = {old for old, _new in pairs}
    targets = {new for _old, new in pairs}
    return {
        old: new
        for old, new in pairs
        if old not in targets and new not in sources
    }


def rename_map(config: StudyConfig) -> dict[str, str]:
    """Best available old-to-new name map for a study's solver.

    Parameters
    ----------
    config
        Loaded study configuration.

    Returns
    -------
    dict[str, str]
        The scraped map where the solver's source tree is present, merged
        over the built-in table.
    """
    updater = Path(config.sim.simss_dir).parent / "Tools" / "Updater" / "Updater.pas"
    return {**BUILT_IN_RENAMES, **scrape_renames(updater)}


@dataclass(frozen=True)
class Change:
    """One parameter that this solver build will not accept.

    Attributes
    ----------
    key
        The row's key in ``params.csv``.
    file
        The file the study addresses it to.
    old
        The name currently being sent.
    new
        What it appears to have become, or an empty string if unknown.
    note
        Why that conclusion was reached.
    """

    key: str
    file: str
    old: str
    new: str
    note: str

    @property
    def resolved(self) -> bool:
        """Whether a replacement name was identified."""
        return bool(self.new)


@dataclass
class UpgradeReport:
    """What it would take to move a study onto its current solver.

    Attributes
    ----------
    solver
        Version the binary reports, or None if it did not answer.
    stamps
        File name to the version stamped inside it.
    changes
        Parameters the solver would reject, with replacements where known.
    """

    solver: str | None = None
    stamps: dict[str, str | None] = field(default_factory=dict)
    changes: list[Change] = field(default_factory=list)

    @property
    def stale_files(self) -> list[str]:
        """Files whose stamp disagrees with the solver."""
        return solver_version_module.mismatches(self.solver, self.stamps)

    @property
    def ok(self) -> bool:
        """True when the study already matches its solver."""
        return not self.stale_files and not self.changes

    @property
    def can_apply(self) -> bool:
        """Whether every rejected name has an identified replacement."""
        return bool(self.changes) and all(c.resolved for c in self.changes)

    def to_frame(self):
        """Return the parameter changes as a table.

        Returns
        -------
        pandas.DataFrame
            Columns ``key``, ``file``, ``old``, ``new`` and ``note``.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "key": [c.key for c in self.changes],
                "file": [c.file for c in self.changes],
                "old": [c.old for c in self.changes],
                "new": [c.new for c in self.changes],
                "note": [c.note for c in self.changes],
            }
        )

    def describe(self, offer_apply: bool = True) -> str:
        """Summarise the report for a terminal.

        Parameters
        ----------
        offer_apply
            Suggest rerunning with ``--apply``. Switched off when the caller
            is already applying, where the suggestion would be nonsense.

        Returns
        -------
        str
        """
        lines = [f"solver: SimSS {self.solver or 'unknown'}"]
        if self.ok:
            lines.append("the study already matches this solver; nothing to do")
            return "\n".join(lines)

        if self.stale_files:
            lines.append(f"\ndevice files ({len(self.stale_files)} stale):")
            lines.extend(f"  {problem}" for problem in self.stale_files)
            lines.append(
                "  -> migrate with SIMsalabim's own Tools/Updater, which is the\n"
                "     only thing that knows what each version step changed.\n"
                "     Do not edit the ** version: stamp by hand."
            )

        if self.changes:
            lines.append(f"\nparameter names ({len(self.changes)} rejected):")
            width = max(len(c.key) for c in self.changes)
            for change in self.changes:
                arrow = f"-> {change.new}" if change.resolved else "-> ?"
                lines.append(
                    f"  {change.key:<{width}}  {change.old} {arrow}   ({change.note})"
                )
            if self.can_apply and offer_apply:
                lines.append("\n  -> rerun with --apply to rewrite params.csv")
            elif not self.can_apply:
                lines.append(
                    "\n  -> some have no known replacement; check the solver's\n"
                    "     Docs/change_log.txt for the version you moved to"
                )
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Render the report in a notebook."""
        try:
            return f"<pre>{self.describe()}</pre>"
        except Exception:
            return "<pre>upgrade report</pre>"


def plan(config: StudyConfig) -> UpgradeReport:
    """Work out what a study needs to run against its current solver.

    Parameters
    ----------
    config
        Loaded study configuration.

    Returns
    -------
    UpgradeReport
    """
    solver = solver_version_module.solver_version(config.sim.simss_exe)
    stamps = solver_version_module.file_versions(config.sim.data_dir)
    manifest = Manifest.from_data_dir(config.sim.data_dir, config.sim.setup_file)
    renames = rename_map(config)

    changes: list[Change] = []
    for spec in config.params:
        if not spec.is_written:
            continue
        name = spec.written_name
        if manifest.accepts(spec.file, name):
            continue
        changes.append(
            _describe_change(spec.key, spec.file or SETUP_FILE_KEY, name, manifest, renames)
        )
    return UpgradeReport(solver=solver, stamps=stamps, changes=changes)


def _describe_change(
    key: str,
    file: str,
    name: str,
    manifest: Manifest,
    renames: dict[str, str],
) -> Change:
    """Decide what a rejected name most likely became."""
    replacement = renames.get(name, "")
    if replacement and manifest.accepts(file, replacement):
        return Change(key, file, name, replacement, "renamed upstream")
    if replacement:
        return Change(
            key, file, name, "",
            f"renamed to {replacement} upstream, but {file} has neither name",
        )

    suggestion = manifest.suggest(file, name)
    return Change(key, file, name, "", suggestion or "no replacement found")


def apply(config: StudyConfig, report: UpgradeReport) -> list[str]:
    """Rewrite ``params.csv`` so its names match the current solver.

    Only the ``param_name`` and ``derive_target`` columns are touched. The
    ``key`` column is the study's own label — it appears in derive
    expressions, in stored results and in every report — so renaming it would
    break far more than it fixed, and it stays put.

    Parameters
    ----------
    config
        Loaded study configuration.
    report
        A plan from :func:`plan`, with a replacement for every change.

    Returns
    -------
    list[str]
        One line per edit made.

    Raises
    ------
    ValueError
        If any change has no identified replacement, since a partial rewrite
        would leave the table in a state matching no solver at all.
    """
    unresolved = [c.key for c in report.changes if not c.resolved]
    if unresolved:
        raise ValueError(
            f"no replacement known for {', '.join(unresolved)}; "
            "nothing was written"
        )
    if not report.changes:
        return []

    by_key = {c.key: c for c in report.changes}
    renames = {c.old: c.new for c in report.changes}
    path = config.params_path

    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    edits: list[str] = []
    for row in rows:
        key = (row.get("key") or "").strip()
        change = by_key.get(key)
        if change is not None and not (row.get("derive_target") or "").strip():
            row["param_name"] = change.new
            edits.append(f"{key}: param_name -> {change.new}")

        target = (row.get("derive_target") or "").strip()
        if target in renames:
            row["derive_target"] = renames[target]
            edits.append(f"{key}: derive_target {target} -> {renames[target]}")

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(PARAM_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in PARAM_COLUMNS})
    return edits
