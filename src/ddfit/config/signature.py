"""Study signature: what makes a cached result still valid.

A cached trial is only reusable if the thing that produced it has not
changed. The signature hashes the inputs that affect a simulation's output —
the parameter table, the voltage sweep, the parameter files in ``data/`` and
the solver binary itself — and is stored alongside the trials so staleness is
detectable rather than assumed.

Loss settings are deliberately excluded. Losses are recomputed from stored
curves, so retuning weights must not invalidate a single simulation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from ddfit.config.schema import StudyConfig
from ddfit.simulate.version import solver_version

SIGNATURE_VERSION = 1


def build_signature(config: StudyConfig) -> dict:
    """Describe the simulation-affecting inputs of a study.

    Parameters
    ----------
    config
        Loaded study configuration.

    Returns
    -------
    dict
        JSON-serialisable description including an ``id`` field that is the
        hash of everything else in it.
    """
    payload = {
        "version": SIGNATURE_VERSION,
        "params": [asdict(spec) for spec in config.params],
        "sweep": {
            "v_min": config.jv.v_min,
            "v_max": config.jv.v_max,
            "v_step": config.jv.v_step,
            "sim_v_min": config.jv.sim_v_min,
            "sim_v_max": config.jv.sim_v_max,
        },
        "eqe": {
            "enabled": config.eqe.enabled,
            "method": config.eqe.method,
            "mono_intensity": config.eqe.mono_intensity,
            "bias_voltages": list(config.eqe.bias_voltages),
        },
        "data_dir": hash_directory(config.sim.data_dir, skip_suffixes=(".csv",)),
        "conditions": [
            {"label": label, "sha256": hash_file(config.root / rel)}
            for rel, _weight, label in config.jv.data_files
        ],
        "simss_exe": hash_file(config.sim.simss_exe),
        "extra_cli": dict(config.sim.extra_cli),
    }
    payload["id"] = _digest(payload)
    # Recorded after the digest on purpose. The binary is already hashed, so
    # the version adds nothing to staleness detection and would only change
    # every existing study's identity. What it adds is an explanation: a
    # stale cache can say "5.28 -> 5.36" instead of "the bytes differ".
    payload["simss_version"] = solver_version(config.sim.simss_exe)
    return payload


def hash_file(path: str | Path) -> str | None:
    """Hash one file's contents.

    Parameters
    ----------
    path
        File to hash.

    Returns
    -------
    str or None
        Hex SHA-256 digest, or None when the file does not exist.
    """
    path = Path(path)
    if not path.is_file():
        return None
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def hash_directory(
    root: str | Path,
    skip_suffixes: tuple[str, ...] = (),
) -> str:
    """Hash a directory's file names and contents, recursively.

    Parameters
    ----------
    root
        Directory to hash.
    skip_suffixes
        File extensions to exclude, e.g. experimental data that is hashed
        separately as a condition.

    Returns
    -------
    str
        Hex SHA-256 digest over the sorted relative paths and their contents.
    """
    root = Path(root)
    hasher = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.suffix.lower() in skip_suffixes:
            continue
        hasher.update(path.relative_to(root).as_posix().encode("utf-8"))
        hasher.update(b"\0")
        hasher.update((hash_file(path) or "").encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def compare(stored: dict | None, current: dict) -> list[str]:
    """List the ways a stored signature differs from the current one.

    Parameters
    ----------
    stored
        Signature read from a store, or None when the store is new.
    current
        Signature of the study about to run.

    Returns
    -------
    list[str]
        Human-readable differences. Empty when the two agree, which is the
        only case in which cached trials may be reused without comment.
    """
    if stored is None:
        return []
    if stored.get("id") == current.get("id"):
        return []

    differences: list[str] = []
    for key in sorted(set(stored) | set(current)):
        if key == "id":
            continue
        was, now = stored.get(key), current.get(key)
        if was == now:
            continue
        if key == "simss_version":
            # The one difference worth spelling out: it names the thing most
            # likely to have broken, and points at the fix.
            differences.append(f"simss_version ({was or 'unknown'} -> {now or 'unknown'})")
        else:
            differences.append(key)
    return differences or ["id"]


def _digest(payload: dict) -> str:
    """Hash a JSON-serialisable payload deterministically."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
