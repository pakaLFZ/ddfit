"""Small pieces every configuration module needs."""

from __future__ import annotations

from pathlib import Path


class ConfigError(ValueError):
    """Raised when a study configuration is missing or inconsistent."""


def resolve_path(root: Path, value: str | Path) -> Path:
    """Resolve a possibly relative path against the study root.

    Parameters
    ----------
    root
        Directory holding ``study.toml``.
    value
        Absolute path, or one relative to ``root``.

    Returns
    -------
    pathlib.Path
    """
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()
