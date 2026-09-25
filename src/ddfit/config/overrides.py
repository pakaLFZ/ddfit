"""Change what is fitted and what is held constant, without editing the CSV.

A study rarely keeps one parameter set from start to finish. A mobility gets
measured by space-charge-limited current, a thickness gets measured by
profilometry, and the question changes from "what fits?" to "what fits given
that we now know this?". Editing ``params.csv`` for each such round works, but
it loses the record of which rounds were run and makes a notebook that
compares them awkward to write.

These helpers return a *new* configuration with some parameters held constant
and others freed. Nothing is mutated, so two differently constrained studies
can be held side by side in the same session and compared.
"""

from __future__ import annotations

from dataclasses import replace

from ddfit.config.schema import (
    ROLE_FIT,
    ROLE_FIXED,
    ROLE_OFF,
    ParamSpec,
    StudyConfig,
)

Holds = dict[str, float | None] | list | tuple | set | str
"""Anything :func:`parse_holds` accepts as "these parameters, at these values"."""


def parse_holds(items: Holds | None) -> dict[str, float | None]:
    """Normalise a fix or free request into ``{key: value or None}``.

    Deliberately permissive, because the same request arrives from three
    places that each have their own natural spelling: repeated ``--fix``
    flags on a command line, keyword arguments in a notebook, and a list or
    dict assembled in a script.

    Parameters
    ----------
    items
        A mapping of name to value, a single string, or any nesting of lists
        and tuples of those. Strings take the form ``"mu_n=8.1e-10"`` or a
        bare ``"mu_n"``. A bare name means "hold this at the value already in
        the table", which is the usual case when the table's default was
        itself read from the device files.

    Returns
    -------
    dict[str, float or None]
        ``None`` where no value was supplied.

    Raises
    ------
    ValueError
        If a value is present but is not a number, or the input is of a kind
        that cannot name a parameter at all.

    Examples
    --------
    >>> parse_holds(["mu_n=1e-8", "W_L"])
    {'mu_n': 1e-08, 'W_L': None}
    >>> parse_holds({"mu_n": 1e-8})
    {'mu_n': 1e-08}
    >>> parse_holds([["mu_n=1e-8"], {"W_L": 4.2}])
    {'mu_n': 1e-08, 'W_L': 4.2}
    """
    holds: dict[str, float | None] = {}
    _collect(items, holds)
    return holds


def _collect(items, holds: dict[str, float | None]) -> None:
    """Flatten one request into ``holds``, recursing through any nesting."""
    if items is None:
        return
    if isinstance(items, dict):
        for key, value in items.items():
            holds[str(key)] = None if value is None else float(value)
    elif isinstance(items, str):
        _collect_one(items, holds)
    elif isinstance(items, (list, tuple, set)):
        for item in items:
            _collect(item, holds)
    else:
        raise ValueError(
            f"cannot read {items!r} as a parameter to hold; give a name, a "
            '"name=value" string, a list of those, or a mapping'
        )


def _collect_one(text: str, holds: dict[str, float | None]) -> None:
    """Read one ``"name"`` or ``"name=value"`` string into ``holds``."""
    text = text.strip()
    if not text:
        return
    if "=" not in text:
        holds[text] = None
        return

    name, _, raw = text.partition("=")
    try:
        holds[name.strip()] = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"{text!r}: {raw.strip()!r} is not a number; write it as "
            "name=value, for example mu_n=8.1e-10"
        ) from exc


def resolve_known(config: StudyConfig, groups) -> dict[str, float | None]:
    """Turn named ``[known]`` groups from ``study.toml`` into holds.

    Writing measured values down once, under a name, is what stops the same
    numbers being retyped into every command and drifting apart between them.
    A group may be a table of ``name = value`` pairs or a plain list of names
    to hold at whatever the table already says.

    Parameters
    ----------
    config
        Loaded study configuration.
    groups
        A group name, or several. ``None`` yields nothing.

    Returns
    -------
    dict[str, float or None]
        The combined holds, later groups winning over earlier ones.

    Raises
    ------
    KeyError
        If a named group is not defined, listing the ones that are.
    """
    if groups is None:
        return {}
    names = [groups] if isinstance(groups, str) else list(groups)

    holds: dict[str, float | None] = {}
    for name in names:
        name = str(name).strip()
        if not name:
            continue
        if name not in config.known_groups:
            available = ", ".join(sorted(config.known_groups)) or "none defined"
            raise KeyError(
                f"no [known.{name}] group in study.toml; available: {available}"
            )
        holds.update(parse_holds(config.known_groups[name]))
    return holds


def describe_known(config: StudyConfig) -> str:
    """Summarise the measured values a study has on file.

    Parameters
    ----------
    config
        Loaded study configuration.

    Returns
    -------
    str
        A short listing, or a note that nothing is recorded.
    """
    lines: list[str] = []
    if config.known:
        lines.append("always applied:")
        lines.extend(
            f"  {name} = {value:.4e}" for name, value in sorted(config.known.items())
        )
    for name in sorted(config.known_groups):
        members = parse_holds(config.known_groups[name])
        rendered = ", ".join(
            key if value is None else f"{key}={value:.4g}"
            for key, value in sorted(members.items())
        )
        lines.append(f"[known.{name}]: {rendered}")
    if not lines:
        return (
            "no [known] section in study.toml. Add one to record measured "
            "values once instead of retyping them into every command:\n\n"
            "  [known]\n"
            "  R_series = 2.5e-4           # applies to every run\n"
            '  geometry = ["W_L", "W_R"]   # held at their params.csv values\n\n'
            "  [known.sclc]                # only with --known sclc\n"
            "  mu_n = 8.1e-10\n\n"
            "Plain keys must come before any [known.<group>] table, or TOML "
            "puts them inside it."
        )
    return "\n".join(lines)


def apply(
    config: StudyConfig,
    fix: Holds | None = None,
    free: Holds | None = None,
    off: Holds | None = None,
) -> StudyConfig:
    """Return a copy of a study with parameters held constant or freed.

    Parameters
    ----------
    config
        Loaded study configuration.
    fix
        Parameters to hold constant. A value pins the parameter there; a bare
        name pins it at the table's own default.
    free
        Parameters to return to the search. Any value given is taken as the
        new centre, and the bounds from the table are used unchanged.
    off
        Parameters to stop writing altogether, leaving whatever the device
        files contain.

    Returns
    -------
    StudyConfig
        A new configuration. The original is untouched.

    Raises
    ------
    KeyError
        If a named parameter is not in the table.
    ConfigError
        If the result has nothing left to fit, or is otherwise inconsistent.

    Notes
    -----
    Holding a parameter constant changes the study signature, because it
    changes what is sent to the solver. Cached trials from a differently
    constrained run are therefore recognised as belonging to a different
    study rather than silently mixed in.
    """
    from ddfit.config.loader import validate

    requests: list[tuple[Holds | None, str]] = [
        (fix, ROLE_FIXED),
        (free, ROLE_FIT),
        (off, ROLE_OFF),
    ]

    changes: dict[str, tuple[str, float | None]] = {}
    for items, role in requests:
        for key, value in parse_holds(items).items():
            config.param(key)  # raises KeyError with a suggestion
            changes[key] = (role, value)

    if not changes:
        return config

    params = tuple(_apply_one(spec, changes.get(spec.key)) for spec in config.params)
    updated = replace(config, params=params)
    validate(updated)
    return updated


def _apply_one(
    spec: ParamSpec,
    change: tuple[str, float | None] | None,
) -> ParamSpec:
    """Apply one role change to one parameter, keeping its bounds intact."""
    if change is None:
        return spec
    role, value = change
    if value is None:
        return replace(spec, role=role)
    return replace(spec, role=role, default=float(value))


def describe(config: StudyConfig) -> str:
    """Summarise what the study fits and what it assumes.

    Parameters
    ----------
    config
        Loaded study configuration.

    Returns
    -------
    str
        One line per parameter, grouped by role, for a terminal.
    """
    lines: list[str] = []
    fitted = config.active_params
    held = config.fixed_params
    ignored = [p for p in config.params if p.role == ROLE_OFF]

    lines.append(f"fitted ({len(fitted)}):")
    width = max((len(p.key) for p in config.params), default=8)
    for spec in fitted:
        scale = "log" if spec.log else "linear"
        lines.append(
            f"  {spec.key:<{width}}  {spec.lo:11.4e} to {spec.hi:11.4e}  "
            f"{scale:6s} {spec.unit}"
        )

    lines.append(f"held constant ({len(held)}):")
    if not held:
        lines.append("  none")
    for spec in held:
        target = f" -> {spec.derive_target}" if spec.is_derived else ""
        lines.append(f"  {spec.key:<{width}}  {spec.default:11.4e}{target}  {spec.unit}")

    if ignored:
        names = ", ".join(spec.key for spec in ignored)
        lines.append(f"not written ({len(ignored)}): {names}")
        lines.append("  these keep whatever value the device files hold")
    return "\n".join(lines)
