"""Study configuration: schema, loading, roles and signatures."""

from ddfit.config.loader import ConfigError, load_params, load_study
from ddfit.config.overrides import apply, describe, parse_holds
from ddfit.config.schema import (
    ROLE_FIT,
    ROLE_FIXED,
    ROLE_OFF,
    ROLES,
    AnalyseConfig,
    EqeConfig,
    JvConfig,
    OptConfig,
    ParamSpec,
    SimConfig,
    StudyConfig,
)
from ddfit.config.signature import build_signature, compare
from ddfit.config.validate import validate, validate_paths

__all__ = [
    "AnalyseConfig",
    "ConfigError",
    "EqeConfig",
    "JvConfig",
    "OptConfig",
    "ParamSpec",
    "ROLES",
    "ROLE_FIT",
    "ROLE_FIXED",
    "ROLE_OFF",
    "SimConfig",
    "StudyConfig",
    "apply",
    "build_signature",
    "compare",
    "describe",
    "load_params",
    "load_study",
    "parse_holds",
    "validate",
    "validate_paths",
]
