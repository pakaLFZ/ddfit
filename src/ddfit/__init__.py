"""ddfit: fit drift-diffusion device models, and map where they are ambiguous.

The package does three things that the scripts it replaces did not.

It runs SIMsalabim through command-line overrides in one shared working
directory, so an evaluation copies no files and EQE wavelengths can run in
parallel.

It caches every simulation in one SQLite file, keeping the raw curves so a
loss can be retuned without re-simulating, and keeping the scalars separate
so ranking or clustering a hundred thousand trials never decompresses a curve.

It treats a fit as having possibly more than one answer. The default search
is differential evolution with crowding, which keeps separate basins alive,
and the analysis stage confirms that two candidate regions really are
separate by measuring the loss barrier between them.

It lets a fit be told what is already known. A parameter can be held at a
measured value instead of being searched, and because the held value is sent
to the solver, recorded in the trial key and printed with the result, a
constrained answer can never be mistaken for an unconstrained one.

Examples
--------
>>> from ddfit import Study                 # doctest: +SKIP
>>> study = Study.load("study.toml")        # doctest: +SKIP
>>> print(study.doctor().render())          # doctest: +SKIP
>>> study.fit(budget=1000)                  # doctest: +SKIP
>>> study.best(5)                           # doctest: +SKIP

Holding a measured parameter constant, either when opening the study or
afterwards. Both return a study of their own, so the unconstrained one stays
available to compare against:

>>> known = Study.load("study.toml", fix={"mu_n": 8.1e-10})   # doctest: +SKIP
>>> known = study.fix(mu_n=8.1e-10)                           # doctest: +SKIP
>>> known.fixed()                                             # doctest: +SKIP
"""

from ddfit.config.loader import ConfigError, load_params, load_study
from ddfit.config.overrides import apply as apply_overrides
from ddfit.config.overrides import parse_holds
from ddfit.config.schema import (
    ROLE_FIT,
    ROLE_FIXED,
    ROLE_OFF,
    ROLES,
    ParamSpec,
    StudyConfig,
)
from ddfit.space import ParameterSpace
from ddfit.store import TrialRecord, TrialStore
from ddfit.store.store import suggest_store_path
from ddfit.study import Study

__version__ = "0.1.0"

__all__ = [
    "ConfigError",
    "ParamSpec",
    "ParameterSpace",
    "ROLES",
    "ROLE_FIT",
    "ROLE_FIXED",
    "ROLE_OFF",
    "Study",
    "StudyConfig",
    "TrialRecord",
    "TrialStore",
    "apply_overrides",
    "load_params",
    "load_study",
    "parse_holds",
    "suggest_store_path",
    "__version__",
]
