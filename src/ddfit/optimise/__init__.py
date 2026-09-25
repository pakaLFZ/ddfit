"""Search backends and the loop that drives them."""

from __future__ import annotations

from ddfit.optimise.de_niching import CrowdingDE
from ddfit.optimise.driver import SearchDriver, SearchProgress
from ddfit.optimise.polish import LocalPolish, distinct_best
from ddfit.optimise.protocols import Optimiser
from ddfit.optimise.sobol import SobolSeeder, latin_hypercube

METHODS = ("de_niching", "sobol", "turbo")


def make_optimiser(
    method: str,
    dim: int,
    settings: dict | None = None,
    seed: int | None = None,
    budget: int = 1000,
):
    """Build a search backend by name.

    Parameters
    ----------
    method
        One of :data:`METHODS`. ``de_niching`` is the default for this
        package because the landscape has more than one answer and crowding
        replacement is what keeps separate basins alive.
    dim
        Dimensionality of the search space.
    settings
        Backend-specific options, passed through unchanged.
    seed
        Random seed.
    budget
        Total evaluations planned; only ``sobol`` needs it.

    Returns
    -------
    Optimiser

    Raises
    ------
    ValueError
        If the name is unknown.
    ImportError
        If ``turbo`` is requested without its optional dependencies.
    """
    settings = dict(settings or {})

    if method == "de_niching":
        return CrowdingDE(dim=dim, seed=seed, **settings)

    if method == "sobol":
        return SobolSeeder(dim=dim, budget=budget, seed=seed, **settings)

    if method == "turbo":
        try:
            from ddfit.optimise.turbo import TurboM
        except ImportError as exc:
            raise ImportError(
                "the 'turbo' backend needs the optional dependencies: "
                "pip install ddfit[turbo]"
            ) from exc
        return TurboM(dim=dim, seed=seed, **settings)

    raise ValueError(f"unknown optimiser {method!r}; choose from {METHODS}")


__all__ = [
    "METHODS",
    "CrowdingDE",
    "LocalPolish",
    "Optimiser",
    "SearchDriver",
    "SearchProgress",
    "SobolSeeder",
    "distinct_best",
    "latin_hypercube",
    "make_optimiser",
]
