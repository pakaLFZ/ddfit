"""Standard figures.

Kept in the package rather than in each case folder because these are the
plots every study needs, and because the copies that lived in case folders
had already drifted apart.
"""

from ddfit.figures import basins, embedding, jv, landscape, sensitivity, style
from ddfit.figures.basins import barrier_profile, parameter_ranges
from ddfit.figures.basins import landscape as basin_projection
from ddfit.figures.embedding import terrain_landscape, umap_landscape
from ddfit.figures.jv import convergence, overlay, residuals
from ddfit.figures.landscape import cache_landscape, region_extent
from ddfit.figures.sensitivity import (
    importance_bar,
    pearson_heatmap,
    sensitivity_heatmap,
)
from ddfit.figures.style import new_figure, save

__all__ = [
    "barrier_profile",
    "basin_projection",
    "basins",
    "cache_landscape",
    "convergence",
    "embedding",
    "importance_bar",
    "jv",
    "landscape",
    "new_figure",
    "overlay",
    "parameter_ranges",
    "pearson_heatmap",
    "region_extent",
    "residuals",
    "save",
    "sensitivity",
    "sensitivity_heatmap",
    "style",
    "terrain_landscape",
    "umap_landscape",
]
