"""tifxyz-remesh: surface-preserving equidistant re-gridding of tifxyz surfaces."""
from .io import TifxyzSurface, read_tifxyz, write_tifxyz
from .metrics import grid_metrics, surface_fidelity
from .remesh import RemeshResult, is_uniform, remesh_directory, remesh_surface

__version__ = "0.2.0"
__all__ = [
    "TifxyzSurface",
    "read_tifxyz",
    "write_tifxyz",
    "RemeshResult",
    "remesh_surface",
    "remesh_directory",
    "is_uniform",
    "grid_metrics",
    "surface_fidelity",
]
