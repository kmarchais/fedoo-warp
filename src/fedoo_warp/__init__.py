"""Optional Warp solvers for Fedoo."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .solver import PreparedCG, solve

if TYPE_CHECKING:
    from .backend import (
        DeviceStatev,
        WarpHybridPlaneBackend,
        WarpHybridSolidBackend,
        WarpPlaneExecutionBackend,
        WarpSolidExecutionBackend,
        attach,
        verified_solver,
    )
    from .periodic import (
        periodic_bpx,
        periodic_effective_stiffness,
        periodic_mapping,
        periodic_rve_solve,
    )
    from .point_law import PlaneStrainLaw
    from .resident import resident_solver


def __getattr__(name: str) -> object:
    """Keep the basic sparse solver usable without the plasticity extra."""
    if name not in __all__:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    module = ".periodic" if name.startswith("periodic_") else ".backend"
    if name == "PlaneStrainLaw":
        module = ".point_law"
    if name == "resident_solver":
        module = ".resident"
    try:
        value = getattr(import_module(module, __name__), name)
    except ModuleNotFoundError as exc:
        if exc.name is not None and exc.name.partition(".")[0] == "simcoon_warp":
            msg = f"{name} requires fedoo-warp[plasticity]"
            raise ImportError(msg) from exc
        raise
    globals()[name] = value
    return value


__all__ = [
    "DeviceStatev",
    "PlaneStrainLaw",
    "PreparedCG",
    "WarpHybridPlaneBackend",
    "WarpHybridSolidBackend",
    "WarpPlaneExecutionBackend",
    "WarpSolidExecutionBackend",
    "attach",
    "periodic_bpx",
    "periodic_effective_stiffness",
    "periodic_mapping",
    "periodic_rve_solve",
    "resident_solver",
    "solve",
    "verified_solver",
]
