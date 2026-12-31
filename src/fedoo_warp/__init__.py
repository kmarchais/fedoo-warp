"""Optional Warp solvers for Fedoo."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .solver import PreparedCG, solve

if TYPE_CHECKING:
    from .backend import DeviceStatev as DeviceStatev
    from .backend import WarpPlaneExecutionBackend as WarpPlaneExecutionBackend
    from .backend import WarpSolidExecutionBackend as WarpSolidExecutionBackend
    from .backend import verified_solver
    from .experimental import WarpHybridPlaneBackend as WarpHybridPlaneBackend
    from .experimental import WarpHybridSolidBackend as WarpHybridSolidBackend
    from .experimental import attach as attach
    from .periodic import periodic_bpx as periodic_bpx
    from .periodic import periodic_effective_stiffness as periodic_effective_stiffness
    from .periodic import periodic_mapping as periodic_mapping
    from .periodic import periodic_rve_solve as periodic_rve_solve
    from .point_law import PlaneJ2, PlaneStrainLaw, SolidJ2
    from .resident import resident_solver

__all__ = [
    "PlaneJ2",
    "PlaneStrainLaw",
    "PreparedCG",
    "SolidJ2",
    "resident_solver",
    "solve",
    "verified_solver",
]


def __getattr__(name: str) -> object:
    """Load optional solvers only when a caller requests them."""
    # Existing scripts may still import the experimental and periodic helpers by name.
    modules = {
        "DeviceStatev": ".backend",
        "WarpPlaneExecutionBackend": ".backend",
        "WarpSolidExecutionBackend": ".backend",
        "verified_solver": ".backend",
        "WarpHybridPlaneBackend": ".experimental",
        "WarpHybridSolidBackend": ".experimental",
        "attach": ".experimental",
        "periodic_bpx": ".periodic",
        "periodic_effective_stiffness": ".periodic",
        "periodic_mapping": ".periodic",
        "periodic_rve_solve": ".periodic",
        "PlaneStrainLaw": ".point_law",
        "PlaneJ2": ".point_law",
        "SolidJ2": ".point_law",
        "resident_solver": ".resident",
    }
    module = modules.get(name)
    if module is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    try:
        value = getattr(import_module(module, __name__), name)
    except ModuleNotFoundError as exc:
        if exc.name == "fedoo.core.increment":
            msg = (
                f"{name} requires the Fedoo integration branch (feat/warp-tryout). "
                "With released Fedoo, use fedoo_warp.solve for linear systems."
            )
            raise ImportError(msg) from exc
        if exc.name is not None and exc.name.partition(".")[0] == "simcoon_warp":
            msg = f"{name} requires fedoo-warp[plasticity]"
            raise ImportError(msg) from exc
        raise
    globals()[name] = value
    return value
