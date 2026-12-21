"""Fedoo callable solver for real symmetric positive definite systems."""

from importlib import import_module
from typing import TYPE_CHECKING, cast

import numpy as np
import warp as wp
from warp.optim.linear import cg, preconditioner
from warp.sparse import bsr_from_triplets


class PreparedCG:
    """Upload a fixed sparse matrix once for multiple load vectors."""

    def __init__(self, matrix, *, device: str = "cuda:0"):
        a = matrix.tocoo(copy=True)
        a.sum_duplicates()
        n = a.shape[0]
        if (
            a.shape != (n, n)
            or not n
            or max(n, a.nnz) > np.iinfo(np.int32).max
            or np.iscomplexobj(a.data)
        ):
            raise ValueError("expected nonempty real square matrix with int32 indices")
        if not np.isfinite(a.data).all() or np.any(a.diagonal() <= 0):
            raise ValueError("expected finite SPD matrix with positive diagonal")
        self.device = device
        self.n = n
        self.a = bsr_from_triplets(
            n,
            n,
            wp.array1d(a.row, dtype=wp.int32, device=device),
            wp.array1d(a.col, dtype=wp.int32, device=device),
            wp.array1d(a.data, dtype=wp.float64, device=device),
        )
        self.m = preconditioner(self.a, "diag")

    def solve(
        self, rhs: np.ndarray, *, rtol: float = 1e-11, maxiter: int = 0
    ) -> np.ndarray:
        if rhs.shape != (self.n,) or np.iscomplexobj(rhs) or not np.isfinite(rhs).all():
            raise ValueError("expected a finite real vector matching the matrix")
        if not 0 < rtol < 1 or maxiter < 0:
            raise ValueError("invalid CG tolerance or iteration limit")
        if not rhs.any():
            return np.zeros(self.n)
        b = wp.array1d(rhs, dtype=wp.float64, device=self.device)
        x = wp.zeros_like(b)
        result = cg(
            self.a,
            cast(wp.array, b),
            x,
            M=self.m,
            tol=rtol,
            maxiter=maxiter or 2 * self.n,
            check_every=min(10, maxiter or self.n),
        )
        if not isinstance(result, tuple):
            raise TypeError("expected synchronous CG result")
        it, res, tol = cast(tuple[int, float, float], result)
        if not np.isfinite(res) or res > tol:
            raise RuntimeError(
                f"CG failed after {it} iterations, residual {res} exceeds {tol}"
            )
        return x.numpy()


def solve(
    matrix,
    rhs: np.ndarray,
    *,
    device: str = "cuda:0",
    rtol: float = 1e-11,
    maxiter: int = 0,
) -> np.ndarray:
    """Register with problem.set_solver(solve) for constrained SPD systems."""
    return PreparedCG(matrix, device=device).solve(rhs, rtol=rtol, maxiter=maxiter)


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


def __getattr__(name: str):
    """Keep the basic sparse solver usable without the plasticity extra."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".periodic" if name.startswith("periodic_") else ".backend"
    if name == "PlaneStrainLaw":
        module = ".point_law"
    if name == "resident_solver":
        module = ".resident"
    try:
        value = getattr(import_module(module, __name__), name)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.partition(".")[0] == "simcoon_warp":
            raise ImportError(f"{name} requires fedoo-warp[plasticity]") from exc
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
