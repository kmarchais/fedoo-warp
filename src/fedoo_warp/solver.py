"""Fedoo callable solver for real symmetric positive definite systems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import warp as wp
from warp.optim.linear import cg, preconditioner
from warp.sparse import bsr_from_triplets

if TYPE_CHECKING:
    from typing import Protocol

    from scipy.sparse import coo_array, coo_matrix

    class SparseOperator(Protocol):
        """Sparse matrix or array convertible to independent coordinate triplets."""

        def tocoo(self, *, copy: bool) -> coo_matrix | coo_array:
            """Export coordinates, copying storage on request."""
            ...


class PreparedCG:
    """Upload a fixed sparse matrix once for multiple load vectors."""

    def __init__(self, matrix: SparseOperator, *, device: str = "cuda:0") -> None:
        triplets = matrix.tocoo(copy=True)
        triplets.sum_duplicates()
        dimension = triplets.shape[0]
        if (
            triplets.shape != (dimension, dimension)
            or not dimension
            or max(dimension, triplets.nnz) > np.iinfo(np.int32).max
            or np.iscomplexobj(triplets.data)
        ):
            msg = "expected nonempty real square matrix with int32 indices"
            raise ValueError(msg)
        if not np.isfinite(triplets.data).all() or np.any(triplets.diagonal() <= 0):
            msg = "expected finite SPD matrix with positive diagonal"
            raise ValueError(msg)
        self.device = device
        self.dimension = dimension
        self.matrix = bsr_from_triplets(
            dimension,
            dimension,
            wp.array1d(triplets.row, dtype=wp.int32, device=device),
            wp.array1d(triplets.col, dtype=wp.int32, device=device),
            wp.array1d(triplets.data, dtype=wp.float64, device=device),
        )
        self.preconditioner = preconditioner(self.matrix, "diag")
        # Existing callers inspect these handles when reusing the operator.
        self.n, self.a, self.m = self.dimension, self.matrix, self.preconditioner

    def solve(
        self, rhs: np.ndarray, *, rtol: float = 1e-11, maxiter: int = 0
    ) -> np.ndarray:
        """Solve for one load vector using the prepared operator."""
        if (
            rhs.shape != (self.dimension,)
            or np.iscomplexobj(rhs)
            or not np.isfinite(rhs).all()
        ):
            msg = "expected a finite real vector matching the matrix"
            raise ValueError(msg)
        if not 0 < rtol < 1 or maxiter < 0:
            msg = "invalid CG tolerance or iteration limit"
            raise ValueError(msg)
        if not rhs.any():
            return np.zeros(self.dimension)
        device_rhs = wp.array1d(rhs, dtype=wp.float64, device=self.device)
        solution = wp.zeros_like(device_rhs)
        result = cg(
            self.matrix,
            cast("wp.array[wp.float64]", device_rhs),
            solution,
            M=self.preconditioner,
            tol=rtol,
            maxiter=maxiter or 2 * self.dimension,
            check_every=min(10, maxiter or self.dimension),
        )
        if not isinstance(result, tuple):
            msg = "expected synchronous CG result"
            raise TypeError(msg)
        iterations, residual, tolerance = cast("tuple[int, float, float]", result)
        if not np.isfinite(residual) or residual > tolerance:
            msg = (
                f"CG failed after {iterations} iterations, "
                f"residual {residual} exceeds {tolerance}"
            )
            raise RuntimeError(msg)
        return solution.numpy()


@dataclass(frozen=True)
class _ConfiguredCG:
    operator: PreparedCG
    rtol: float
    maxiter: int

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        return self.operator.solve(rhs, rtol=self.rtol, maxiter=self.maxiter)


class _CGSolver:
    """Fedoo SPD solver supporting optional reuse of the uploaded matrix."""

    @staticmethod
    def prepare(
        matrix: SparseOperator,
        *,
        device: str = "cuda:0",
        rtol: float = 1e-11,
        maxiter: int = 0,
    ) -> _ConfiguredCG:
        return _ConfiguredCG(PreparedCG(matrix, device=device), rtol, maxiter)

    def __call__(
        self,
        matrix: SparseOperator,
        rhs: np.ndarray,
        *,
        device: str = "cuda:0",
        rtol: float = 1e-11,
        maxiter: int = 0,
    ) -> np.ndarray:
        return PreparedCG(matrix, device=device).solve(rhs, rtol=rtol, maxiter=maxiter)


solve = _CGSolver()
