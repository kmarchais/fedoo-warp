"""Reuse MKL PARDISO factorizations for matching CSR structures."""

from __future__ import annotations

from itertools import starmap

import numpy as np
from scipy.sparse import csr_matrix, triu


class PardisoSPD:
    """Reuse symbolic factorization when CSR sparsity is unchanged."""

    def __init__(self, *, general: bool = False, numeric: bool = False) -> None:
        try:
            from pypardiso import PyPardisoSolver
        except ImportError as exc:
            msg = "Install the cpu dependency group on x86-64 Windows or Linux"
            raise RuntimeError(msg) from exc

        self.general = general
        self.solver = PyPardisoSolver(mtype=11 if general else 2)
        self.pattern = None
        self.numeric = numeric
        self.values = None
        self.hits = 0

    def __call__(self, a: csr_matrix, b: np.ndarray) -> np.ndarray:
        """Solve one right-hand side and reuse matching sparsity patterns."""
        matrix = a.tocsr() if self.general else triu(a, format="csr")
        solver = self.solver
        # PyPardiso.solve resets the phase to 13. Phase 23 retains symbolic analysis.
        solver._check_A(matrix)
        rhs = solver._check_b(matrix, b)
        pattern = matrix.indptr, matrix.indices
        reuse = self.pattern is not None and all(
            starmap(np.array_equal, zip(pattern, self.pattern, strict=True))
        )
        same = (
            self.numeric
            and reuse
            and self.values is not None
            and np.array_equal(matrix.data, self.values)
        )
        if same:
            self.hits += 1
        elif self.numeric:
            self.values = matrix.data.copy()
            pattern = tuple(x.copy() for x in pattern)
        solver.set_phase(33 if same else 23 if reuse else 13)
        if not same:
            self.pattern = pattern
        return solver._call_pardiso(matrix, rhs)

    def close(self) -> None:
        """Release the PARDISO factorization."""
        self.solver.free_memory(everything=True)
