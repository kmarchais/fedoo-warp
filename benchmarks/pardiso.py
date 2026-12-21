"""MKL PARDISO with SPD or general factorization and reuse on identical CSR structure."""

import numpy as np
from scipy.sparse import triu


class PardisoSPD:
    def __init__(self, *, general=False, numeric=False):
        try:
            from pypardiso import PyPardisoSolver
        except ImportError as exc:
            raise RuntimeError(
                "Install the cpu dependency group on x86-64 Windows or Linux"
            ) from exc

        self.general = general
        self.solver = PyPardisoSolver(mtype=11 if general else 2)
        self.pattern = None
        self.numeric = numeric
        self.values = None
        self.hits = 0

    def __call__(self, a, b):
        matrix = a.tocsr() if self.general else triu(a, format="csr")
        solver = self.solver
        # PyPardiso.solve resets the phase to 13. Phase 23 retains symbolic analysis.
        solver._check_A(matrix)
        rhs = solver._check_b(matrix, b)
        pattern = matrix.indptr, matrix.indices
        reuse = self.pattern is not None and all(
            np.array_equal(x, y) for x, y in zip(pattern, self.pattern, strict=True)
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

    def close(self):
        self.solver.free_memory(everything=True)
