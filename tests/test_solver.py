from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from benchmarks.cases import plate
from fedoo_warp import PreparedCG, solve


def test_plate(device: str) -> None:
    problem = plate(11)
    problem.set_solver("direct_scipy")
    problem.solve()
    reference = problem.get_disp().copy()
    problem = plate(11)
    problem.set_solver(solve, device=device)  # ty: ignore[invalid-argument-type]  # Fedoo documents callable solvers but annotates only str.
    problem.solve()
    np.testing.assert_allclose(problem.get_disp(), reference, rtol=1e-9, atol=1e-15)


def test_reuse(device: str) -> None:
    matrix = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(32, 32))
    solver = PreparedCG(matrix, device=device)
    for rhs in (np.zeros(32), np.arange(32.0), np.ones(32)):
        np.testing.assert_allclose(matrix @ solver.solve(rhs), rhs, atol=1e-10)
    with pytest.raises(RuntimeError):
        solver.solve(np.arange(32.0), maxiter=1)
    with pytest.raises(ValueError, match="finite real vector"):
        solver.solve(np.ones(31))
    with pytest.raises(ValueError, match="positive diagonal"):
        PreparedCG(-matrix, device=device)
