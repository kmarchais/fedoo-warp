"""Regression tests for repeated three-column FP64 MINRES solves."""

import numpy as np
import pytest
import warp as wp
from scipy.sparse import csr_matrix

from examples.pore_gpu import WarpMinres

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")


@pytest.mark.parametrize("with_hub", [False, True])
def test_changing_system_and_loads(*, with_hub: bool) -> None:
    """Cover a partial slice, a long row and changing sparsity between calls."""
    rng = np.random.default_rng(42)
    solver = WarpMinres()
    for size in (129, 65):
        matrix = np.diag(np.linspace(1.0, 2.0, size))
        matrix[-size // 3 :, -size // 3 :] *= -1
        matrix += np.diag(np.full(size - 1, 0.1), k=1)
        if with_hub:
            matrix[0, 1:] = 0.02
        matrix += np.triu(matrix, k=1).T
        rhs = rng.normal(size=(size, 3))
        for step in range(3):
            matrix[1, 5] = matrix[5, 1] = step * 0.001
            rhs[:, 1:] *= 1.002
            expected = np.linalg.solve(matrix, rhs)
            solution = solver(csr_matrix(matrix), rhs)
            np.testing.assert_allclose(solution, expected, rtol=1.0e-9, atol=1.0e-10)
            defect = np.linalg.norm(matrix @ solution - rhs, axis=0)
            assert np.all(defect / np.linalg.norm(rhs, axis=0) < 1.0e-10)
            solution[:] = np.nan


def test_host_checked_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wp, "is_conditional_graph_supported", lambda: False)
    solver = WarpMinres()
    matrix = csr_matrix(np.diag(np.linspace(1.0, 3.0, 37)))
    rhs = np.random.default_rng(42).normal(size=(37, 3))
    for factor in (1.0, 1.01):
        x = solver(matrix, rhs * factor)
        np.testing.assert_allclose(matrix @ x, rhs * factor, atol=1.0e-12)


def test_reject_invalid_loads_and_diagonal() -> None:
    solver = WarpMinres()
    rhs = np.ones((8, 3))
    with pytest.raises(ValueError, match="diagonal"):
        solver(csr_matrix((8, 8)), rhs)
    with pytest.raises(ValueError, match="nonzero"):
        solver(csr_matrix(np.eye(8)), rhs * [1, 1, 0])
    with pytest.raises(ValueError, match="square"):
        solver(csr_matrix((8, 9)), rhs)
