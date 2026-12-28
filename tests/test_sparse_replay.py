"""Exercise bounded CG graph replay and reset on an unstructured block system."""

import numpy as np
import pytest
import warp as wp

from fedoo_warp.aggregation import AggregationCG
from fedoo_warp.solid_cg import SparseSolidCG


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [None, 3.0])
def test_sparse_replay_after_failure_and_zero_load(width: float | None) -> None:
    # Odd length exercises the final partial slice. A boundary impulse requires
    # more than one batch on this tridiagonal chain.
    count = 37
    matrix = 2 * np.eye(count) - np.eye(count, k=1) - np.eye(count, k=-1)
    rows, cols = np.nonzero(matrix)
    blocks = matrix[rows, cols, None, None] * np.eye(3)
    load = np.zeros((count, 3))
    load[0] = [1.0, 0.5, -0.25]
    with wp.ScopedDevice("cuda:0"):
        points = np.zeros_like(load)
        points[:, 0] = np.arange(count)
        solver = (
            SparseSolidCG(count, "cuda:0")
            if width is None
            else AggregationCG(points, np.empty(0, dtype=int), width, "cuda:0")
        )
        solver.assemble(
            wp.array(rows, dtype=wp.int32),
            wp.array(cols, dtype=wp.int32),
            wp.array(blocks, dtype=wp.mat33d),
        )
        rhs = wp.array(load, dtype=wp.vec3d)
        free = wp.array(np.ones_like(load), dtype=wp.vec3d)
        result = wp.zeros(count, dtype=wp.vec3d)
        with pytest.raises(RuntimeError, match="iteration limit"):
            solver.solve(rhs, free, result, maxiter=10)
        solver.solve(rhs, free, result, rtol=1e-5)
        np.testing.assert_allclose(
            result.numpy(), np.linalg.solve(matrix, load), atol=2e-5
        )
        rhs.zero_()
        iterations, _ = solver.solve(rhs, free, result)
        assert iterations == 0
        np.testing.assert_array_equal(result.numpy(), np.zeros_like(load))
