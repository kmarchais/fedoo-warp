"""Verify conforming refinement and midpoint sensitivities independently of CUDA."""

import fedoo as fd
import numpy as np

from examples.adaptive_shape import Refinement
from examples.nonlinear_adjoint import edges


def test_shared_edge_bisection() -> None:
    fd.ModelingSpace("3D")
    nodes = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]])
    cells = np.array([[0, 1, 2, 3], [2, 1, 0, 4]])
    mesh = fd.Mesh(nodes, cells, "tet4")
    plan = Refinement(mesh, np.ones_like(nodes))
    refined = plan.apply(nodes)
    np.testing.assert_array_equal(plan.ends, [[0, 1]])
    np.testing.assert_array_equal(refined.nodes[-1], np.zeros(3))
    # Both parents must split, with the same midpoint and positive orientation.
    np.testing.assert_allclose(
        np.linalg.det(edges(refined.nodes, plan.cells)), np.ones(4)
    )
    np.testing.assert_array_equal(np.sort(plan.cells[:2], axis=1)[:, -1], [5, 5])
    for endpoint in (0, 1):
        shared = np.isin(plan.cells, [endpoint, 2, 5]).sum(axis=1)
        np.testing.assert_equal(np.count_nonzero(shared == 3), 2)


def test_refinement_transpose() -> None:
    fd.ModelingSpace("3D")
    nodes = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0, 1, 0], [0, 0, 1]])
    mesh = fd.Mesh(nodes, np.array([[0, 1, 2, 3]]), "tet4")
    plan = Refinement(mesh, nodes)
    field = np.arange(15.0).reshape(-1, 3)
    motion = np.arange(12.0).reshape(-1, 3) ** 2
    np.testing.assert_allclose(
        np.sum(plan.apply(motion).nodes * field), np.sum(motion * plan.pullback(field))
    )
