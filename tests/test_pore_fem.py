"""Analytic and geometric checks for the moving pore solver."""

from itertools import permutations

import numpy as np
import pytest

from examples.pore_fem import Pores, TetGrid
from examples.pore_motion import Motion, closest


def slit(n: int) -> TetGrid:
    shape = (n + 1, n // 2 + 1, n + 1)
    nodes = np.indices(shape).reshape(3, -1).T / n + [0.0, 0.25, 0.0]
    base = np.indices((n, n // 2, n)).reshape(3, -1)
    corners = np.ravel_multi_index(tuple(base), shape)
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    cells = np.vstack([
        corners[:, None] + np.cumsum([0, *order]) for order in permutations(strides)
    ])
    return TetGrid(nodes, cells)


def test_poiseuille_and_compression() -> None:
    errors = []
    for n in (4, 8):
        grid = slit(n)
        fluid = Pores(grid)
        k = fluid.permeability(grid.nodes, 1.0)
        assert fluid.networks == 1
        exact = 0.5**3 / 12
        np.testing.assert_allclose(k, np.diag([k[0, 0], 0, k[0, 0]]), atol=1.0e-11)
        errors.append(abs(k[0, 0] - exact))
        compressed = fluid.permeability(grid.nodes * [1.0, 0.994, 1.0], 0.994)
        np.testing.assert_allclose(compressed[0, 0] / k[0, 0], 0.994**2, rtol=0.001)
        scaled = fluid.permeability(0.994 * grid.nodes, 0.994**3)
        np.testing.assert_allclose(scaled, k * 0.994**2, atol=1.0e-12)
    assert errors[1] < errors[0] / 3


def test_wall_transfer_across_seams() -> None:
    grid = slit(4)
    motion = Motion(grid, Pores(grid))
    periodic = np.tile([0.3, -1.2, 0.2], (2, len(grid.nodes), 1))
    periodic[1, :, 1] = grid.nodes[:, 1]
    np.testing.assert_allclose(motion.lift(periodic), periodic, atol=1.0e-13)
    periodic[0, 0, 0] += 1.0
    with pytest.raises(ValueError, match="Nonperiodic"):
        motion.lift(periodic)
    with pytest.raises(ValueError, match="inverted"):
        motion.fluid.elements(-grid.nodes)


def test_closest_point_face_edge_vertex() -> None:
    tri = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]])
    samples = np.array([[0.25, 0.25, 1.0], [0.5, -1.0, 0.0], [-1.0, 0.0, 0.0]])
    weights, gap = closest(tri - samples[:, None, :])
    np.testing.assert_allclose(weights, [[0.5, 0.25, 0.25], [0.5, 0.5, 0], [1, 0, 0]])
    np.testing.assert_allclose(gap, 1.0)
