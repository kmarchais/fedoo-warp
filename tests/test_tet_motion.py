"""Verify periodic spline motion against an affine slab and a folded element."""

import fedoo as fd
import numpy as np
import pytest

from examples.pore_fem import TetGrid
from examples.tet_motion import RemeshRequiredError, TetMotion


def test_slab_motion_preserves_cuts_and_restarts_from_the_same_mesh() -> None:
    fd.ModelingSpace("3D")
    x = np.indices((16,) * 3)[0] / 16
    field = abs(x - 0.5) - 0.25
    nodes = np.array([[0.25, 0, 0], [0.75, 0, 0], [0.25, 1, 0], [0.25, 0, 1]])
    grid = TetGrid(nodes.copy(), np.arange(4)[None, :])
    motion = TetMotion(field, grid, np.arange(4), device="cpu")
    wider = motion.build(field - 0.02)
    with pytest.raises(RemeshRequiredError):
        motion.build(np.ones_like(field))
    original = motion.build(field)
    np.testing.assert_array_equal(original.mesh.nodes, nodes)
    np.testing.assert_array_equal(wider.mesh.elements, grid.cells)
    np.testing.assert_array_equal(wider.mesh.nodes[:, 1:], nodes[:, 1:])
    np.testing.assert_allclose(
        wider.mesh.nodes[:, 0], [0.23, 0.77, 0.23, 0.23], rtol=0, atol=1e-14
    )
    assert wider.volume == pytest.approx(0.54 / 6, abs=1e-14)
    np.testing.assert_array_equal(grid.nodes, nodes)


def test_repair_only_moves_interior_nodes() -> None:
    nodes = np.array([[0, 0, 0.25], [0.8, 0.1, 0.25], [0, 1, 0.25], [0.2, 0.2, 0.6]])
    grid = TetGrid(nodes.copy(), np.arange(4)[None, :])
    motion = TetMotion(np.zeros((4,) * 3), grid, np.array([1]), device="cpu")
    inverted = nodes.copy()
    inverted[3, 2] = 0.1
    motion.output.assign(inverted)
    det = motion._check()
    assert det[0] < 0
    assert motion._repair(det)
    assert motion._check()[0] > 0
    np.testing.assert_allclose(motion.output.numpy(), nodes, atol=1e-15)
    pinned = TetMotion(np.zeros((4,) * 3), grid, np.array([1, 3]), device="cpu")
    pinned.output.assign(inverted)
    assert not pinned._repair(pinned._check())
    np.testing.assert_array_equal(pinned.output.numpy(), inverted)
