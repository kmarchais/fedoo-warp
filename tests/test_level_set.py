"""Check level-set velocities and the discrete volume constraint."""

import fedoo as fd
import numpy as np
import pytest

from examples.graded_gyroid import surface
from examples.level_set import MODES, Sheet, basis, boundary, motion
from examples.nonlinear_adjoint import edges


def test_velocity() -> None:
    points = np.array([[0.0, 0.32, 0.56], [0.21, 0.38, 1.0], [0.16, 0.19, 0.72]])
    design = np.linspace(-0.01, 0.01, MODES)
    velocity = motion(points, design)
    np.testing.assert_equal(velocity[0, 0], 0.0)
    np.testing.assert_equal(velocity[1, 2], 0.0)

    def residual(step: float) -> np.ndarray:
        x, y, z = (points + step * velocity).T
        return (
            (np.abs(surface(x, y, z)) - 1) * (0.8 - 0.4 * z)
            - basis(x, y, z) @ design
            - step
        )

    np.testing.assert_allclose(
        residual(1.0e-5), residual(-1.0e-5), atol=1.0e-12, rtol=0.0
    )


def test_tangent_volume() -> None:
    fd.ModelingSpace("3D")
    sheet = Sheet.build(10, np.zeros(MODES))
    nodes = sheet.mesh.nodes
    cells = np.asarray(sheet.mesh.elements)
    skin = boundary(nodes, cells)
    gradient = nodes**2
    direction = sheet.direction(gradient)
    update = np.zeros_like(nodes)
    update[skin] = (
        motion(nodes[skin], sheet.design) * (basis(*nodes[skin].T) @ direction)[:, None]
    )
    assert np.sum(gradient * update) > 0

    def volume(step: float) -> float:
        return float(abs(np.linalg.det(edges(nodes + step * update, cells))).sum() / 6)

    np.testing.assert_allclose(volume(1.0e-5), volume(-1.0e-5), rtol=0.0, atol=1.0e-12)


def test_width_guard() -> None:
    with pytest.raises(ValueError, match="positive"):
        Sheet.build(10, np.ones(MODES))
