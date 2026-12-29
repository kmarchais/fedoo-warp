"""Validate the resident path against independent assembly and perturbed solves."""

import fedoo as fd
import numpy as np
import pytest
import warp as wp

from examples.nonlinear_adjoint import Solid, cube
from examples.resident_adjoint import solve
from examples.resident_shape import Direction

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")


@pytest.mark.parametrize("mixed", [False, True])
def test_reversal(*, mixed: bool) -> None:
    fd.ModelingSpace("3D")
    mesh = cube()
    depths = np.array([0.002, 0.005, 0.008, 0.007, -0.002, -0.006])
    weights = np.array([0.0, 0.0, 0.25, 0.0, 0.0, 1.0])
    model = Solid(mesh)
    steps = model.path(depths, 200.0)
    y, g = model.backward(steps, 200.0, weights)
    forces, strength, shape = solve(mesh, depths, 200.0, weights, mixed=mixed)
    np.testing.assert_allclose(
        forces, [model.load @ step.force for step in steps], rtol=1.0e-8
    )
    np.testing.assert_allclose(strength, y, rtol=1.0e-7)
    np.testing.assert_allclose(shape, g, atol=1.0e-7 * abs(g).max(), rtol=0.0)


def test_shape() -> None:
    fd.ModelingSpace("3D")
    mesh = cube()
    cells = np.asarray(mesh.elements)
    # A full cube has no internal free surface, so check unconstrained
    # interior motion directly rather than projecting a zero volume normal.
    motion = np.zeros_like(mesh.nodes)
    motion[21] = [0.13, -0.17, 0.07]
    depths = np.array([0.002, 0.005, 0.008])
    _, _, gradient = solve(mesh, depths, 200.0, np.array([0.0, 0.0, 1.0]), mixed=True)

    def reaction(step: float) -> float:
        perturbed = fd.Mesh(mesh.nodes + step * motion, cells, "tet4")
        return float(solve(perturbed, depths, 200.0, None, mixed=True)[0][-1])

    delta = 1.0e-4
    np.testing.assert_allclose(
        np.sum(gradient * motion),
        (reaction(delta) - reaction(-delta)) / (2 * delta),
        rtol=1.0e-4,
        atol=1.0e-6,
    )


def test_zero_volume_normal() -> None:
    fd.ModelingSpace("3D")
    mesh = cube()
    with pytest.raises(ValueError, match="volume-changing"):
        Direction(mesh, np.ones_like(mesh.nodes), 2)


def test_invalid_weights() -> None:
    fd.ModelingSpace("3D")
    with pytest.raises(ValueError, match="reaction weight"):
        solve(cube(), np.array([0.001, 0.002]), 200.0, np.ones(1))


@pytest.mark.parametrize(("law", "parameter"), [("NEOHC", 27000.0), ("EPCHA", 200.0)])
def test_material_and_shape(law: str, parameter: float) -> None:
    fd.ModelingSpace("3D")
    mesh = cube()
    depths = np.array([0.002, 0.005, 0.008, -0.004]) * (10 if law == "NEOHC" else 1)
    weights = np.array([0.0, 0.2, 0.0, 1.0])
    _, derivative, gradient = solve(mesh, depths, parameter, weights, law=law)
    motion = np.zeros_like(mesh.nodes)
    motion[:, 0] = mesh.nodes[:, 0] * (1 + mesh.nodes[:, 2])

    def reaction(step: float, change: float) -> float:
        moved = fd.Mesh(mesh.nodes + step * motion, np.asarray(mesh.elements), "tet4")
        return float(
            weights @ solve(moved, depths, parameter + change, None, law=law)[0]
        )

    delta = 1.0e-5
    for actual, x, y in [
        (derivative, 0.0, delta * parameter),
        (np.sum(gradient * motion), delta, 0.0),
    ]:
        expected = (reaction(x, y) - reaction(-x, -y)) / (2 * (x + y))
        np.testing.assert_allclose(actual, expected, rtol=1.0e-4, atol=1.0e-7)
