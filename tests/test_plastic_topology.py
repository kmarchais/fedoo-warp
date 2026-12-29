"""Check the periodic plastic adjoint independently of the optimizer."""

import fedoo as fd
import numpy as np
import pytest
import warp as wp

from examples.nonlinear_adjoint import BULK, HARDENING, SHEAR
from examples.nucleation import PROPERTIES, STRENGTH
from examples.plastic_topology import direction
from fedoo_warp.periodic import periodic_rve_solve


def test_signed_periodic_update() -> None:
    scores = np.zeros((8, 8, 8))
    scores[0, 3, 0] = 2
    scores[4, 3, 4] = -1
    change = direction(scores)
    assert change[-1, 3, 0] > 0 > change[4, 3, 4]
    np.testing.assert_allclose(
        direction(np.roll(scores, 2, axis=0)), np.roll(change, 2, axis=0)
    )
    np.testing.assert_array_equal(direction(np.ones_like(scores)), 0.0)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_homogeneous_plastic_gradient() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=4, ny=4, nz=4, elm_type="hex8")
    history = np.zeros((3, 3, 3))
    history[:, 2, 2] = [-0.001, -0.004, -0.006]
    result = periodic_rve_solve(
        mesh,
        "EPICP",
        PROPERTIES,
        np.zeros(mesh.n_elements, dtype=np.int32),
        history,
        axial_sensitivity=True,
    )
    # Uniaxial strain with constrained transverse expansion.
    depth = -history[-1, 2, 2]
    equivalent = (2 * SHEAR * depth - STRENGTH) / (3 * SHEAR + HARDENING)
    expected = BULK * depth + (2 / 3) * (STRENGTH + HARDENING * equivalent)
    np.testing.assert_allclose(-result["macro_stress"][-1, 2], expected)
    np.testing.assert_allclose(result["axial_sensitivity"], expected / mesh.n_elements)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("depths", [(0.002, 0.004, 0.006), (0.008, 0.001, -0.004)])
def test_material_derivative(depths: tuple[float, ...]) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=5, ny=5, nz=5, elm_type="hex8")
    history = np.zeros((len(depths), 3, 3))
    history[:, 2, 2] = -np.array(depths)
    scale = np.random.default_rng(42).uniform(0.2, 1, mesh.n_elements)
    phases = np.arange(mesh.n_elements)
    props = np.tile(PROPERTIES, (mesh.n_elements, 1))
    props[:, [0, 3, 4]] *= scale[:, None]
    result = periodic_rve_solve(
        mesh, "EPICP", props, phases, history, axial_sensitivity=True
    )
    gradient = result["axial_sensitivity"]
    np.testing.assert_allclose(
        gradient.sum(), -result["macro_stress"][-1, 2], rtol=1.0e-7
    )
    values = []
    step = 1.0e-4
    for sign in (-1, 1):
        changed = props.copy()
        changed[31, [0, 3, 4]] *= np.exp(sign * step)
        trial = periodic_rve_solve(mesh, "EPICP", changed, phases, history)
        values.append(-trial["macro_stress"][-1, 2])
    np.testing.assert_allclose(
        gradient[31], (values[1] - values[0]) / (2 * step), rtol=2.0e-6
    )


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_periodic_shape_gradient() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=5, ny=5, nz=5, elm_type="hex8")
    history = np.zeros((3, 3, 3))
    history[:, 2, 2] = [-0.008, -0.001, 0.004]
    props = np.tile(PROPERTIES, (2, 1))
    props[1, [0, 3, 4]] *= 0.3
    phases = np.random.default_rng(42).integers(0, 2, size=mesh.n_elements)
    result = periodic_rve_solve(
        mesh, "EPICP", props, phases, history, axial_sensitivity=True
    )
    gradient = result["axial_coordinates"]
    np.testing.assert_allclose(gradient.sum(axis=0), 0.0, atol=1.0e-8)
    motion = np.zeros_like(mesh.nodes)
    motion[:, 0] = np.sin(2 * np.pi * mesh.nodes[:, 0]) * np.cos(
        2 * np.pi * mesh.nodes[:, 2]
    )
    step = 1.0e-5

    def objective(delta: float) -> float:
        other = fd.Mesh(mesh.nodes + delta * motion, np.asarray(mesh.elements), "hex8")
        trial = periodic_rve_solve(other, "EPICP", props, phases, history)
        return -float(trial["macro_stress"][-1, 2])

    direct = (objective(step) - objective(-step)) / (2 * step)
    np.testing.assert_allclose(np.sum(gradient * motion), direct, rtol=1.0e-5)
