"""Verify periodic material derivatives and translation of level-set updates."""

import fedoo as fd
import numpy as np
import pytest
import warp as wp

from examples.nonlinear_adjoint import BULK, SHEAR
from examples.periodic_topology import initial
from examples.sensitivity import update
from fedoo_warp.periodic import periodic_axial_sensitivity, periodic_effective_stiffness


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_periodic_sensitivity() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=5, ny=5, nz=5, elm_type="hex8")
    material = np.tile([BULK, SHEAR], (mesh.n_elements, 1))
    value, gradient = periodic_axial_sensitivity(mesh, material)
    np.testing.assert_allclose(value, BULK + 4 * SHEAR / 3)
    np.testing.assert_allclose(gradient, value / mesh.n_elements)
    material *= np.linspace(0.15, 1, mesh.n_elements)[:, None]
    value, gradient = periodic_axial_sensitivity(mesh, material)
    np.testing.assert_allclose(gradient.sum(), value, rtol=1e-9)
    perturbation = np.zeros((mesh.n_elements, 1))
    perturbation[31] = 1e-4
    plus, minus = (
        periodic_effective_stiffness(mesh, material * np.exp(sign * perturbation))[2, 2]
        for sign in (1, -1)
    )
    np.testing.assert_allclose(gradient[31], (plus - minus) / 2e-4, rtol=1e-6)


def test_update_periodic() -> None:
    field = initial()
    scores = np.ones_like(field)
    scores[0, 2, 0] = 10
    result = update(field, scores, 0.3)
    assert result[0, 2, -1] < field[0, 2, -1]
    shifted = update(np.roll(field, 4, axis=2), np.roll(scores, 4, axis=2), 0.3)
    np.testing.assert_allclose(shifted, np.roll(result, 4, axis=2))
