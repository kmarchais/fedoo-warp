"""Independent checks for periodic perforated cells."""

import fedoo as fd
import numpy as np
import pytest
import warp as wp

from examples.gyroid_shape import DEPTHS, STRENGTH
from examples.nonlinear_adjoint import BULK, HARDENING, POISSON, SHEAR, YOUNG
from examples.nucleation import PROPERTIES, proposals
from examples.periodic_topology import initial
from fedoo_warp.periodic import (
    periodic_effective_stiffness,
    periodic_mapping,
    periodic_rve_solve,
)


def bar() -> fd.Mesh:
    """Create a continuous axial bar of area 1/4, with no node at the cube origin."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    mesh.nodes[:, :2] = 0.25 + 0.5 * mesh.nodes[:, :2]
    return fd.Mesh(mesh.nodes, np.asarray(mesh.elements), "hex8")


def test_unpaired_bar() -> None:
    mesh = bar()
    cells, count = periodic_mapping(mesh)
    nodes, ids = np.unique(mesh.nodes % 1, axis=0, return_inverse=True)
    assert count == len(nodes)
    np.testing.assert_array_equal(cells, ids.ravel()[mesh.elements])
    mesh.nodes[np.argmax(mesh.nodes[:, 2]), 0] += 0.01
    with pytest.raises(ValueError, match="opposite faces"):
        periodic_mapping(mesh)
    mesh.nodes[1] = mesh.nodes[0]
    with pytest.raises(ValueError, match="duplicate periodic"):
        periodic_mapping(mesh)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_axial_bar() -> None:
    mesh = bar()
    effective = periodic_effective_stiffness(
        mesh, np.tile([BULK, SHEAR], (mesh.n_elements, 1))
    )
    np.testing.assert_allclose(effective[2, 2], YOUNG / 4, rtol=1.0e-8)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("predict", [False, True])
def test_plastic_bar(*, predict: bool) -> None:
    mesh = bar()
    history = np.zeros((len(DEPTHS), 3, 3))
    history[:, 2, 2] = -DEPTHS
    guess = None
    if predict:
        # Elastic Poisson expansion measured from the pinned corner.
        nodes = np.unique(mesh.nodes % 1, axis=0)
        guess = (nodes - nodes[0]) * [1.0, 1.0, 0.0] * POISSON * DEPTHS[0]
    result = periodic_rve_solve(
        mesh,
        "EPICP",
        PROPERTIES,
        np.zeros(mesh.n_elements, dtype=np.int32),
        history,
        ramp_predictor=guess,
    )
    plastic = np.maximum(YOUNG * DEPTHS - STRENGTH, 0.0) / (YOUNG + HARDENING)
    expected = YOUNG * (DEPTHS - plastic) / 4
    np.testing.assert_allclose(-result["macro_stress"][:, 2], expected, rtol=1.0e-7)


def test_translation_of_search() -> None:
    field = initial()
    scores = np.ones(field.shape[:2])
    scores[4, 10] = 100.0
    center, changed = next(proposals(field, scores, bore=False))
    shifted, new = next(
        proposals(np.roll(field, 2, axis=0), np.roll(scores, 2, axis=0), bore=False)
    )
    assert shifted == ((center[0] + 2) % len(field), center[1])
    np.testing.assert_allclose(new, np.roll(changed, 2, axis=0))
