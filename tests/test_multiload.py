"""Exercise stiffness floors and independent plastic paths on a porous cube."""

import fedoo as fd
import numpy as np
import pytest
import warp as wp

from examples import loaded_design, multiload
from examples.level_set import Sheet
from examples.multiload import WITH_SHEAR, Design, evaluate
from examples.nonlinear_adjoint import YOUNG
from examples.periodic_topology import initial


def tetrahedra(bricks: np.ndarray) -> np.ndarray:
    """Split each brick around its 0-6 diagonal with matching face triangles."""
    ring = np.array([1, 2, 3, 7, 4, 5])
    return bricks[
        :, [[i, j, 0, 6] for i, j in zip(ring, np.roll(ring, -1), strict=True)]
    ].reshape(-1, 4)


def porous_cube(*, through: bool = False) -> Sheet:
    fd.ModelingSpace("3D")
    box = fd.mesh.box_mesh(nx=4, ny=4, nz=4, elm_type="hex8")
    centers = box.nodes[box.elements].mean(axis=1)
    dimensions = 2 if through else 3
    pore = np.all(np.isclose(centers[:, :dimensions], 0.5), axis=1)
    kept = np.asarray(box.elements)[~pore]
    cells = tetrahedra(kept)
    return Sheet(initial(), fd.Mesh(box.nodes, cells, "tet4"), len(kept) / 27)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_constrained_j2_compression_against_closed_form() -> None:
    """A homogeneous periodic cube admits zero fluctuation at every load."""
    fd.ModelingSpace("3D")
    box = fd.mesh.box_mesh(nx=4, ny=4, nz=4, elm_type="hex8")
    mesh = fd.Mesh(box.nodes, tetrahedra(np.asarray(box.elements)), "tet4")
    young, poisson, _, strength, hardening, _ = multiload.PROPERTIES
    assert multiload.PROPERTIES[-1] == 1
    bulk = young / (3 * (1 - 2 * poisson))
    shear = young / (2 * (1 + poisson))
    depth = multiload.DEPTHS
    trial = 2 * shear * depth
    assert trial[0] < strength < trial[-1]
    plastic = np.maximum(trial - strength, 0) / (3 * shear + hardening)
    mises = trial - 3 * shear * plastic
    for axis in range(3):
        expected = np.zeros((len(depth), 6))
        expected[:, :3] = (-bulk * depth + mises / 3)[:, None]
        expected[:, axis] -= mises
        result = multiload.load_path(mesh, axis, record=True)
        np.testing.assert_allclose(
            result["macro_stress"], expected, rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(result["fluctuation_history"], 0, atol=1e-12)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_straight_channel_modulus() -> None:
    # Uniform uniaxial stress is traction-free on the straight pore walls.
    sheet = porous_cube(through=True)
    design = evaluate(sheet)
    np.testing.assert_allclose(design.young[2], YOUNG * 8 / 9, rtol=1.0e-9)


def test_separate_modulus_floors() -> None:
    sheet = porous_cube()
    loads = np.array([[10.0], [20.0], [30.0]])
    ref = Design(sheet, loads, np.eye(6), np.zeros(0), WITH_SHEAR)
    assert ref.objective == 24.0
    assert ref.feasible(ref)
    larger = Sheet(sheet.design, sheet.mesh, sheet.volume + 0.001)
    assert not Design(larger, loads, 2 * np.eye(6), np.zeros(0)).feasible(ref)
    for weak in (0, 1, 3, 4, 5):
        tensor = 2 * np.eye(6)
        tensor[weak, weak] = 0.99
        assert not Design(sheet, loads, tensor, np.zeros(0)).feasible(ref)
    # Large diagonal entries alone do not ensure sufficient Young's moduli.
    tensor = 2 * np.eye(6)
    tensor[0, 1] = tensor[1, 0] = 1.5
    assert not Design(sheet, loads, tensor, np.zeros(0)).feasible(ref)
    tensor = 2 * np.eye(6)
    tensor[3, 5] = tensor[5, 3] = 1.5
    assert not Design(sheet, loads, tensor, np.zeros(0)).feasible(ref)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_multiload_derivatives() -> None:
    sheet = porous_cube()
    design = evaluate(sheet, WITH_SHEAR)
    _, path = loaded_design.mechanics(sheet.mesh)
    elastic = multiload.ElasticFields(sheet.mesh)
    predicted = loaded_design.mechanics(sheet.mesh, elastic)
    np.testing.assert_allclose(predicted[0], design.stress, rtol=1.0e-9)
    np.testing.assert_allclose(predicted[1], path, rtol=1.0e-7, atol=1.0e-11)
    path = predicted[1]
    replay = evaluate(sheet, WITH_SHEAR, fluctuation=path, elastic=elastic)
    np.testing.assert_allclose(replay.stress, design.stress, rtol=1.0e-9)
    np.testing.assert_allclose(
        replay.gradients, design.gradients, rtol=1.0e-6, atol=1.0e-8
    )
    # A translated face copy cannot disagree with its periodic partner.
    labels = multiload.labels_for(sheet.mesh)
    duplicates = np.flatnonzero(labels == labels[0])
    path[0, 0, duplicates[-1], 0] += 1.0e-4
    with pytest.raises(ValueError, match="periodic copies"):
        evaluate(sheet, WITH_SHEAR, fluctuation=path)
    np.testing.assert_allclose(
        design.stress, np.tile(design.stress[0], (3, 1)), rtol=1.0e-6
    )
    mesh = sheet.mesh
    motion = np.sin(2 * np.pi * mesh.nodes) * np.array([0.5, 1.0, -0.3])
    moved = fd.Mesh(mesh.nodes + 1.0e-5 * motion, np.asarray(mesh.elements), "tet4")
    with pytest.raises(ValueError, match="original coordinates"):
        evaluate(Sheet(sheet.design, moved, sheet.volume), elastic=elastic)

    def values(delta: float) -> np.ndarray:
        other = fd.Mesh(mesh.nodes + delta * motion, np.asarray(mesh.elements), "tet4")
        trial = evaluate(Sheet(sheet.design, other, sheet.volume))
        return np.r_[trial.objective, trial.moduli[list(WITH_SHEAR)]]

    h = 1.0e-5
    direct = (values(h) - values(-h)) / (2 * h)
    gradient = (design.gradients * motion).sum(axis=(1, 2))
    np.testing.assert_allclose(gradient, direct, rtol=1.0e-4)


def test_five_active_limits() -> None:
    matrix = np.eye(5) + np.ones((5, 5))
    expected = np.arange(1, 6)
    np.testing.assert_allclose(
        multiload.multipliers(matrix, matrix @ expected), expected
    )


def test_active_stiffness_constraints(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unconstrained ascent would reduce both moduli.
    loads = np.array([[1.0, -1.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).reshape(
        3, 3, 1, 1
    )
    monkeypatch.setattr(multiload, "projected", lambda _: (loads, loads))
    design = Design(porous_cube(), np.ones((3, 1)), np.eye(6), np.zeros(0))
    change = multiload.constrained_direction(design, design)
    predicted = loads.reshape(3, 3) @ change.ravel()
    assert np.all(predicted > 0)
