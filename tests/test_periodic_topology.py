"""Check periodic control transfer, topology counts and the wall filter."""

from types import SimpleNamespace

import fedoo as fd
import numpy as np
import pytest

from examples import periodic_topology
from examples.level_set import Sheet
from examples.periodic_topology import euler, initial, sample, transfer, wall


def test_native_spline_matches_callback_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(periodic_topology.meshers, "PeriodicSplineField"):
        pytest.skip("Requires the native Meshers spline evaluator")
    field = initial()
    with monkeypatch.context() as native_only:
        native_only.delattr(periodic_topology, "PeriodicSpline")
        native = periodic_topology.mesh_field(field, 12)
    monkeypatch.delattr(periodic_topology.meshers, "PeriodicSplineField")
    callback = periodic_topology.mesh_field(field, 12)
    np.testing.assert_array_equal(native.mesh.nodes, callback.mesh.nodes)
    np.testing.assert_array_equal(native.mesh.elements, callback.mesh.elements)
    assert native.volume == callback.volume


def test_seam_and_transpose() -> None:
    field = initial()
    points = np.array([
        [0.97, 0.5, 0.006],
        [0.15, 0.0, 0.66],
        [0.15, 1.0, 0.66],
        [0.3, 0.24, 0.71],
    ])
    values = sample(field, points)
    np.testing.assert_allclose(values[1], values[2])
    matrix = transfer(points, len(field))
    np.testing.assert_allclose(matrix @ field.ravel(), values, atol=1.0e-14)
    seed = np.arange(len(points))
    np.testing.assert_allclose((matrix.T @ seed) @ field.ravel(), values @ seed)


def test_swept_slab_with_reversed_faces_and_a_periodic_cut() -> None:
    fd.ModelingSpace("3D")
    # Each wall has unit area. The solid crosses the x cut.
    x = np.indices((16,) * 3)[0] / 16
    field = np.minimum(x, 1 - x) - 0.25
    nodes = np.array([[i, j, k] for i in (0.25, 0.75) for j in (0, 1) for k in (0, 1)])
    faces = np.array([[0, 1, 2], [1, 2, 3], [4, 6, 5], [5, 7, 6]])
    mesh = fd.Mesh(nodes.copy(), np.array([[0, 2, 1, 4]]), "tet4")
    sheet = Sheet(field, mesh, 0.5)
    for step in (0.0, -0.02, 0.03):
        prediction = periodic_topology.swept_volume(sheet, faces, field - step)
        assert prediction == pytest.approx(0.5 + 2 * step, abs=1e-14)
    vanished = np.zeros_like(field)
    assert periodic_topology.swept_volume(sheet, faces, vanished) is None
    np.testing.assert_array_equal(mesh.nodes, nodes)


@pytest.mark.parametrize("miss", [False, True])
def test_wall_prediction_requires_fresh_volume_or_restarts_original_fit(
    monkeypatch: pytest.MonkeyPatch,
    *,
    miss: bool,
) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.Mesh(np.vstack((np.zeros(3), np.eye(3))), np.arange(4)[None, :], "tet4")
    field = initial()
    budget = 0.39
    anchor = Sheet(field, mesh, budget), np.array([[0, 1, 2]])
    calls = []

    def build(shifted: np.ndarray) -> Sheet:
        calls.append(shifted)
        return Sheet(shifted, mesh, budget + (0.01 if miss and len(calls) == 1 else 0))

    monkeypatch.setattr(periodic_topology, "swept_volume", lambda *_: budget + 0.001)
    monkeypatch.setattr(periodic_topology, "wall_fits", lambda *_: True)
    fitted = periodic_topology.fit_volume(field, budget, 0.06, build, anchor)
    assert len(calls) == (2 if miss else 1)
    assert fitted is not None
    assert fitted.volume == budget
    original = field - np.quantile(periodic_topology.raster(field, 96), budget)
    assert not np.array_equal(calls[0], original)
    np.testing.assert_array_equal(fitted.design, original if miss else calls[0])


def test_history_excludes_rejected_remesh(monkeypatch: pytest.MonkeyPatch) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.Mesh(np.vstack((np.zeros(3), np.eye(3))), np.arange(4)[None, :], "tet4")
    start = Sheet(initial(), mesh, 0.39)
    rejected = Sheet(initial(), mesh, 0.38)
    accepted = Sheet(initial(), mesh, 0.37)
    trials = iter([start, rejected, accepted])
    forces = iter([10.0, 9.0, 11.0])
    monkeypatch.setattr(periodic_topology, "fit", lambda *_: next(trials))
    monkeypatch.setattr(periodic_topology, "response", lambda *_: (next(forces), None))
    monkeypatch.setattr(periodic_topology, "report", lambda *_: None)
    monkeypatch.setattr(periodic_topology, "direction", lambda *_: initial())

    history = []
    result = periodic_topology.optimize(16, 1, "EPICP", 0.06, history=history)
    assert result is accepted
    assert [force for _, force in history] == [10.0, 11.0]
    assert history[0][0] is start
    assert history[1][0] is accepted


def test_periodic_opening() -> None:
    slab = np.zeros((32,) * 3, dtype=bool)
    slab[:2] = True
    assert wall(slab, 0.125) > 1.0
    slab[-3:] = True
    assert wall(slab, 0.125) <= 1.0
    assert euler(slab) == 0
    slab[:, 9:13, 9:13] = False
    assert euler(slab) == -1


def test_components() -> None:
    solid = np.zeros((20,) * 3, dtype=bool)
    solid[3:7, 3:7, 3:7] = True
    solid[12:16, 12:16, 12:16] = True
    assert euler(solid) == 2


def test_flat_wall_volume_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    # One raster plane represents much more material than the fitting tolerance.
    x = np.indices((16, 16, 16))[0] / 16
    field = 8 * np.minimum(x, 1 - x)

    def slab(
        shifted: np.ndarray, _n: int, *, spline_factory: periodic_topology.SplineFactory
    ) -> SimpleNamespace:
        assert spline_factory is periodic_topology.PeriodicSpline
        # At either interface the spline is linear with slope +/-8.
        return SimpleNamespace(volume=-shifted[0, 0, 0] / 4)

    monkeypatch.setattr(periodic_topology, "mesh_field", slab)
    sheet = periodic_topology.fit(
        field,
        16,
        0.39,
        0.06,
        spline_factory=periodic_topology.PeriodicSpline,
    )
    assert sheet is not None
    assert 0.39 * 0.999 <= sheet.volume <= 0.39


@pytest.mark.parametrize(("size", "n"), [(3, 11), (8, 24), (16, 29)])
def test_tensor_grid_preserves_phase_at_zero(size: int, n: int) -> None:
    rng = np.random.default_rng(42)
    field = rng.normal(size=(size,) * 3)
    # Exact cancellation at a seam, plus a perturbed sign on either side.
    field[0] = 0.0
    field[-1] = -field[1]
    expected = periodic_topology.raster(field, n)
    sampled = periodic_topology.phase_samples(field, n)
    np.testing.assert_allclose(sampled, expected, rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(np.sign(sampled), np.sign(expected))


@pytest.mark.parametrize("radius", [0.8, 1.0, np.sqrt(2.0), 2.4, 3.84, 4.0])
def test_periodic_ball_preserves_wall_decisions(radius: float) -> None:
    n = 21
    diameter = 2 * radius / n
    rng = np.random.default_rng(123)
    for width in (2, 5, 8, 10):
        slab = np.zeros((n,) * 3, dtype=bool)
        slab[:width] = True
        slab = np.roll(slab, -width // 2, axis=0)
        for mask in (slab, slab & (rng.random(slab.shape) > 0.005), np.ones_like(slab)):
            assert periodic_topology.wall_fits(mask, diameter) == (
                wall(mask, diameter) <= 1.0
            )


@pytest.mark.parametrize("width", [2, 3])
def test_unoriented_keys_preserve_tuple_order(width: int) -> None:
    rng = np.random.default_rng(42)
    for size in (17, 3_000_000):
        entities = rng.integers(size, size=(500, width), dtype=np.int32)
        entities[1::2] = entities[::2, ::-1]
        keys = periodic_topology.entity_keys(entities)
        expected = np.unique(np.sort(entities, axis=1), axis=0, return_inverse=True)
        np.testing.assert_array_equal(
            np.unique(keys, return_inverse=True)[1], expected[1].ravel()
        )
