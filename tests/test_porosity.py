"""Connectivity of the infinite pore network, including fitted surfaces."""

import fedoo as fd
import numpy as np
import pytest

from examples import multiload as ml
from examples import open_design as od
from examples import pore_nucleation as pn
from examples import porosity as ps
from examples.level_set import Sheet
from examples.periodic_topology import PeriodicCell, initial, raster


def test_periodic_cycles() -> None:
    assert not ps.spans_lattice({(1, 1, 1)})
    # Three independent cycles spanning only the even-parity sublattice.
    pairs = {(1, 1, 0), (1, 0, 1), (0, 1, 1)}
    assert not ps.spans_lattice(pairs)
    assert ps.spans_lattice(pairs | {(0, 0, 1)})
    # The cycle determinants can be coprime without any being a unit.
    assert ps.spans_lattice({(1, 0, 0), (0, 1, 0), (0, 0, 2), (0, 0, 3)})


def test_periodic_patches_and_pockets() -> None:
    mask = np.zeros((12,) * 3, dtype=bool)
    assert not ps.open_pores(mask)
    mask[np.ix_([0, -1], [0, -1], [0, -1])] = True
    assert not ps.open_pores(mask)
    mask[:, 0, 0] = mask[0, :, 0] = True
    assert not ps.open_pores(mask)
    mask[0, 0, :] = True
    assert ps.open_pores(mask)
    mask[2, 2, 2] = True  # A single shared corner leaves a separate pore.
    assert not ps.open_pores(mask)


def test_spline_layouts() -> None:
    def connected(field: np.ndarray) -> bool:
        values = raster(field, 64)
        return ps.open_pores(values > np.quantile(values, 0.39))

    assert not connected(initial())  # Two independent networks.
    for _, field, centers in od.layouts():
        assert connected(field)
        movable = od.movable_controls(field, centers)
        assert np.count_nonzero(~movable) == 19 * len(centers)


def test_interface_tracks_void_connectivity() -> None:
    fd.ModelingSpace("3D")
    grid = fd.mesh.box_mesh(nx=8, ny=8, nz=8, elm_type="hex8")
    ring = np.array([1, 2, 3, 7, 4, 5])
    centers = grid.nodes[grid.elements].mean(axis=1)
    middle = np.isclose(centers, 0.5)

    def connected(void: np.ndarray) -> bool:
        kept = np.asarray(grid.elements)[~void]
        cells = kept[
            :, [[i, j, 0, 6] for i, j in zip(ring, np.roll(ring, -1), strict=True)]
        ].reshape(-1, 4)
        mesh = fd.Mesh(grid.nodes, cells, "tet4")
        cell = PeriodicCell(mesh)
        connected = ps.connected_surface(cell)
        # Compare the reused face count against a separate enumeration.
        assert cell.euler() == PeriodicCell(mesh).euler()
        return connected

    assert not connected(middle.all(axis=1))
    assert not connected(middle[:, :2].all(axis=1))
    channels = middle.sum(axis=1) >= 2
    assert connected(channels)
    assert not connected(channels | np.isclose(centers, 1.5 / 7).all(axis=1))


@pytest.mark.parametrize("copies", [1, 4])
def test_nonmanifold_edge_rejected(copies: int) -> None:
    faces = np.tile([0, 1, 2], (copies, 1))
    assert ps.neighbors(faces, np.zeros((copies, 3, 3), dtype=int)) is None


def test_no_disconnected_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    fd.ModelingSpace("3D")
    sheet = Sheet(initial(), fd.mesh.box_mesh(nx=3, ny=3, nz=3), 0.39)
    ref = ml.Design(sheet, np.ones((3, 1)), np.eye(6), np.zeros(0), ml.WITH_SHEAR)
    monkeypatch.setattr(od, "fit", lambda *_: sheet)
    monkeypatch.setattr(od, "connected_porosity", lambda _: False)
    with pytest.raises(ValueError, match="No connected topology"):
        od.seed(ref, 16)
    with pytest.raises(ValueError, match="Initial design"):
        list(
            ml.iterate(
                ref,
                16,
                1,
                geometry=ml.Geometry(od.connected_porosity, np.ones_like(sheet.design)),
            )
        )
    monkeypatch.setattr(ml, "fit", lambda *_: sheet)
    monkeypatch.setattr(ml, "screen", lambda _: 0)
    monkeypatch.setattr(
        ml, "constrained_direction", lambda *_: np.ones_like(sheet.design)
    )
    checks = iter([True, False, False, False])
    assert not list(
        ml.iterate(
            ref,
            16,
            1,
            geometry=ml.Geometry(lambda _: next(checks), np.ones_like(sheet.design)),
        )
    )
    assert not list(checks)
    monkeypatch.setattr(od.sd, "verify", lambda *_: ref)
    checks = iter([True, False])
    monkeypatch.setattr(od, "connected_porosity", lambda _: next(checks))
    with pytest.raises(ValueError, match="under refinement"):
        od.verify(ref, ref, 24)


def test_unmatched_seam_rejects_trial() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.Mesh(
        np.array([[0.0, 0.4, 0.5], [1.0, 0.4, 0.5], [1.0, 0.2, 0.5], [0.5, 0.2, 0.8]]),
        np.array([[0, 1, 2, 3]]),
        "tet4",
    )
    with pytest.raises(ValueError, match="Unmatched periodic nodes"):
        PeriodicCell(mesh).euler()


@pytest.mark.parametrize(
    ("changed", "connected", "stiff"),
    [(False, True, True), (True, False, True), (True, True, False), (True, True, True)],
)
def test_nucleation_filters(
    monkeypatch: pytest.MonkeyPatch, *, changed: bool, connected: bool, stiff: bool
) -> None:
    fd.ModelingSpace("3D")
    sheet = Sheet(initial(), fd.mesh.box_mesh(nx=3, ny=3, nz=3), 0.39)
    trial = Sheet(sheet.design, sheet.mesh, sheet.volume)
    ref = ml.Design(sheet, np.ones((3, 1)), np.eye(6), np.zeros(0), ml.WITH_SHEAR)
    tensor = np.eye(6)
    if not stiff:
        tensor[5, 5] *= 0.99
    candidate = ml.Design(trial, ref.stress, tensor, ref.gradients, ref.protected)
    direction = np.zeros_like(sheet.design)
    direction[0, 0, 12] = 1
    monkeypatch.setattr(ml, "constrained_direction", lambda *_: direction)
    monkeypatch.setattr(pn, "pierced", lambda _, *, center: center)
    monkeypatch.setattr(pn, "fit", lambda *_: trial)
    monkeypatch.setattr(pn, "screen", lambda s: -9 if s is trial and changed else -8)
    monkeypatch.setattr(pn, "connected_porosity", lambda _: connected)
    monkeypatch.setattr(ml, "evaluate", lambda *_: candidate)
    if changed and connected and stiff:
        center, _ = pn.nucleate(ref, 16)
        np.testing.assert_array_equal(center, [0, 0, 0.75])
    else:
        with pytest.raises(ValueError, match="No connected opening"):
            pn.nucleate(ref, 16)
