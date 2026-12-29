"""Check the checkpoint seam by comparing independent solver invocations."""

from contextlib import ExitStack

import fedoo as fd
import numpy as np
import pytest
import warp as wp

from examples import loaded_design as ld
from examples import multiload as ml
from examples.gyroid.compare import DATA
from examples.mesh_jobs import mesh_pool, schedule
from fedoo_warp.periodic import periodic_rve_solve


@pytest.mark.parametrize("veto", ["surface", "topology", "shear"])
def test_finer_mesh_checks_the_fitted_solid_again(
    monkeypatch: pytest.MonkeyPatch,
    veto: str,
) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.Mesh(np.vstack((np.zeros(3), np.eye(3))), np.arange(4)[None, :], "tet4")
    field = np.zeros((4, 4, 4))
    sheet = ld.Sheet(field, mesh, 0.39)
    ref = ml.Design(sheet, np.zeros((3, 3)), np.eye(6), np.empty(0), ml.WITH_SHEAR)
    with pytest.raises(ValueError, match="finer"):
        ld.Study(ref, 24, 16, verify_cells=24)
    candidate = ld.Sheet(field + 0.01, mesh, 0.38)
    fields = []

    def remesh(values: np.ndarray, n: int) -> ld.Sheet:
        assert n == 28
        fields.append(values)
        return ld.Sheet(values, mesh, 0.39)

    # Fine reference, search candidate, fine candidate. Only Gyz fails.
    tensors = iter(np.diag([1, 1, 1, 1, 1, g]) for g in (1.01, 1.0004, 1.0099))
    monkeypatch.setattr(ld.pt, "mesh_field", remesh)
    screens = []
    monkeypatch.setattr(ld, "_lattice_euler", lambda field: screens.append(field) or 0)
    surfaces = iter([True, veto != "surface"])
    topology = iter([0, int(veto == "topology")])
    monkeypatch.setattr(ld, "connected_surface", lambda _: next(surfaces))
    monkeypatch.setattr(ld.pt.PeriodicCell, "euler", lambda _: next(topology))
    monkeypatch.setattr(ld, "stiffness", lambda _: next(tensors))
    study = ld.Study(ref, 24, 16, verify_cells=28, retain_fields=False)
    assert study.measure(candidate) is None
    np.testing.assert_array_equal(fields, [sheet.design, candidate.design])
    np.testing.assert_array_equal(screens, [candidate.design])
    assert len(list(tensors)) == int(veto != "shear")


def test_predictor_requires_a_pinned_uniform_ramp() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    phases = np.zeros(mesh.n_elements, dtype=np.int32)
    history = np.zeros((2, 3, 3))
    history[:, 2, 2] = [-0.002, 0]
    guess = np.zeros((8, 3))
    args = mesh, "EPICP", ml.PROPERTIES, phases, history
    with pytest.raises(ValueError, match="equal macro strain"):
        periodic_rve_solve(*args, ramp_predictor=guess)
    guess[0, 0] = 1
    with pytest.raises(ValueError, match="pinned"):
        periodic_rve_solve(*args, ramp_predictor=guess)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("law", ["EPICP", "PRONK_closed"])
def test_fluctuations_are_accepted_snapshots(law: str) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    phase = (mesh.nodes[mesh.elements, 0].mean(axis=1) > 0.5).astype(np.int32)
    props = (
        np.array([70000.0, 0.3, 0.0, 200.0, 1000.0, 1.0])
        if law == "EPICP"
        else np.array([
            3000.0,
            0.3,
            0.0,
            2.0,
            1000.0,
            0.25,
            200.0,
            100.0,
            500.0,
            0.2,
            400.0,
            250.0,
        ])
    )
    data = np.stack([props, props.copy()])
    data[1, 0] *= 2.0
    h = np.zeros((3, 3, 3))
    h[:, 0, 0] = [-0.002, -0.004, -0.006]
    result = periodic_rve_solve(
        mesh, law, data, phase, h, dt=0.1, record_fluctuations=True
    )
    path = result["fluctuation_history"]
    assert np.linalg.norm(path[-1] - path[0]) > 0
    for step in (1, 2, 3):
        prefix = periodic_rve_solve(mesh, law, data, phase, h[:step], dt=0.1)
        assert "fluctuation_history" not in prefix
        np.testing.assert_allclose(path[step - 1], prefix["fluctuation"], atol=1.0e-11)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_plastic_history_pullback() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=4, ny=4, nz=4, elm_type="hex8")
    phase = (mesh.nodes[mesh.elements, 0].mean(axis=1) > 0.55).astype(np.int32)
    props = np.array([
        [70000.0, 0.3, 0.0, 200.0, 1000.0, 1.0],
        [48000.0, 0.3, 0.0, 160.0, 1200.0, 1.0],
    ])
    history = np.zeros((3, 3, 3))
    history[:, 0, 0] = [-0.002, -0.004, -0.006]
    direction = np.sin(mesh.nodes * 2 * np.pi)
    args = ("EPICP", props, phase, history)

    def forward(h: float) -> np.ndarray:
        other = fd.Mesh(mesh.nodes + h * direction, mesh.elements, "hex8")
        return periodic_rve_solve(other, *args, record_fluctuations=True)[
            "fluctuation_history"
        ]

    path = forward(0)
    seed = np.random.default_rng(42).normal(size=path.shape)
    with pytest.raises(ValueError, match="sensitivity objective"):
        periodic_rve_solve(mesh, *args, replay_fluctuations=path)
    result = periodic_rve_solve(
        mesh, *args, fluctuation_seed=seed, multigrid="auxiliary"
    )
    replay = periodic_rve_solve(
        mesh, *args, fluctuation_seed=seed, replay_fluctuations=path
    )
    assert replay["cg_iterations"] == 0 < result["cg_iterations"]
    for key in ("macro_stress", "fluctuation_coordinates"):
        np.testing.assert_allclose(replay[key], result[key], rtol=1.0e-7, atol=1.0e-11)
    predicted = np.sum(replay["fluctuation_coordinates"] * direction)
    eps = 1.0e-5
    difference = np.sum(seed * (forward(eps) - forward(-eps))) / (2 * eps)
    np.testing.assert_allclose(predicted, difference, rtol=1.0e-5, atol=1.0e-9)
    with pytest.raises(ValueError, match="fluctuation seeds"):
        periodic_rve_solve(mesh, *args, fluctuation_seed=seed[0])
    stale = path.copy()
    stale[1, 0, 3] += 1.0e-4
    with pytest.raises(ValueError, match=r"equilibrium.*step 2"):
        periodic_rve_solve(
            mesh, *args, fluctuation_seed=seed, replay_fluctuations=stale
        )
    for invalid in (path[:-1], path + 1, path * np.nan):
        with pytest.raises(ValueError, match="replay"):
            periodic_rve_solve(
                mesh, *args, fluctuation_seed=seed, replay_fluctuations=invalid
            )


def test_lattice_check_distinguishes_the_connected_design() -> None:
    with np.load(DATA / "start.npz") as data:
        field = data["field"]
    assert ld._lattice_euler(ld.pt.initial()) is None
    assert ld._lattice_euler(field) == -9


def test_parallel_mesh_uses_exact_fitted_field() -> None:
    fd.ModelingSpace("3D")
    original = ld.pt.initial()
    field = original.copy()
    with mesh_pool() as pool, ExitStack() as tasks:
        collect = schedule(pool, tasks, field, 8, None)
        field.fill(0.0)
        serial = ld.pt.mesh_field(original, 8, expected_components=None)
        parallel = collect()
    np.testing.assert_array_equal(parallel.design, original)
    np.testing.assert_array_equal(parallel.mesh.nodes, serial.mesh.nodes)
    np.testing.assert_array_equal(parallel.mesh.elements, serial.mesh.elements)
    assert parallel.volume == serial.volume
