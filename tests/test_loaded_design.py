"""Check the checkpoint seam by comparing independent solver invocations."""

import fedoo as fd
import numpy as np
import pytest
import warp as wp

from fedoo_warp.periodic import periodic_rve_solve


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

    seed = np.random.default_rng(42).normal(size=forward(0).shape)
    result = periodic_rve_solve(mesh, *args, fluctuation_seed=seed)
    predicted = np.sum(result["fluctuation_coordinates"] * direction)
    eps = 1.0e-5
    difference = np.sum(seed * (forward(eps) - forward(-eps))) / (2 * eps)
    np.testing.assert_allclose(predicted, difference, rtol=1.0e-5, atol=1.0e-9)
    with pytest.raises(ValueError, match="fluctuation seeds"):
        periodic_rve_solve(mesh, *args, fluctuation_seed=seed[0])
