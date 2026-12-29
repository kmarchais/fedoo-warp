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
