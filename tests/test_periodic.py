"""Periodic material checks independent of Fedoo's execution backend hook."""

import fedoo as fd
import numpy as np
import pytest
import warp as wp

import fedoo_warp as fw

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")


def test_periodic_linear_laminate_matches_analytical() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=5, ny=5, nz=5, elm_type="hex8")
    phases_mat = np.array([[100.0, 40.0], [250.0, 120.0]])
    z_mid = mesh.nodes[mesh.elements, 2].mean(axis=1)
    mat = phases_mat[(z_mid > 0.5).astype(int)]

    def iso_c(k: float, g: float) -> np.ndarray:
        c = np.diag([2.0 * g] * 3 + [g] * 3)
        c[:3, :3] += k - 2.0 * g / 3.0
        return c

    c0, c1 = iso_c(*phases_mat[0]), iso_c(*phases_mat[1])
    idx = [2, 4, 5]
    jump = np.linalg.solve((c0 + c1)[np.ix_(idx, idx)], (c1 - c0)[idx])
    c_exact = 0.5 * (c0 + c1 + (c0 - c1)[:, idx] @ jump)

    c_diag = fw.periodic_effective_stiffness(mesh, mat, multigrid=False)
    c_mg = fw.periodic_effective_stiffness(mesh, mat, multigrid=True)
    np.testing.assert_allclose(c_diag, c_exact, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(c_mg, c_exact, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("law_name", ["NEOHC", "EPCHA", "PRONK_closed"])
def test_periodic_nonlinear_rve_multigrid_matches_diag(law_name: str) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=5, ny=5, nz=5, elm_type="hex8")
    centers = mesh.nodes[mesh.elements].mean(axis=1)
    phases = (np.linalg.norm(centers - 0.5, axis=1) < 0.31).astype(np.int32)
    if law_name == "NEOHC":
        p0 = np.array([3.0, 150.0])
        p1 = p0 * 1.8
        hist = np.array([[[0, 0, 0.05 * s], [0, 0, 0], [0, 0, 0]] for s in (1, 2)])
    elif law_name == "EPCHA":
        p0 = np.array([
            70000.0,
            0.3,
            0.0,
            200.0,
            100.0,
            10.0,
            5000.0,
            50.0,
            2000.0,
            20.0,
        ])
        p1 = p0.copy()
        p1[[0, 3, 4, 6, 8]] *= 1.6
        hist = np.array([[[0, 0, 0.008 * s], [0, 0, 0], [0, 0, 0]] for s in (1, 2)])
    else:
        p0 = np.array([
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
        p1 = p0.copy()
        p1[[0, 4, 6, 7, 8, 10, 11]] *= 2.0
        hist = np.array([[[0, 0, 0.01 * s], [0, 0, 0], [0, 0, 0]] for s in (1, 2)])

    r_diag = fw.periodic_rve_solve(
        mesh, law_name, np.stack([p0, p1]), phases, hist, multigrid=False
    )
    r_mg = fw.periodic_rve_solve(
        mesh, law_name, np.stack([p0, p1]), phases, hist, multigrid=True
    )
    np.testing.assert_allclose(
        r_mg["macro_stress"], r_diag["macro_stress"], rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(
        r_mg["fluctuation"], r_diag["fluctuation"], rtol=1e-7, atol=1e-7
    )


@pytest.mark.parametrize("p", [2e-7, 1e-6, 3e-4])
def test_periodic_root_j2_matches_prescribed_plastic_strain(p: float) -> None:
    """Choose a pure shear so the scalar return equation has a known solution."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 0.5])
    shear = props[0] / (2 * (1 + props[1]))
    hardening = np.sqrt(p) if p >= 1e-6 else 1500 * p - 5e8 * p**2
    yield_strength = props[3] + props[4] * hardening
    history = np.zeros((1, 3, 3))
    history[0, 0, 1] = (yield_strength + 3 * shear * p) / (np.sqrt(3) * shear)
    out = fw.periodic_rve_solve(
        mesh, "EPICP", props, np.zeros(mesh.n_elements, dtype=np.int32), history
    )
    expected = np.zeros(6)
    expected[3] = yield_strength / np.sqrt(3)
    np.testing.assert_allclose(out["macro_stress"][0], expected, atol=1e-10, rtol=1e-12)
