from __future__ import annotations

import fedoo as fd
import numpy as np
import pytest
import scipy.sparse as sp

import fedoo_warp as fw
from benchmarks.cases import plate


def test_plate(device: str) -> None:
    problem = plate(11)
    problem.set_solver("direct_scipy")
    problem.solve()
    reference = problem.get_disp().copy()
    problem = plate(11)
    problem.set_solver(fw.solve, device=device)
    problem.solve()
    np.testing.assert_allclose(problem.get_disp(), reference, rtol=1e-9, atol=1e-15)


def test_reuse(device: str) -> None:
    matrix = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(32, 32))
    solver = fw.PreparedCG(matrix, device=device)
    for rhs in (np.zeros(32), np.arange(32.0), np.ones(32)):
        np.testing.assert_allclose(matrix @ solver.solve(rhs), rhs, atol=1e-10)
    with pytest.raises(RuntimeError):
        solver.solve(np.arange(32.0), maxiter=1)
    with pytest.raises(ValueError, match="finite real vector"):
        solver.solve(np.ones(31))
    with pytest.raises(ValueError, match="positive diagonal"):
        fw.PreparedCG(-matrix, device=device)


@pytest.mark.skipif(
    not hasattr(fd.Problem, "constraints"), reason="requires prepared solver support"
)
def test_named_reuse_and_invalidation(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    space = fd.ModelingSpace("2Dstress")
    space.new_variable("Temp")
    mesh = fd.mesh.rectangle_mesh(nx=2, ny=2, elm_type="quad4")
    problem = fd.Problem(sp.eye(4, format="csr"), mesh=mesh, space=space)
    uploads = []
    prepare = fw.solve.prepare

    def track(matrix: sp.csr_matrix, *, device: str, rtol: float) -> object:
        uploads.append(matrix.shape)
        return prepare(matrix, device=device, rtol=rtol)

    monkeypatch.setattr(fw.solve, "prepare", track)
    problem.set_solver("wp_cg", device=device, rtol=1e-10)
    problem.set_reuse_factorization(True)
    problem.bc.add("Neumann", [3], "Temp", 4.0, start_value=0.0)
    for scale in (1.0, 0.5):
        problem.apply_boundary_conditions(scale)
        problem.solve()
        np.testing.assert_allclose(problem.get_X(), [0, 0, 0, 4 * scale])
    assert uploads == [(4, 4)]
    problem.get_A().data *= 2
    problem.invalidate_factorization()
    problem.solve()
    np.testing.assert_allclose(problem.get_X(), [0, 0, 0, 1])
    assert uploads == [(4, 4), (4, 4)]
