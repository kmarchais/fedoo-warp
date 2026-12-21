import numpy as np
import pytest
import scipy.sparse as sp
from fedoo_warp import PreparedCG, solve

from benchmarks.cases import plate


def test_plate(device):
    p = plate(11)
    p.set_solver("direct_scipy")
    p.solve()
    ref = p.get_disp().copy()
    p = plate(11)
    p.set_solver(solve, device=device)
    p.solve()
    np.testing.assert_allclose(p.get_disp(), ref, rtol=1e-9, atol=1e-15)


def test_reuse(device):
    a = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(32, 32))
    solver = PreparedCG(a, device=device)
    for b in (np.zeros(32), np.arange(32.0), np.ones(32)):
        np.testing.assert_allclose(a @ solver.solve(b), b, atol=1e-10)
    with pytest.raises(RuntimeError):
        solver.solve(np.arange(32.0), maxiter=1)
    with pytest.raises(ValueError):
        solver.solve(np.ones(31))
    with pytest.raises(ValueError):
        PreparedCG(-a, device=device)
