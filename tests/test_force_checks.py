"""Exercise the force checks without a Fedoo execution fork."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

pytest.importorskip("simcoon_warp")

from fedoo.core.newton import force_error

from fedoo_warp.backend import WarpPlaneExecutionBackend
from fedoo_warp.experimental import _Hybrid, _Tangent
from fedoo_warp.plane_kernels import StructuredWarpPlane, UnstructuredWarpPlane
from fedoo_warp.solid_kernels import WarpSolidEngine


def test_small_transverse_load_survives_proportional_load_detection() -> None:
    backend = WarpPlaneExecutionBackend.__new__(WarpPlaneExecutionBackend)
    backend.structured = True
    backend._base_force = None
    backend.engine = SimpleNamespace(set_base_force=np.copy)
    detect = backend._detect_proportional_scale
    assert detect(np.array([np.nan, 0.0])) is None
    assert detect(np.array([1.0, 0.0])) == 1.0
    assert detect(np.array([1.0, 1e-12])) == 1.0
    assert detect(np.array([-2.0, 0.0])) == -2.0
    assert detect(np.zeros(2)) == 0.0
    # Squaring the main force first would round away this second component.
    assert detect(np.array([1.0, 1e-9])) is None
    assert detect(np.array([0.0, 1e-9])) is None


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required")
@pytest.mark.parametrize("grid", ["structured", "unstructured"])
def test_plane_never_commits_nan_force(grid: str) -> None:
    if grid == "structured":
        engine = StructuredWarpPlane(
            3,
            1.0,
            1.0,
            1000.0,
            0.3,
            250.0,
            0.0,
            np.zeros(18, dtype=bool),
            is_eliso=True,
        )
        load = np.zeros(18)
        load[1] = np.nan
        converged, _, _, error = engine.advance(
            ext_force=load, u_bc=None, scale=None, tol_nr=1e-8, max_subiter=0
        )
    else:
        engine = UnstructuredWarpPlane(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            np.array([[0, 1, 2]]),
            1000.0,
            0.3,
            250.0,
            0.0,
            np.zeros(6, dtype=bool),
            is_eliso=True,
        )
        load = np.zeros(6)
        load[1] = np.nan
        converged, _, _, error = engine.advance(
            ext_force=load, u_bc=None, tol_nr=1e-8, max_subiter=0
        )
    assert not converged
    assert not engine.has_trial
    assert np.isinf(error)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required")
def test_solid_rejects_nonfinite_residual_and_overflowing_force_norm() -> None:
    nodes = np.vstack([np.zeros(3), np.eye(3)])
    with wp.ScopedDevice("cuda:0"):
        engine = WarpSolidEngine(
            nodes, np.array([[0, 1, 2, 3]]), "tet4", "ELISO", np.array([1000.0, 0.3])
        )
        load = np.zeros((4, 3))
        engine.trial_fint.zero_()
        engine.ext_force.zero_()
        assert engine._compute_residual() == (True, 0.0)
        load[1, 1] = np.nan
        engine.ext_force.assign(load)
        assert engine._compute_residual() == (False, float("inf"))
        load[1, 1] = 1e200
        engine.trial_fint.assign(load)
        engine.ext_force.assign(load)
        assert engine._compute_residual() == (False, float("inf"))


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -1.0])
def test_invalid_force_reductions_cannot_converge(invalid: float) -> None:
    def scale(norm: float) -> float:
        return max(norm, 1.0)

    assert force_error(9.0, 4.0, scale) == (1.5, 2.0)
    assert force_error(invalid, 1.0, scale) == (np.inf, np.inf)
    assert force_error(0.0, invalid, scale) == (np.inf, np.inf)
    assert force_error(0.0, 1.0, lambda _: invalid) == (np.inf, np.inf)


@pytest.mark.parametrize(
    "law", ["NEOHC", "EPCHA", "EPICP", "ELISO", "ZENER_closed", "PRONK_closed"]
)
def test_missing_solid_properties_fail_before_device_setup(law: str) -> None:
    with pytest.raises(ValueError, match="requires material properties"):
        WarpSolidEngine(np.eye(3), np.array([[0, 1, 2, 3]]), "tet4", law, None)


@pytest.mark.parametrize("legacy", [False, True])
def test_hybrid_constraint_order(*, legacy: bool) -> None:
    free = np.array([0, 2])
    slave = np.array([1])
    problem = SimpleNamespace(
        assembly=SimpleNamespace(
            mesh=SimpleNamespace(n_nodes=1, n_elements=1),
            space=SimpleNamespace(ndim=3),
        )
    )
    if legacy:
        problem._MFext = None
        problem._dof_slave = slave
        problem._dof_free = free
    else:
        problem.constraints = SimpleNamespace(
            slave_dofs=slave, free_dofs=free, has_mpc=False
        )
    backend = _Hybrid(problem, "cpu", 1e-10)
    problem.get_A = lambda: _Tangent(backend, np.eye(6))

    def solve(
        _tangent: np.ndarray, mask: np.ndarray, full: np.ndarray, *, rtol: float
    ) -> np.ndarray:
        np.testing.assert_array_equal(mask, [False, True, False])
        np.testing.assert_array_equal(full, [2, 0, 6])
        assert rtol == pytest.approx(1e-10)
        return full / 2

    backend.engine = SimpleNamespace(hybrid_solve=solve)
    np.testing.assert_array_equal(backend._solve(None, np.array([2, 6])), [1, 3])
