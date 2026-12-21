"""Backend-agnostic Fedoo execution & assembly acceleration powered by NVIDIA Warp.

Attach to any supported ``fedoo.problem.NonLinear`` problem with one call::

    import fedoo_warp

    backend = fedoo_warp.attach(problem)
    problem.nlsolve(...)

Zero custom C++/CUDA DLLs are required: all 2D/3D geometry, constitutive laws,
matrix-free BPX-CG, Block-Jacobi PCG and BSR solvers run in pure Python + Warp.
"""

from __future__ import annotations

import warnings
import weakref
from dataclasses import dataclass
from math import isqrt
from typing import Any, Literal

import numpy as np
from scipy.sparse.linalg import LinearOperator

try:
    from fedoo.core.execution import StepResult  # ty: ignore[import-not-found]
except ImportError:

    @dataclass(frozen=True)
    class StepResult:  # type: ignore[no-redef]
        displacement: np.ndarray | None
        n_iter: int
        converged: bool
        nr_error: float
        state_published: bool
        constraints_verified: bool = False


from .plane_kernels import StructuredWarpPlane, UnstructuredWarpPlane
from .point_law import PlaneStrainLaw
from .solid_kernels import WarpSolidEngine, _reference_rule


def _check_solid_quadrature(assembly: Any) -> None:
    _, weights = _reference_rule(assembly.mesh.elm_type)
    if assembly.n_elm_gp != len(weights):
        raise ValueError(
            f"Warp requires {len(weights)} Gauss points per {assembly.mesh.elm_type} "
            f"element, got {assembly.n_elm_gp}"
        )


class DeviceStatev:
    """Lazy view of an 8-row EPICP Statev array stored on the Warp device.

    Indexing ``statev[1]`` (equivalent plastic strain ``P``) downloads only that
    single row. Any other indexing or NumPy conversion materializes the full
    ``(8, n_elem)`` array once and caches it.
    """

    def __init__(self, n_elem: int, load_p, load_state5):
        self.shape = (8, n_elem)
        self.ndim = 2
        self.dtype = np.dtype(np.float64)
        self._load_p = load_p
        self._load_state5 = load_state5
        self._p: np.ndarray | None = None
        self._full: np.ndarray | None = None

    def _materialize(self) -> np.ndarray:
        if self._full is None:
            s5 = self._load_state5()
            out = np.empty(self.shape, dtype=np.float64)
            out[0] = 0.0
            out[1:6] = s5
            out[6:] = 0.0
            self._full = out
            self._p = out[1]
        return self._full

    def detach(self) -> None:
        self._materialize()

    def __getitem__(self, key):
        if self._full is not None:
            return self._full[key]
        if key == 1 or (isinstance(key, tuple) and len(key) == 1 and key[0] == 1):
            if self._p is None:
                self._p = self._load_p()
            return self._p
        return self._materialize()[key]

    def __array__(self, dtype=None, copy=None):
        arr = self._materialize()
        if dtype is not None:
            return arr.astype(dtype, copy=bool(copy))
        return arr.copy() if copy else arr

    def copy(self) -> np.ndarray:
        return self._materialize().copy()


def _detect_regular_tri3_grid(mesh) -> tuple[int, float, float] | None:
    """Detect a regular row-major (2^k + 1) x (2^k + 1) rectangle tri3 grid."""
    if mesh.elm_type != "tri3":
        return None
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] != 2:
        return None
    n_nodes = len(nodes)
    side = isqrt(n_nodes)
    if side < 3 or side * side != n_nodes or ((side - 1) & (side - 2)) != 0:
        return None
    s = side - 1
    elems = np.asarray(mesh.elements)
    if elems.shape != (2 * s * s, 3):
        return None
    coords = nodes.reshape(side, side, 2)
    x0, x1 = float(coords[0, 0, 0]), float(coords[0, -1, 0])
    y0, y1 = float(coords[0, 0, 1]), float(coords[-1, 0, 1])
    lx, ly = x1 - x0, y1 - y0
    if not (lx > 0.0 and ly > 0.0):
        return None
    xs = np.linspace(x0, x1, side)
    ys = np.linspace(y0, y1, side)[:, None]
    if not (
        np.allclose(coords[:, :, 0], xs, rtol=1e-12, atol=1e-12)
        and np.allclose(coords[:, :, 1], ys, rtol=1e-12, atol=1e-12)
    ):
        return None
    # Verify connectivity in-place without allocating a giant copy
    ids = np.arange(n_nodes, dtype=elems.dtype).reshape(side, side)
    e4 = elems.reshape(s, 2, s, 3)
    if not (
        np.array_equal(e4[:, 0, :, 0], ids[:-1, :-1])
        and np.array_equal(e4[:, 0, :, 1], ids[:-1, 1:])
        and np.array_equal(e4[:, 0, :, 2], ids[1:, :-1])
        and np.array_equal(e4[:, 1, :, 0], ids[:-1, 1:])
        and np.array_equal(e4[:, 1, :, 1], ids[1:, 1:])
        and np.array_equal(e4[:, 1, :, 2], ids[1:, :-1])
    ):
        return None
    return side, lx, ly


def _extract_plane_material(
    law,
) -> tuple[bool, float, float, float, float] | None:
    """Return (is_eliso, E, nu, sigma_y, H) for supported 2D plane laws, else None."""
    import fedoo as fd

    if isinstance(law, PlaneStrainLaw):
        # Point laws own their tangent. The scale only weights grid corrections.
        return True, law.scale, 0.0, 0.0, 0.0

    if isinstance(law, fd.constitutivelaw.ElasticIsotrop):
        e = float(law.E)
        nu = float(law.nu)
        if e > 0.0 and -1.0 < nu < 0.5:
            return True, e, nu, 0.0, 0.0
        return None

    name = getattr(law, "umat_name", None)
    if name == "ELISO":
        props = np.asarray(law.props, dtype=np.float64)
        if props.ndim == 2 and props.shape[1] == 1:
            props = props[:, 0]
        if props.ndim == 1 and len(props) >= 2 and (len(props) == 2 or props[2] == 0.0):
            e, nu = float(props[0]), float(props[1])
            if e > 0.0 and -1.0 < nu < 0.5:
                return True, e, nu, 0.0, 0.0
        return None

    if name != "EPICP":
        return None
    props = np.asarray(law.props, dtype=np.float64)
    if props.ndim == 2 and props.shape[1] == 1:
        props = props[:, 0]
    if props.ndim != 1 or len(props) != 6 or not np.isfinite(props).all():
        return None
    young, poisson, alpha, sy, h, m = [float(v) for v in props]
    if (
        alpha != 0.0
        or m != 1.0
        or not (young > 0.0 and -1.0 < poisson < 0.5 and sy > 0.0 and h >= 0.0)
    ):
        return None
    return False, young, poisson, sy, h


def _extract_solid_material(law, nlgeom: Any) -> tuple[str, np.ndarray] | None:
    """Return (law_name, props_1d) for supported 3D Warp resident laws, else None."""
    import fedoo as fd

    if isinstance(law, fd.constitutivelaw.ElasticIsotrop):
        if nlgeom:
            return None
        e = float(law.E)
        nu = float(law.nu)
        if e > 0.0 and -1.0 < nu < 0.5:
            return "ELISO", np.array([e, nu], dtype=np.float64)
        return None

    name = getattr(law, "umat_name", None)
    if name not in ("ELISO", "EPICP", "EPCHA", "NEOHC", "ZENER_closed", "PRONK_closed"):
        return None
    props = np.asarray(law.props, dtype=np.float64)
    if props.ndim == 2 and props.shape[1] == 1:
        props = props[:, 0]
    if props.ndim != 1 or not np.isfinite(props).all():
        return None
    if name == "NEOHC":
        if nlgeom != "TL" or len(props) != 2 or not (props[0] > 0.0 and props[1] > 0.0):
            return None
        return "NEOHC", props.copy()
    if nlgeom:
        return None
    if name == "ELISO":
        if len(props) < 2 or (len(props) > 2 and props[2] != 0.0):
            return None
        return "ELISO", props[:2].copy()
    if name == "EPICP":
        if (
            len(props) != 6
            or props[2] != 0.0
            or props[5] not in (0.5, 1.0)
            or props[0] <= 0
            or not -1 < props[1] < 0.5
            or props[3] <= 0
            or props[4] < 0
        ):
            return None
        return "EPICP", props.copy()
    if name == "EPCHA":
        if len(props) != 10 or props[2] != 0.0:
            return None
        return "EPCHA", props.copy()
    if name in ("ZENER_closed", "PRONK_closed"):
        if len(props) < 7 or props[2] != 0.0:
            return None
        return name, props.copy()
    return None


def _effective_nlgeom(problem: Any, assembly: Any) -> Any:
    wf_nl = getattr(assembly.weakform, "nlgeom", None)
    if wf_nl is not None:
        return wf_nl
    pb_nl = getattr(problem, "nlgeom", None)
    if pb_nl is not None:
        return pb_nl
    return getattr(assembly, "_nlgeom", False)


def _problem_has_mpc(problem: Any) -> bool:
    return any(
        getattr(bc, "bc_type", None) == "MPC" or type(bc).__name__ == "MPC"
        for bc in problem.bc.list_all()
    )


def _is_standard_stress_eq(assembly: Any) -> bool:
    import fedoo as fd

    return (
        not hasattr(assembly, "list_assembly")
        and type(assembly.weakform) is fd.weakform.StressEquilibrium
        and not assembly.mesh_change
        and not assembly.mat_lumping
        and assembly.weakform.incompressibility is None
    )


class WarpPlaneExecutionBackend:
    """Pure-Warp GPU-resident 2D tri3 execution backend for Fedoo NonLinear."""

    supports_adaptive_dt = True

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        verify: Literal["backend", "cpu"] = "backend",
        cg_rtol: float = 1e-4,
    ):
        self.problem = problem
        self.assembly = problem.assembly
        self.mesh = self.assembly.mesh
        self.device = device
        self.verify = verify
        self.verify_cpu = verify == "cpu"
        self.cg_rtol = float(cg_rtol)

        if (
            self.assembly.space.ndim != 2
            or self.assembly.space.get_dimension() != "2Dplane"
        ):
            raise ValueError("WarpPlaneExecutionBackend requires 2Dplane space")
        if _effective_nlgeom(problem, self.assembly):
            raise ValueError(
                "WarpPlaneExecutionBackend requires small-strain (nlgeom=False)"
            )
        if not _is_standard_stress_eq(self.assembly):
            raise ValueError(
                "WarpPlaneExecutionBackend requires standard StressEquilibrium"
            )
        if self.mesh.elm_type != "tri3" or self.assembly.n_elm_gp != 1:
            raise ValueError("WarpPlaneExecutionBackend requires tri3 with n_elm_gp=1")
        law = self.assembly.weakform.constitutivelaw
        if (
            hasattr(law, "get_local_frame")
            and law.get_local_frame(self.assembly) is not None
        ):
            raise ValueError(
                "WarpPlaneExecutionBackend does not support rotated local frames"
            )
        mat = _extract_plane_material(law)
        if mat is None:
            raise ValueError(
                "Unsupported 2D plane constitutive law for resident Warp backend"
            )
        self.is_eliso, young, poisson, sy, h = mat

        self.n_nodes = self.mesh.n_nodes
        self.n_dof = 2 * self.n_nodes
        self.n_elem = self.mesh.n_elements

        fixed = np.zeros(self.n_dof, dtype=bool)
        grid = _detect_regular_tri3_grid(self.mesh)
        if grid is not None:
            side, lx, ly = grid
            self.structured = True
            self.engine: Any = StructuredWarpPlane(
                side,
                lx,
                ly,
                young,
                poisson,
                sy,
                h,
                fixed,
                is_eliso=self.is_eliso,
                device=device,
            )
        else:
            self.structured = False
            self.engine = UnstructuredWarpPlane(
                self.mesh.nodes,
                self.mesh.elements,
                young,
                poisson,
                sy,
                h,
                fixed,
                is_eliso=self.is_eliso,
                device=device,
            )

        if isinstance(law, PlaneStrainLaw):
            self.engine.point_eval = law.bind(self.engine, self.structured)

        self._last_dof_slave: np.ndarray | None = None
        self._fixed_mask = np.zeros(self.n_dof, dtype=bool)
        self._base_force: np.ndarray | None = None
        self._base_force_norm2 = 0.0
        self._base_force_idx = 0
        self._live_statevs: list[weakref.ref[DeviceStatev]] = []
        self._u_committed_host: np.ndarray | None = None
        self.total_cg_iterations = 0

    def _detach_live_statevs(self) -> None:
        if not self._live_statevs:
            return
        # Drop Fedoo's own container references first so only user-held proxies detach.
        for container in (self.assembly.sv, self.assembly.sv_start):
            if dict.__contains__(container, "Statev") and isinstance(
                dict.__getitem__(container, "Statev"), DeviceStatev
            ):
                dict.pop(container, "Statev", None)
        for ref in self._live_statevs:
            sv = ref()
            if sv is not None:
                sv.detach()
        self._live_statevs.clear()

    def _sync_mask(self, pb: Any) -> None:
        slave = pb._dof_slave
        if self._last_dof_slave is slave:
            return
        if (
            self._last_dof_slave is not None
            and len(self._last_dof_slave) == len(slave)
            and np.array_equal(self._last_dof_slave, slave)
        ):
            self._last_dof_slave = slave
            return
        self._fixed_mask.fill(False)
        if len(slave):
            self._fixed_mask[slave] = True
        self.engine.set_mask(self._fixed_mask)
        self._last_dof_slave = slave

    def _detect_proportional_scale(self, f_ext: np.ndarray) -> float | None:
        if not self.structured:
            return None
        if self._base_force is None:
            idx = int(np.argmax(np.abs(f_ext)))
            if f_ext[idx] != 0.0:
                self._base_force = np.ascontiguousarray(f_ext, dtype=np.float64).copy()
                self._base_force_norm2 = float(
                    np.dot(self._base_force, self._base_force)
                )
                self._base_force_idx = idx
                self.engine.set_base_force(self._base_force)
                return 1.0
            return None
        s = float(f_ext[self._base_force_idx] / self._base_force[self._base_force_idx])
        if s == 0.0:
            if not np.any(f_ext):
                return 0.0
            return None
        f_norm2 = float(np.dot(f_ext, f_ext))
        cross = float(np.dot(f_ext, self._base_force))
        diff2 = f_norm2 - 2.0 * s * cross + (s * s) * self._base_force_norm2
        if diff2 <= (1e-22) * max(f_norm2, 1.0):
            return s
        return None

    def initialize(self, pb: Any) -> None:
        self._last_dof_slave = None
        self._base_force = None

    def _publish_lazy_state(self, pb: Any) -> None:
        from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

        a = pb.assembly
        eng = self.engine
        ne = self.n_elem

        def load_stress():
            out = np.empty((6, ne), dtype=np.float64)
            eng.download_stress6_into(out)
            return StressTensorList(out)

        def load_strain():
            return StrainTensorList(eng.download_strain6())

        def load_wm():
            return eng.download_wm()

        def load_d():
            return -eng.download_fint()

        a.sv.set_lazy("Stress", load_stress)
        a.sv.set_lazy("Strain", load_strain)
        if not self.is_eliso:

            def load_statev():
                dsv = DeviceStatev(ne, eng.download_p, eng.download_state5)
                self._live_statevs.append(weakref.ref(dsv))
                return dsv

            a.sv.set_lazy("Statev", load_statev)
            a.sv.set_lazy("Wm", load_wm)
        pb._set_lazy_D(load_d)

    def solve_increment(self, pb: Any, max_subiter: int, tol_nr: float) -> StepResult:
        if pb._MFext is not None:
            raise ValueError("WarpPlaneExecutionBackend does not support MPCs")
        self._detach_live_statevs()
        self._sync_mask(pb)
        f_ext = np.asarray(pb.get_B(), dtype=np.float64)
        scale = self._detect_proportional_scale(f_ext)

        slave = pb._dof_slave
        u_bc: np.ndarray | None = None
        if len(slave) and np.any(pb._Xbc[slave] != 0.0):
            if self._u_committed_host is None:
                self._u_committed_host = self.engine.download_u()
            u_bc = self._u_committed_host.copy()
            u_bc[slave] += pb._Xbc[slave]

        if self.structured:
            conv, n_iter, cg_it, err = self.engine.advance(
                ext_force=None if scale is not None else f_ext,
                u_bc=u_bc,
                scale=scale,
                tol_nr=tol_nr,
                max_subiter=max_subiter,
                cg_rtol=self.cg_rtol,
            )
        else:
            conv, n_iter, cg_it, err = self.engine.advance(
                ext_force=f_ext,
                u_bc=u_bc,
                tol_nr=tol_nr,
                max_subiter=max_subiter,
                cg_rtol=self.cg_rtol,
            )
        self.total_cg_iterations += cg_it
        if not conv:
            return StepResult(None, n_iter, False, err, False, False)

        if self.verify_cpu:
            total_u = self.engine.download_u()
            return StepResult(total_u, n_iter, True, err, False, False)

        self._publish_lazy_state(pb)
        pb._set_lazy_displacement(self.engine.download_u)
        return StepResult(None, n_iter, True, err, True, True)

    def commit(self, pb: Any) -> None:
        self._detach_live_statevs()
        self.engine.commit()
        self._u_committed_host = None
        if not self.verify_cpu:
            self._publish_lazy_state(pb)
            pb._set_lazy_displacement(self.engine.download_u)

    def rollback(self, pb: Any) -> None:
        self._detach_live_statevs()
        self.engine.rollback()
        if not self.verify_cpu:
            self._publish_lazy_state(pb)
            pb._set_lazy_displacement(self.engine.download_u)


class WarpHybridPlaneBackend:
    """Keep Fedoo Newton & any Python/Simcoon material law; run 2D tri3 kinematics/forces/solve on Warp."""

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        rtol: float = 1e-10,
        reuse_elastic: bool = False,
    ):
        self.problem = problem
        self.assembly = problem.assembly
        self.mesh = self.assembly.mesh
        self.device = device
        self.rtol = float(rtol)
        self.n_nodes = self.mesh.n_nodes
        self.n_dof = 2 * self.n_nodes
        self.n_elem = self.mesh.n_elements

        fixed = np.zeros(self.n_dof, dtype=bool)
        grid = _detect_regular_tri3_grid(self.mesh)
        if grid is not None:
            side, lx, ly = grid
            self.structured = True
            self.engine: Any = StructuredWarpPlane(
                side, lx, ly, 1.0, 0.3, 1.0, 0.0, fixed, is_eliso=True, device=device
            )
        else:
            self.structured = False
            self.engine = UnstructuredWarpPlane(
                self.mesh.nodes,
                self.mesh.elements,
                1.0,
                0.3,
                1.0,
                0.0,
                fixed,
                is_eliso=True,
                device=device,
            )
        self._last_slave: np.ndarray | None = None
        self._fixed_mask = np.zeros(self.n_dof, dtype=bool)
        self.assembly.set_backend(self)
        if reuse_elastic:
            self.assembly.set_matrix_cache_key(self._elastic_key)
        self.problem.set_solver(self._solve)

    @staticmethod
    def _elastic_key(assembly):
        sv = assembly.sv
        if "Statev" in sv:
            st = sv["Statev"]
            if isinstance(st, np.ndarray) and st.shape[0] > 1 and not np.any(st[1]):
                return ("elastic", assembly.n_gauss_points)
        return None

    def _extract_c6(self, tangent) -> np.ndarray:
        t = np.asarray(tangent, dtype=np.float64)
        if t.shape == (6, 6):
            vals = t[[0, 0, 0, 1, 1, 3], [0, 1, 3, 1, 3, 3]]
            return np.repeat(vals[:, None], self.n_elem, axis=1)
        if t.strides[2] == 0:
            vals = t[[0, 0, 0, 1, 1, 3], [0, 1, 3, 1, 3, 3], 0]
            return np.repeat(vals[:, None], self.n_elem, axis=1)
        return np.ascontiguousarray(
            t[[0, 0, 0, 1, 1, 3], [0, 1, 3, 1, 3, 3]], dtype=np.float64
        )

    def gradient(self, assembly, displacement):
        if assembly._nlgeom or assembly.mesh_change:
            return None
        u = np.asarray(displacement, dtype=np.float64)
        if u.shape != (self.n_dof,):
            return None
        return self.engine.hybrid_grad(u)

    def vector(self, assembly):
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        stress = np.asarray(assembly.sv["Stress"], dtype=np.float64)
        if stress.shape != (6, self.n_elem):
            return None
        s3 = np.ascontiguousarray(stress[[0, 1, 3]], dtype=np.float64)
        return -self.engine.hybrid_vector(s3)

    def operator(self, assembly):
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        if self.problem._MFext is not None or _problem_has_mpc(self.problem):
            # Let Fedoo handle arbitrary MPCs through standard sparse elimination
            return None
        c6 = self._extract_c6(assembly.sv["TangentMatrix"])
        eng = self.engine
        n_dof = self.n_dof

        def apply(u):
            if not np.any(u):
                return np.zeros(n_dof, dtype=np.float64)
            g = eng.hybrid_grad(np.asarray(u, dtype=np.float64))
            ex, ey, gam = g[0, 0], g[1, 1], g[0, 1] + g[1, 0]
            s3 = np.empty((3, self.n_elem), dtype=np.float64)
            s3[0] = c6[0] * ex + c6[1] * ey + c6[2] * gam
            s3[1] = c6[1] * ex + c6[3] * ey + c6[4] * gam
            s3[2] = c6[2] * ex + c6[4] * ey + c6[5] * gam
            return eng.hybrid_vector(s3)

        class _WarpPlaneOp(LinearOperator):
            def __init__(self):
                super().__init__(dtype=np.dtype(np.float64), shape=(n_dof, n_dof))
                self._warp_c6 = c6

            def _matvec(self, x):
                return apply(x)

            def _rmatvec(self, x):
                return apply(x)

        return _WarpPlaneOp()

    def _solve(self, matrix, rhs):
        if self.problem._MFext is not None:
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        c6 = getattr(self.problem.get_A(), "_warp_c6", None)
        if c6 is None:
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        pb = self.problem
        slave = pb._dof_slave
        if self._last_slave is not slave:
            self._fixed_mask.fill(False)
            if len(slave):
                self._fixed_mask[slave] = True
            self.engine.set_mask(self._fixed_mask)
            self._last_slave = slave
        rhs_full = np.zeros(self.n_dof, dtype=np.float64)
        rhs_full[pb._dof_free] = rhs
        x_full = self.engine.hybrid_solve(c6, rhs_full, rtol=self.rtol)
        return x_full[pb._dof_free]


class WarpSolidExecutionBackend:
    """Pure-Warp GPU-resident 3D solid execution backend (hex8, hex20, tet4, tet10)."""

    supports_adaptive_dt = True

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        verify: Literal["backend", "cpu"] = "backend",
    ):
        self.problem = problem
        self.assembly = problem.assembly
        self.mesh = self.assembly.mesh
        self.device = device
        self.verify = verify
        self.verify_cpu = verify == "cpu"

        if self.assembly.space.ndim != 3:
            raise ValueError("WarpSolidExecutionBackend requires 3D space")
        if not _is_standard_stress_eq(self.assembly):
            raise ValueError(
                "WarpSolidExecutionBackend requires standard StressEquilibrium"
            )
        if self.mesh.elm_type not in ("hex8", "hex20", "tet4", "tet10"):
            raise ValueError(f"Unsupported 3D element type {self.mesh.elm_type!r}")
        law = self.assembly.weakform.constitutivelaw
        if (
            hasattr(law, "get_local_frame")
            and law.get_local_frame(self.assembly) is not None
        ):
            raise ValueError(
                "WarpSolidExecutionBackend does not support rotated local frames"
            )
        mat = _extract_solid_material(law, _effective_nlgeom(problem, self.assembly))
        if mat is None:
            raise ValueError(
                "Unsupported 3D constitutive law for resident Warp backend"
            )
        self.law_name, props = mat
        _check_solid_quadrature(self.assembly)
        self.n_nodes = self.mesh.n_nodes
        self.n_dof = 3 * self.n_nodes
        self.engine = WarpSolidEngine(
            self.mesh.nodes,
            self.mesh.elements,
            self.mesh.elm_type,
            self.law_name,
            props,
            device=device,
        )
        self._fixed_mask = np.zeros(self.n_dof, dtype=bool)
        self._u_committed_host: np.ndarray | None = None

    def initialize(self, pb: Any) -> None:
        self._u_committed_host = None

    def _publish_lazy_state(self, pb: Any) -> None:
        from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

        a = pb.assembly
        eng = self.engine

        a.sv.set_lazy("Stress", lambda: StressTensorList(eng.download_stress()))
        a.sv.set_lazy("Strain", lambda: StrainTensorList(eng.download_strain()))
        a.sv.set_lazy("Wm", eng.download_wm)
        if self.law_name != "ELISO":
            a.sv.set_lazy("Statev", eng.download_statev)
        if self.law_name == "NEOHC":
            a.sv.set_lazy("F", eng.download_F)

            def load_pk2():
                s = eng.download_stress()
                F = eng.download_F()  # (3, 3, n_gp)
                n_gp = F.shape[2]
                Fm = np.transpose(F, (2, 0, 1))
                J = np.linalg.det(Fm)
                Finv = np.linalg.inv(Fm)
                sig = np.zeros((n_gp, 3, 3), dtype=np.float64)
                sig[:, 0, 0] = s[0]
                sig[:, 1, 1] = s[1]
                sig[:, 2, 2] = s[2]
                sig[:, 0, 1] = sig[:, 1, 0] = s[3]
                sig[:, 0, 2] = sig[:, 2, 0] = s[4]
                sig[:, 1, 2] = sig[:, 2, 1] = s[5]
                pk2 = J[:, None, None] * (Finv @ sig @ np.swapaxes(Finv, -1, -2))
                out = np.empty((6, n_gp), dtype=np.float64)
                out[0] = pk2[:, 0, 0]
                out[1] = pk2[:, 1, 1]
                out[2] = pk2[:, 2, 2]
                out[3] = pk2[:, 0, 1]
                out[4] = pk2[:, 0, 2]
                out[5] = pk2[:, 1, 2]
                return StressTensorList(out)

            a.sv.set_lazy("PK2", load_pk2)
        pb._set_lazy_D(lambda: -eng.download_fint_flat())

    def solve_increment(self, pb: Any, max_subiter: int, tol_nr: float) -> StepResult:
        if pb._MFext is not None:
            raise ValueError("WarpSolidExecutionBackend does not support MPCs")
        self._fixed_mask.fill(False)
        slave = pb._dof_slave
        if len(slave):
            self._fixed_mask[slave] = True
        if self._u_committed_host is None:
            self._u_committed_host = self.engine.download_u_flat()
        u_bc = self._u_committed_host.copy()
        if len(slave):
            u_bc[slave] += pb._Xbc[slave]
        f_ext = np.asarray(pb.get_B(), dtype=np.float64)

        conv, n_iter, err = self.engine.advance(
            fixed_dof=self._fixed_mask,
            u_bc_flat=u_bc,
            ext_force_flat=f_ext,
            dt=float(pb.dtime),
            tol_nr=tol_nr,
            elastic_initial_guess=bool(
                pb.nr_parameters.get("elastic_initial_guess", False)
            ),
            max_subiter=max_subiter,
        )
        if not conv:
            return StepResult(None, n_iter, False, err, False, False)
        if self.verify_cpu:
            return StepResult(
                self.engine.download_u_flat(), n_iter, True, err, False, False
            )
        self._publish_lazy_state(pb)
        pb._set_lazy_displacement(self.engine.download_u_flat)
        return StepResult(None, n_iter, True, err, True, True)

    def commit(self, pb: Any) -> None:
        self.engine.commit()
        self._u_committed_host = None
        if not self.verify_cpu:
            self._publish_lazy_state(pb)
            pb._set_lazy_displacement(self.engine.download_u_flat)

    def rollback(self, pb: Any) -> None:
        self.engine.rollback()
        if not self.verify_cpu:
            self._publish_lazy_state(pb)
            pb._set_lazy_displacement(self.engine.download_u_flat)


class WarpHybridSolidBackend:
    """Keep Fedoo Newton & any 3D Python/Simcoon law; run 3D gradients, forces and BSR-PCG on Warp."""

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        rtol: float = 1e-10,
    ):
        self.problem = problem
        self.assembly = problem.assembly
        self.mesh = self.assembly.mesh
        self.device = device
        self.rtol = float(rtol)
        _check_solid_quadrature(self.assembly)
        self.n_nodes = self.mesh.n_nodes
        self.n_dof = 3 * self.n_nodes
        self.engine = WarpSolidEngine(
            self.mesh.nodes,
            self.mesh.elements,
            self.mesh.elm_type,
            "HYBRID",
            None,
            device=device,
        )
        self._fixed_mask = np.zeros(self.n_dof, dtype=bool)
        self.assembly.set_backend(self)
        self.problem.set_solver(self._solve)

    def gradient(self, assembly, displacement):
        if assembly._nlgeom or assembly.mesh_change:
            return None
        u = np.asarray(displacement, dtype=np.float64)
        if u.shape != (self.n_dof,):
            return None
        return self.engine.hybrid_grad(u)

    def vector(self, assembly):
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        stress = np.asarray(assembly.sv["Stress"], dtype=np.float64)
        if stress.shape != (6, self.engine.n_gp):
            return None
        return -self.engine.hybrid_vector(stress)

    def operator(self, assembly):
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        if self.problem._MFext is not None or _problem_has_mpc(self.problem):
            return None
        tang = assembly.sv["TangentMatrix"]
        n_dof = self.n_dof
        eng = self.engine

        def apply(u):
            if not np.any(u):
                return np.zeros(n_dof, dtype=np.float64)
            g = eng.hybrid_grad(np.asarray(u, dtype=np.float64))
            e = np.empty((6, eng.n_gp), dtype=np.float64)
            e[0] = g[0, 0]
            e[1] = g[1, 1]
            e[2] = g[2, 2]
            e[3] = g[0, 1] + g[1, 0]
            e[4] = g[0, 2] + g[2, 0]
            e[5] = g[1, 2] + g[2, 1]
            t = np.asarray(tang, dtype=np.float64)
            s = np.einsum("ijg,jg->ig", t, e) if t.ndim == 3 else t @ e
            return eng.hybrid_vector(s)

        class _WarpSolidOp(LinearOperator):
            def __init__(self):
                super().__init__(dtype=np.dtype(np.float64), shape=(n_dof, n_dof))
                self._warp_t6 = tang

            def _matvec(self, x):
                return apply(x)

            def _rmatvec(self, x):
                return apply(x)

        return _WarpSolidOp()

    def _solve(self, matrix, rhs):
        if self.problem._MFext is not None:
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        t6 = getattr(self.problem.get_A(), "_warp_t6", None)
        if t6 is None:
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        pb = self.problem
        self._fixed_mask.fill(False)
        if len(pb._dof_slave):
            self._fixed_mask[pb._dof_slave] = True
        rhs_full = np.zeros(self.n_dof, dtype=np.float64)
        rhs_full[pb._dof_free] = rhs
        x_full = self.engine.hybrid_solve(
            t6, self._fixed_mask, rhs_full, rtol=self.rtol
        )
        return x_full[pb._dof_free]


class _VerifiedTrial:
    """Keep the device history transactional while Fedoo verifies every field."""

    def __init__(self, backend):
        self.backend = backend
        parameters = backend.problem.nr_parameters

        def reference_force(norm: float) -> float:
            # Match Fedoo's force scale even when the force is below one.
            reference = parameters["err0"]
            return float(reference) if reference is not None else (norm or 1.0)

        backend.engine.force_scale = reference_force

    def __call__(self, problem, limit, tolerance):
        if self.backend.problem is not problem:
            raise ValueError("increment solver belongs to a different problem")
        step = self.backend.solve_increment(problem, limit, tolerance)
        return step.displacement if step.converged else None, step.n_iter

    def commit(self, problem):
        self.backend.commit(problem)

    def rollback(self, problem):
        if self.backend.problem is problem:
            self.backend.rollback(problem)


def _verified_engine(problem):
    problem.check_increment_solver()
    if problem.nr_parameters["norm_type"] != 2:
        raise ValueError("the Warp force check needs the Euclidean norm")
    a = problem.assembly
    if not _is_standard_stress_eq(a):
        raise ValueError("requires a single standard StressEquilibrium assembly")
    if (
        problem._initialized
        or np.any(problem.get_dof_solution())
        or getattr(a, "_initial_statev_components", None)
        or a.sv
    ):
        raise ValueError("requires a fresh problem with zero initial state")
    dim = a.space.ndim
    if problem.n_dof != dim * a.mesh.n_nodes or _problem_has_mpc(problem):
        raise ValueError("requires displacement DOFs without multipoint constraints")
    mat = a.weakform.constitutivelaw
    if getattr(mat, "umat_name", None) == "PRONK_closed":
        raise ValueError(
            "the original Fedoo Maxwell branch count requires a separate fix"
        )
    if hasattr(mat, "get_local_frame") and mat.get_local_frame(a) is not None:
        raise ValueError("rotated material frames require Fedoo")
    nlgeom = _effective_nlgeom(problem, a)
    if (
        dim == 2
        and a.space.get_dimension() == "2Dplane"
        and a.mesh.elm_type == "tri3"
        and a.n_elm_gp == 1
        and not nlgeom
        and _extract_plane_material(mat) is not None
    ):
        return WarpPlaneExecutionBackend
    if (
        dim == 3
        and a.mesh.elm_type in ("hex8", "hex20", "tet4", "tet10")
        and _extract_solid_material(mat, nlgeom) is not None
    ):
        _check_solid_quadrature(a)
        return WarpSolidExecutionBackend
    raise ValueError("unsupported element, quadrature, kinematics or material")


def verified_solver(
    problem: Any,
    *,
    device: str = "cuda:0",
    fallback: Literal["raise", "cpu"] = "raise",
):
    """Build a trial solver for the small Fedoo increment API.

    Pass the result as nlsolve(increment_solver=...). With fallback="cpu",
    unsupported models produce a warning and None before any device setup.
    Numerical and runtime failures always propagate.
    """
    if fallback not in ("raise", "cpu"):
        raise ValueError("fallback must be 'raise' or 'cpu'")
    if not hasattr(problem, "check_increment_solver"):
        raise TypeError("requires Fedoo's verified increment solver API")
    try:
        engine = _verified_engine(problem)
    except ValueError as exc:
        if fallback == "raise":
            raise
        warnings.warn(f"Using Fedoo's CPU solver: {exc}", RuntimeWarning, stacklevel=2)
        return None
    return _VerifiedTrial(engine(problem, device=device, verify="cpu"))


def attach(
    problem: Any,
    *,
    device: str = "cuda:0",
    mode: Literal["auto", "resident", "hybrid"] = "auto",
    verify: Literal["backend", "cpu"] = "backend",
    rtol: float = 1e-10,
    reuse_elastic: bool = False,
):
    """Attach the fastest compatible pure-Warp backend to a Fedoo NonLinear problem.

    Parameters
    ----------
    problem : fedoo.problem.NonLinear
        Fedoo nonlinear static problem.
    device : str, default="cuda:0"
        Warp execution device (e.g. ``"cuda:0"`` or ``"cpu"``).
    mode : {"auto", "resident", "hybrid"}, default="auto"
        ``"auto"`` chooses a GPU-resident increment solver when the mesh,
        material and constraints are supported, and falls back to ``"hybrid"``
        (Fedoo Newton + Warp GPU kinematics/forces/PCG) for arbitrary Python or
        Simcoon constitutive laws and MPC problems.
    verify : {"backend", "cpu"}, default="backend"
        ``"backend"`` uses the backend's FP64 force residual and lazy state.
        ``"cpu"`` recomputes the accepted state through Fedoo/Simcoon on CPU.
    rtol : float, default=1e-10
        Relative linear-solver tolerance for hybrid mode.
    reuse_elastic : bool, default=False
        Cache elastic operators across purely elastic iterations in hybrid mode.
    """
    if mode not in ("auto", "resident", "hybrid"):
        raise ValueError(f"unknown mode {mode!r}")
    if verify not in ("backend", "cpu"):
        raise ValueError(f"unknown verify {verify!r}")
    if not hasattr(problem, "set_execution_backend"):
        raise TypeError(
            "attach requires the Fedoo execution backend API. "
            "For stock Fedoo, use problem.set_solver(fedoo_warp.solve) for SPD systems."
        )

    assembly = problem.assembly
    mesh = assembly.mesh
    ndim = assembly.space.ndim
    nlgeom = _effective_nlgeom(problem, assembly)
    has_mpc = _problem_has_mpc(problem)
    std_eq = _is_standard_stress_eq(assembly)
    law = assembly.weakform.constitutivelaw if std_eq else None
    has_frame = (
        law is not None
        and hasattr(law, "get_local_frame")
        and law.get_local_frame(assembly) is not None
    )

    if (
        std_eq
        and ndim == 2
        and assembly.space.get_dimension() == "2Dplane"
        and mesh.elm_type == "tri3"
        and assembly.n_elm_gp == 1
        and not nlgeom
    ):
        can_resident = (
            not has_mpc and not has_frame and _extract_plane_material(law) is not None
        )
        if mode == "resident" or (mode == "auto" and can_resident):
            be = WarpPlaneExecutionBackend(problem, device=device, verify=verify)
            problem.set_execution_backend(be)
            return be
        return WarpHybridPlaneBackend(
            problem, device=device, rtol=rtol, reuse_elastic=reuse_elastic
        )

    if std_eq and ndim == 3 and mesh.elm_type in ("hex8", "hex20", "tet4", "tet10"):
        can_resident = (
            not has_mpc
            and not has_frame
            and _extract_solid_material(law, nlgeom) is not None
        )
        if mode == "resident" or (mode == "auto" and can_resident):
            be = WarpSolidExecutionBackend(problem, device=device, verify=verify)
            problem.set_execution_backend(be)
            return be
        if not nlgeom:
            return WarpHybridSolidBackend(problem, device=device, rtol=rtol)

    raise ValueError(
        f"No Warp backend available for ndim={ndim}, elm_type={mesh.elm_type!r}, "
        f"nlgeom={nlgeom!r}, mode={mode!r}"
    )
