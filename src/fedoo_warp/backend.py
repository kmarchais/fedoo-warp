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
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.sparse.linalg import LinearOperator

from ._typing import override

if TYPE_CHECKING:
    from collections.abc import Callable

    from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

try:
    from fedoo.core.execution import StepResult  # ty: ignore[import-not-found]
except ImportError:

    @dataclass(frozen=True)
    class StepResult:  # type: ignore[no-redef]
        """Increment result when the optional Fedoo execution API is absent."""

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
        msg = (
            f"Warp requires {len(weights)} Gauss points per {assembly.mesh.elm_type} "
            f"element, got {assembly.n_elm_gp}"
        )
        raise ValueError(msg)


class DeviceStatev:
    """Lazy view of an 8-row EPICP Statev array stored on the Warp device.

    Indexing ``statev[1]`` (equivalent plastic strain ``P``) downloads only that
    single row. Any other indexing or NumPy conversion materializes the full
    ``(8, n_elem)`` array once and caches it.
    """

    def __init__(
        self,
        n_elem: int,
        load_p: Callable[[], np.ndarray],
        load_state5: Callable[[], np.ndarray],
    ) -> None:
        self.shape = (8, n_elem)
        self.ndim = 2
        self.dtype = np.dtype(np.float64)
        self._load_p = load_p
        self._load_state5 = load_state5
        self._p: np.ndarray | None = None
        self._full: np.ndarray | None = None

    def _materialize(self) -> np.ndarray:
        if self._full is None:
            plastic_state = self._load_state5()
            state_variables = np.empty(self.shape, dtype=np.float64)
            state_variables[0] = 0.0
            state_variables[1:6] = plastic_state
            state_variables[6:] = 0.0
            self._full = state_variables
            self._p = state_variables[1]
        return self._full

    def detach(self) -> None:
        """Keep a host copy before the device reuses its history buffers."""
        self._materialize()

    def __getitem__(
        self, key: int | slice | tuple[int | slice, ...]
    ) -> np.ndarray | np.float64:
        if self._full is not None:
            return self._full[key]
        if key == 1 or (isinstance(key, tuple) and len(key) == 1 and key[0] == 1):
            if self._p is None:
                self._p = self._load_p()
            return self._p
        return self._materialize()[key]

    def __array__(  # ruff: ignore[bad-dunder-method-name]  # NumPy array protocol.
        self,
        dtype: np.dtype | type | None = None,
        copy: bool | None = None,  # ruff: ignore[boolean-annotated-positional-parameter]  # NumPy signature.
    ) -> np.ndarray:
        arr = self._materialize()
        if dtype is not None:
            return arr.astype(dtype, copy=bool(copy))
        return arr.copy() if copy is True else arr

    def copy(self) -> np.ndarray:
        """Return an independent copy of the complete state array."""
        return self._materialize().copy()


def _detect_regular_tri3_grid(mesh: Any) -> tuple[int, float, float] | None:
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
    cells_per_side = side - 1
    elems = np.asarray(mesh.elements)
    if elems.shape != (2 * cells_per_side * cells_per_side, 3):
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
    node_ids = np.arange(n_nodes, dtype=elems.dtype).reshape(side, side)
    cell_nodes = elems.reshape(cells_per_side, 2, cells_per_side, 3)
    if not (
        np.array_equal(cell_nodes[:, 0, :, 0], node_ids[:-1, :-1])
        and np.array_equal(cell_nodes[:, 0, :, 1], node_ids[:-1, 1:])
        and np.array_equal(cell_nodes[:, 0, :, 2], node_ids[1:, :-1])
        and np.array_equal(cell_nodes[:, 1, :, 0], node_ids[:-1, 1:])
        and np.array_equal(cell_nodes[:, 1, :, 1], node_ids[1:, 1:])
        and np.array_equal(cell_nodes[:, 1, :, 2], node_ids[1:, :-1])
    ):
        return None
    return side, lx, ly


def _extract_plane_material(
    law: Any,
) -> tuple[bool, float, float, float, float] | None:
    """Return (is_eliso, E, nu, sigma_y, H) for supported 2D plane laws, else None."""
    import fedoo as fd

    if isinstance(law, PlaneStrainLaw):
        # Point laws own their tangent. The scale only weights grid corrections.
        return True, law.scale, 0.0, 0.0, 0.0

    if isinstance(law, fd.constitutivelaw.ElasticIsotrop):
        young_modulus = float(law.E)
        poisson_ratio = float(law.nu)
        if young_modulus > 0.0 and -1.0 < poisson_ratio < 0.5:
            return True, young_modulus, poisson_ratio, 0.0, 0.0
        return None

    name = getattr(law, "umat_name", None)
    if name == "ELISO":
        props = np.asarray(law.props, dtype=np.float64)
        if props.ndim == 2 and props.shape[1] == 1:
            props = props[:, 0]
        if props.ndim == 1 and len(props) >= 2 and (len(props) == 2 or props[2] == 0.0):
            young_modulus, poisson_ratio = float(props[0]), float(props[1])
            if young_modulus > 0.0 and -1.0 < poisson_ratio < 0.5:
                return True, young_modulus, poisson_ratio, 0.0, 0.0
        return None

    if name != "EPICP":
        return None
    props = np.asarray(law.props, dtype=np.float64)
    if props.ndim == 2 and props.shape[1] == 1:
        props = props[:, 0]
    if props.ndim != 1 or len(props) != 6 or not np.isfinite(props).all():
        return None
    young, poisson, alpha, yield_stress, hardening_modulus, exponent = [
        float(value) for value in props
    ]
    if (
        alpha != 0.0
        or exponent != 1.0
        or not (
            young > 0.0
            and -1.0 < poisson < 0.5
            and yield_stress > 0.0
            and hardening_modulus >= 0.0
        )
    ):
        return None
    return False, young, poisson, yield_stress, hardening_modulus


def _extract_solid_material(law: Any, nlgeom: Any) -> tuple[str, np.ndarray] | None:
    """Return (law_name, props_1d) for supported 3D Warp resident laws, else None."""
    import fedoo as fd

    if isinstance(law, fd.constitutivelaw.ElasticIsotrop):
        if nlgeom:
            return None
        young_modulus = float(law.E)
        poisson_ratio = float(law.nu)
        if young_modulus > 0.0 and -1.0 < poisson_ratio < 0.5:
            return "ELISO", np.array([young_modulus, poisson_ratio], dtype=np.float64)
        return None

    name = getattr(law, "umat_name", None)
    if name not in {"ELISO", "EPICP", "EPCHA", "NEOHC", "ZENER_closed", "PRONK_closed"}:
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
            or props[5] not in {0.5, 1.0}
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
    if name in {"ZENER_closed", "PRONK_closed"}:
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
    ) -> None:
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
            msg = "WarpPlaneExecutionBackend requires 2Dplane space"
            raise ValueError(msg)
        if _effective_nlgeom(problem, self.assembly):
            msg = "WarpPlaneExecutionBackend requires small-strain (nlgeom=False)"
            raise ValueError(msg)
        if not _is_standard_stress_eq(self.assembly):
            msg = "WarpPlaneExecutionBackend requires standard StressEquilibrium"
            raise ValueError(msg)
        if self.mesh.elm_type != "tri3" or self.assembly.n_elm_gp != 1:
            msg = "WarpPlaneExecutionBackend requires tri3 with n_elm_gp=1"
            raise ValueError(msg)
        law = self.assembly.weakform.constitutivelaw
        if (
            hasattr(law, "get_local_frame")
            and law.get_local_frame(self.assembly) is not None
        ):
            msg = "WarpPlaneExecutionBackend does not support rotated local frames"
            raise ValueError(msg)
        material_data = _extract_plane_material(law)
        if material_data is None:
            msg = "Unsupported 2D plane constitutive law for resident Warp backend"
            raise ValueError(msg)
        self.is_eliso, young, poisson, yield_stress, hardening_modulus = material_data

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
                yield_stress,
                hardening_modulus,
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
                yield_stress,
                hardening_modulus,
                fixed,
                is_eliso=self.is_eliso,
                device=device,
            )

        if isinstance(law, PlaneStrainLaw):
            self.engine.point_eval = law.bind(self.engine, structured=self.structured)

        self._last_dof_slave: np.ndarray | None = None
        self._fixed_mask = np.zeros(self.n_dof, dtype=bool)
        self._base_force: np.ndarray | None = None
        self._force_difference: np.ndarray
        self._base_force_idx = 0
        self._live_statevs: list[weakref.ref[DeviceStatev]] = []
        self._u_committed_host: np.ndarray | None = None
        self.total_cg_iterations = 0

    def _detach_live_statevs(self) -> None:
        if not self._live_statevs:
            return
        # Drop Fedoo's own container references first so only user-held proxies detach.
        for container in (self.assembly.sv, self.assembly.sv_start):
            if isinstance(dict.get(container, "Statev"), DeviceStatev):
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
        self._fixed_mask[:] = False
        if len(slave):
            self._fixed_mask[slave] = True
        self.engine.set_mask(self._fixed_mask)
        self._last_dof_slave = slave

    def _detect_proportional_scale(self, f_ext: np.ndarray) -> float | None:
        if not self.structured:
            return None
        if self._base_force is None:
            force_index = int(np.argmax(np.abs(f_ext)))
            if np.isfinite(f_ext[force_index]) and f_ext[force_index] != 0.0:
                self._base_force = np.array(
                    f_ext, dtype=np.float64, order="C", copy=True
                )
                self._force_difference = np.empty_like(self._base_force)
                self._base_force_idx = force_index
                self.engine.set_base_force(self._base_force)
                return 1.0
            return None
        load_scale = float(
            f_ext[self._base_force_idx] / self._base_force[self._base_force_idx]
        )
        if load_scale == 0.0:
            if not np.any(f_ext):
                return 0.0
            return None
        f_norm2 = float(np.dot(f_ext, f_ext))
        if not np.isfinite(f_norm2) or not np.isfinite(load_scale):
            return None
        # Subtract first. Expanding the squared norm cancels small transverse loads.
        difference = self._force_difference
        np.multiply(self._base_force, load_scale, out=difference)
        difference -= f_ext
        if np.dot(difference, difference) <= 1e-22 * max(f_norm2, 1.0):
            return load_scale
        return None

    def initialize(self, pb: Any) -> None:
        """Clear the load history and constraints for a new solve."""
        self._last_dof_slave = None
        self._base_force = None

    def _publish_lazy_state(self, pb: Any) -> None:
        from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

        assembly = pb.assembly
        engine = self.engine
        element_count = self.n_elem

        def load_stress() -> StressTensorList:
            result = np.empty((6, element_count), dtype=np.float64)
            engine.download_stress6_into(result)
            return StressTensorList(result)

        def load_strain() -> StrainTensorList:
            return StrainTensorList(engine.download_strain6())

        def load_wm() -> np.ndarray:
            return engine.download_wm()

        def load_d() -> np.ndarray:
            return -engine.download_fint()

        assembly.sv.set_lazy("Stress", load_stress)
        assembly.sv.set_lazy("Strain", load_strain)
        if not self.is_eliso:

            def load_statev() -> DeviceStatev:
                device_state = DeviceStatev(
                    element_count, engine.download_p, engine.download_state5
                )
                self._live_statevs.append(weakref.ref(device_state))
                return device_state

            assembly.sv.set_lazy("Statev", load_statev)
            assembly.sv.set_lazy("Wm", load_wm)
        pb._set_lazy_D(load_d)

    def solve_increment(self, pb: Any, max_subiter: int, tol_nr: float) -> StepResult:
        """Compute one trial increment and report convergence to Fedoo."""
        if pb._MFext is not None:
            msg = "WarpPlaneExecutionBackend does not support MPCs"
            raise ValueError(msg)
        self._detach_live_statevs()
        self._sync_mask(pb)
        f_ext = np.asarray(pb.get_B(), dtype=np.float64)
        scale = self._detect_proportional_scale(f_ext)

        slave = pb._dof_slave
        prescribed_displacement: np.ndarray | None = None
        if len(slave) and np.any(pb._Xbc[slave] != 0.0):
            if self._u_committed_host is None:
                self._u_committed_host = self.engine.download_u()
            prescribed_displacement = self._u_committed_host.copy()
            prescribed_displacement[slave] += pb._Xbc[slave]

        if self.structured:
            converged, n_iter, cg_it, residual_error = self.engine.advance(
                ext_force=None if scale is not None else f_ext,
                u_bc=prescribed_displacement,
                scale=scale,
                tol_nr=tol_nr,
                max_subiter=max_subiter,
                cg_rtol=self.cg_rtol,
            )
        else:
            converged, n_iter, cg_it, residual_error = self.engine.advance(
                ext_force=f_ext,
                u_bc=prescribed_displacement,
                tol_nr=tol_nr,
                max_subiter=max_subiter,
                cg_rtol=self.cg_rtol,
            )
        self.total_cg_iterations += cg_it
        if not converged:
            return StepResult(
                None,
                n_iter,
                converged=False,
                nr_error=residual_error,
                state_published=False,
                constraints_verified=False,
            )

        if self.verify_cpu:
            total_u = self.engine.download_u()
            return StepResult(
                total_u,
                n_iter,
                converged=True,
                nr_error=residual_error,
                state_published=False,
                constraints_verified=False,
            )

        self._publish_lazy_state(pb)
        pb._set_lazy_displacement(self.engine.download_u)
        return StepResult(
            None,
            n_iter,
            converged=True,
            nr_error=residual_error,
            state_published=True,
            constraints_verified=True,
        )

    def commit(self, pb: Any) -> None:
        """Accept the current trial as the starting state for the next increment."""
        self._detach_live_statevs()
        self.engine.commit()
        self._u_committed_host = None
        if not self.verify_cpu:
            self._publish_lazy_state(pb)
            pb._set_lazy_displacement(self.engine.download_u)

    def rollback(self, pb: Any) -> None:
        """Discard the trial and retain the last converged state."""
        self._detach_live_statevs()
        self.engine.rollback()
        if not self.verify_cpu:
            self._publish_lazy_state(pb)
            pb._set_lazy_displacement(self.engine.download_u)


class WarpHybridPlaneBackend:
    """Run Tri3 assembly and linear solves on Warp under Fedoo Newton control."""

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        rtol: float = 1e-10,
        reuse_elastic: bool = False,
    ) -> None:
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
    def _elastic_key(assembly: Any) -> tuple[str, int] | None:
        sv = assembly.sv
        if "Statev" in sv:
            st = sv["Statev"]
            if isinstance(st, np.ndarray) and st.shape[0] > 1 and not np.any(st[1]):
                return ("elastic", int(assembly.n_gauss_points))
        return None

    def _extract_c6(self, tangent: np.ndarray) -> np.ndarray:
        tangent_array = np.asarray(tangent, dtype=np.float64)
        if tangent_array.shape == (6, 6):
            entries = tangent_array[[0, 0, 0, 1, 1, 3], [0, 1, 3, 1, 3, 3]]
            return np.repeat(entries[:, None], self.n_elem, axis=1)
        if tangent_array.strides[2] == 0:
            entries = tangent_array[[0, 0, 0, 1, 1, 3], [0, 1, 3, 1, 3, 3], 0]
            return np.repeat(entries[:, None], self.n_elem, axis=1)
        return np.ascontiguousarray(
            tangent_array[[0, 0, 0, 1, 1, 3], [0, 1, 3, 1, 3, 3]], dtype=np.float64
        )

    def gradient(self, assembly: Any, displacement: np.ndarray) -> np.ndarray | None:
        """Compute displacement gradients or defer unsupported cases to Fedoo."""
        if assembly._nlgeom or assembly.mesh_change:
            return None
        u = np.asarray(displacement, dtype=np.float64)
        if u.shape != (self.n_dof,):
            return None
        return self.engine.hybrid_grad(u)

    def vector(self, assembly: Any) -> np.ndarray | None:
        """Integrate the current stress into the signed internal load vector."""
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        stress = np.asarray(assembly.sv["Stress"], dtype=np.float64)
        if stress.shape != (6, self.n_elem):
            return None
        plane_stress = np.ascontiguousarray(stress[[0, 1, 3]], dtype=np.float64)
        return -self.engine.hybrid_vector(plane_stress)

    def operator(self, assembly: Any) -> LinearOperator | None:
        """Build a matrix-free tangent for the current Fedoo assembly."""
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        if self.problem._MFext is not None or _problem_has_mpc(self.problem):
            # Let Fedoo handle arbitrary MPCs through standard sparse elimination
            return None
        packed_tangent = self._extract_c6(assembly.sv["TangentMatrix"])
        engine = self.engine
        n_dof = self.n_dof

        def apply(u: np.ndarray) -> np.ndarray:
            if not np.any(u):
                return np.zeros(n_dof, dtype=np.float64)
            gradient = engine.hybrid_grad(np.asarray(u, dtype=np.float64))
            strain_xx, strain_yy, shear_strain = (
                gradient[0, 0],
                gradient[1, 1],
                gradient[0, 1] + gradient[1, 0],
            )
            plane_stress = np.empty((3, self.n_elem), dtype=np.float64)
            plane_stress[0] = (
                packed_tangent[0] * strain_xx
                + packed_tangent[1] * strain_yy
                + packed_tangent[2] * shear_strain
            )
            plane_stress[1] = (
                packed_tangent[1] * strain_xx
                + packed_tangent[3] * strain_yy
                + packed_tangent[4] * shear_strain
            )
            plane_stress[2] = (
                packed_tangent[2] * strain_xx
                + packed_tangent[4] * strain_yy
                + packed_tangent[5] * shear_strain
            )
            return engine.hybrid_vector(plane_stress)

        class _WarpPlaneOp(LinearOperator):
            def __init__(self) -> None:
                super().__init__(dtype=np.dtype(np.float64), shape=(n_dof, n_dof))
                self._warp_c6 = packed_tangent

            @override
            def _matvec(self, x: np.ndarray) -> np.ndarray:
                return apply(x)

            @override
            def _rmatvec(self, x: np.ndarray) -> np.ndarray:
                return apply(x)

        return _WarpPlaneOp()

    def _solve(self, matrix: Any, rhs: np.ndarray) -> np.ndarray:
        if self.problem._MFext is not None:
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        packed_tangent = getattr(self.problem.get_A(), "_warp_c6", None)
        if packed_tangent is None:
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        problem = self.problem
        slave = problem._dof_slave
        if self._last_slave is not slave:
            self._fixed_mask[:] = False
            if len(slave):
                self._fixed_mask[slave] = True
            self.engine.set_mask(self._fixed_mask)
            self._last_slave = slave
        rhs_full = np.zeros(self.n_dof, dtype=np.float64)
        rhs_full[problem._dof_free] = rhs
        x_full = self.engine.hybrid_solve(packed_tangent, rhs_full, rtol=self.rtol)
        return x_full[problem._dof_free]


class WarpSolidExecutionBackend:
    """Pure-Warp GPU-resident 3D solid execution backend (hex8, hex20, tet4, tet10)."""

    supports_adaptive_dt = True

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        verify: Literal["backend", "cpu"] = "backend",
    ) -> None:
        self.problem = problem
        self.assembly = problem.assembly
        self.mesh = self.assembly.mesh
        self.device = device
        self.verify = verify
        self.verify_cpu = verify == "cpu"

        if self.assembly.space.ndim != 3:
            msg = "WarpSolidExecutionBackend requires 3D space"
            raise ValueError(msg)
        if not _is_standard_stress_eq(self.assembly):
            msg = "WarpSolidExecutionBackend requires standard StressEquilibrium"
            raise ValueError(msg)
        if self.mesh.elm_type not in {"hex8", "hex20", "tet4", "tet10"}:
            msg = f"Unsupported 3D element type {self.mesh.elm_type!r}"
            raise ValueError(msg)
        law = self.assembly.weakform.constitutivelaw
        if (
            hasattr(law, "get_local_frame")
            and law.get_local_frame(self.assembly) is not None
        ):
            msg = "WarpSolidExecutionBackend does not support rotated local frames"
            raise ValueError(msg)
        material_data = _extract_solid_material(
            law, _effective_nlgeom(problem, self.assembly)
        )
        if material_data is None:
            msg = "Unsupported 3D constitutive law for resident Warp backend"
            raise ValueError(msg)
        self.law_name, props = material_data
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
        """Reset the solid backend before advancing the load history."""
        self._u_committed_host = None

    def _publish_lazy_state(self, pb: Any) -> None:
        from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

        assembly = pb.assembly
        engine = self.engine

        assembly.sv.set_lazy(
            "Stress", lambda: StressTensorList(engine.download_stress())
        )
        assembly.sv.set_lazy(
            "Strain", lambda: StrainTensorList(engine.download_strain())
        )
        assembly.sv.set_lazy("Wm", engine.download_wm)
        if self.law_name != "ELISO":
            assembly.sv.set_lazy("Statev", engine.download_statev)
        if self.law_name == "NEOHC":
            assembly.sv.set_lazy("F", engine.download_F)

            def load_pk2() -> StressTensorList:
                cauchy_stress = engine.download_stress()
                deformation_gradient = engine.download_F()  # (3, 3, n_gp)
                n_gp = deformation_gradient.shape[2]
                gradients_by_point = np.transpose(deformation_gradient, (2, 0, 1))
                jacobians = np.linalg.det(gradients_by_point)
                inverse_gradients = np.linalg.inv(gradients_by_point)
                stress_tensors = np.zeros((n_gp, 3, 3), dtype=np.float64)
                stress_tensors[:, 0, 0] = cauchy_stress[0]
                stress_tensors[:, 1, 1] = cauchy_stress[1]
                stress_tensors[:, 2, 2] = cauchy_stress[2]
                stress_tensors[:, 0, 1] = stress_tensors[:, 1, 0] = cauchy_stress[3]
                stress_tensors[:, 0, 2] = stress_tensors[:, 2, 0] = cauchy_stress[4]
                stress_tensors[:, 1, 2] = stress_tensors[:, 2, 1] = cauchy_stress[5]
                second_piola = jacobians[:, None, None] * (
                    inverse_gradients
                    @ stress_tensors
                    @ np.swapaxes(inverse_gradients, -1, -2)
                )
                result = np.empty((6, n_gp), dtype=np.float64)
                result[0] = second_piola[:, 0, 0]
                result[1] = second_piola[:, 1, 1]
                result[2] = second_piola[:, 2, 2]
                result[3] = second_piola[:, 0, 1]
                result[4] = second_piola[:, 0, 2]
                result[5] = second_piola[:, 1, 2]
                return StressTensorList(result)

            assembly.sv.set_lazy("PK2", load_pk2)
        pb._set_lazy_D(lambda: -engine.download_fint_flat())

    def solve_increment(self, pb: Any, max_subiter: int, tol_nr: float) -> StepResult:
        """Compute one trial increment and report convergence to Fedoo."""
        if pb._MFext is not None:
            msg = "WarpSolidExecutionBackend does not support MPCs"
            raise ValueError(msg)
        self._fixed_mask[:] = False
        slave = pb._dof_slave
        if len(slave):
            self._fixed_mask[slave] = True
        if self._u_committed_host is None:
            self._u_committed_host = self.engine.download_u_flat()
        prescribed_displacement = self._u_committed_host.copy()
        if len(slave):
            prescribed_displacement[slave] += pb._Xbc[slave]
        f_ext = np.asarray(pb.get_B(), dtype=np.float64)

        converged, n_iter, residual_error = self.engine.advance(
            fixed_dof=self._fixed_mask,
            u_bc_flat=prescribed_displacement,
            ext_force_flat=f_ext,
            dt=float(pb.dtime),
            tol_nr=tol_nr,
            elastic_initial_guess=bool(
                pb.nr_parameters.get("elastic_initial_guess", False)
            ),
            max_subiter=max_subiter,
        )
        if not converged:
            return StepResult(
                None,
                n_iter,
                converged=False,
                nr_error=residual_error,
                state_published=False,
                constraints_verified=False,
            )
        if self.verify_cpu:
            return StepResult(
                self.engine.download_u_flat(),
                n_iter,
                converged=True,
                nr_error=residual_error,
                state_published=False,
                constraints_verified=False,
            )
        self._publish_lazy_state(pb)
        pb._set_lazy_displacement(self.engine.download_u_flat)
        return StepResult(
            None,
            n_iter,
            converged=True,
            nr_error=residual_error,
            state_published=True,
            constraints_verified=True,
        )

    def commit(self, pb: Any) -> None:
        """Accept the current trial as the starting state for the next increment."""
        self.engine.commit()
        self._u_committed_host = None
        if not self.verify_cpu:
            self._publish_lazy_state(pb)
            pb._set_lazy_displacement(self.engine.download_u_flat)

    def rollback(self, pb: Any) -> None:
        """Discard the trial and retain the last converged state."""
        self.engine.rollback()
        if not self.verify_cpu:
            self._publish_lazy_state(pb)
            pb._set_lazy_displacement(self.engine.download_u_flat)


class WarpHybridSolidBackend:
    """Run 3D assembly and BSR-PCG on Warp under Fedoo Newton control."""

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        rtol: float = 1e-10,
    ) -> None:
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

    def gradient(self, assembly: Any, displacement: np.ndarray) -> np.ndarray | None:
        """Compute displacement gradients or defer unsupported cases to Fedoo."""
        if assembly._nlgeom or assembly.mesh_change:
            return None
        u = np.asarray(displacement, dtype=np.float64)
        if u.shape != (self.n_dof,):
            return None
        return self.engine.hybrid_grad(u)

    def vector(self, assembly: Any) -> np.ndarray | None:
        """Integrate the current stress into the signed internal load vector."""
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        stress = np.asarray(assembly.sv["Stress"], dtype=np.float64)
        if stress.shape != (6, self.engine.n_gp):
            return None
        return -self.engine.hybrid_vector(stress)

    def operator(self, assembly: Any) -> LinearOperator | None:
        """Build a matrix-free tangent for the current Fedoo assembly."""
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        if self.problem._MFext is not None or _problem_has_mpc(self.problem):
            return None
        material_tangent = assembly.sv["TangentMatrix"]
        n_dof = self.n_dof
        engine = self.engine

        def apply(u: np.ndarray) -> np.ndarray:
            if not np.any(u):
                return np.zeros(n_dof, dtype=np.float64)
            gradient = engine.hybrid_grad(np.asarray(u, dtype=np.float64))
            strain = np.empty((6, engine.n_gp), dtype=np.float64)
            strain[0] = gradient[0, 0]
            strain[1] = gradient[1, 1]
            strain[2] = gradient[2, 2]
            strain[3] = gradient[0, 1] + gradient[1, 0]
            strain[4] = gradient[0, 2] + gradient[2, 0]
            strain[5] = gradient[1, 2] + gradient[2, 1]
            tangent = np.asarray(material_tangent, dtype=np.float64)
            stress = (
                np.einsum("ijg,jg->ig", tangent, strain)
                if tangent.ndim == 3
                else tangent @ strain
            )
            return engine.hybrid_vector(stress)

        class _WarpSolidOp(LinearOperator):
            def __init__(self) -> None:
                super().__init__(dtype=np.dtype(np.float64), shape=(n_dof, n_dof))
                self._warp_t6 = material_tangent

            @override
            def _matvec(self, x: np.ndarray) -> np.ndarray:
                return apply(x)

            @override
            def _rmatvec(self, x: np.ndarray) -> np.ndarray:
                return apply(x)

        return _WarpSolidOp()

    def _solve(self, matrix: Any, rhs: np.ndarray) -> np.ndarray:
        if self.problem._MFext is not None:
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        material_tangent = getattr(self.problem.get_A(), "_warp_t6", None)
        if material_tangent is None:
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        problem = self.problem
        self._fixed_mask[:] = False
        if len(problem._dof_slave):
            self._fixed_mask[problem._dof_slave] = True
        rhs_full = np.zeros(self.n_dof, dtype=np.float64)
        rhs_full[problem._dof_free] = rhs
        x_full = self.engine.hybrid_solve(
            material_tangent, self._fixed_mask, rhs_full, rtol=self.rtol
        )
        return x_full[problem._dof_free]


class _VerifiedTrial:
    """Keep the device history transactional while Fedoo verifies every field."""

    def __init__(
        self, backend: WarpPlaneExecutionBackend | WarpSolidExecutionBackend
    ) -> None:
        self.backend = backend
        parameters = backend.problem.nr_parameters

        def reference_force(norm: float) -> float:
            # Match Fedoo's force scale even when the force is below one.
            reference = parameters["err0"]
            return float(reference) if reference is not None else (norm or 1.0)

        backend.engine.force_scale = reference_force

    def __call__(
        self, problem: Any, limit: int, tolerance: float
    ) -> tuple[np.ndarray | None, int]:
        if self.backend.problem is not problem:
            msg = "increment solver belongs to a different problem"
            raise ValueError(msg)
        step = self.backend.solve_increment(problem, limit, tolerance)
        return step.displacement if step.converged else None, step.n_iter

    def commit(self, problem: Any) -> None:
        """Accept the current trial as the starting state for the next increment."""
        self.backend.commit(problem)

    def rollback(self, problem: Any) -> None:
        """Discard the trial and retain the last converged state."""
        if self.backend.problem is problem:
            self.backend.rollback(problem)


def _verified_engine(
    problem: Any,
) -> type[WarpPlaneExecutionBackend | WarpSolidExecutionBackend]:
    problem.check_increment_solver()
    if problem.nr_parameters["norm_type"] != 2:
        msg = "the Warp force check needs the Euclidean norm"
        raise ValueError(msg)
    assembly = problem.assembly
    if not _is_standard_stress_eq(assembly):
        msg = "requires a single standard StressEquilibrium assembly"
        raise ValueError(msg)
    if (
        problem._initialized
        or np.any(problem.get_dof_solution())
        or getattr(assembly, "_initial_statev_components", None)
        or assembly.sv
    ):
        msg = "requires a fresh problem with zero initial state"
        raise ValueError(msg)
    dimension = assembly.space.ndim
    if problem.n_dof != dimension * assembly.mesh.n_nodes or _problem_has_mpc(problem):
        msg = "requires displacement DOFs without multipoint constraints"
        raise ValueError(msg)
    material = assembly.weakform.constitutivelaw
    if getattr(material, "umat_name", None) == "PRONK_closed":
        msg = "the original Fedoo Maxwell branch count requires a separate fix"
        raise ValueError(msg)
    if (
        hasattr(material, "get_local_frame")
        and material.get_local_frame(assembly) is not None
    ):
        msg = "rotated material frames require Fedoo"
        raise ValueError(msg)
    nlgeom = _effective_nlgeom(problem, assembly)
    if (
        dimension == 2
        and assembly.space.get_dimension() == "2Dplane"
        and assembly.mesh.elm_type == "tri3"
        and assembly.n_elm_gp == 1
        and not nlgeom
        and _extract_plane_material(material) is not None
    ):
        return WarpPlaneExecutionBackend
    if (
        dimension == 3
        and assembly.mesh.elm_type in {"hex8", "hex20", "tet4", "tet10"}
        and _extract_solid_material(material, nlgeom) is not None
    ):
        _check_solid_quadrature(assembly)
        return WarpSolidExecutionBackend
    msg = "unsupported element, quadrature, kinematics or material"
    raise ValueError(msg)


def verified_solver(
    problem: Any,
    *,
    device: str = "cuda:0",
    fallback: Literal["raise", "cpu"] = "raise",
) -> _VerifiedTrial | None:
    """Build a trial solver for the small Fedoo increment API.

    Pass the result as nlsolve(increment_solver=...). With fallback="cpu",
    unsupported models produce a warning and None before any device setup.
    Numerical and runtime failures always propagate.
    """
    if fallback not in {"raise", "cpu"}:
        msg = "fallback must be 'raise' or 'cpu'"
        raise ValueError(msg)
    if not hasattr(problem, "check_increment_solver"):
        msg = "requires Fedoo's verified increment solver API"
        raise TypeError(msg)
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
) -> (
    WarpPlaneExecutionBackend
    | WarpSolidExecutionBackend
    | WarpHybridPlaneBackend
    | WarpHybridSolidBackend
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
    if mode not in {"auto", "resident", "hybrid"}:
        msg = f"unknown mode {mode!r}"
        raise ValueError(msg)
    if verify not in {"backend", "cpu"}:
        msg = f"unknown verify {verify!r}"
        raise ValueError(msg)
    if not hasattr(problem, "set_execution_backend"):
        msg = (
            "attach requires the Fedoo execution backend API. "
            "For stock Fedoo, use problem.set_solver(fedoo_warp.solve) for SPD systems."
        )
        raise TypeError(msg)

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
            backend = WarpPlaneExecutionBackend(problem, device=device, verify=verify)
            problem.set_execution_backend(backend)
            return backend
        return WarpHybridPlaneBackend(
            problem, device=device, rtol=rtol, reuse_elastic=reuse_elastic
        )

    if std_eq and ndim == 3 and mesh.elm_type in {"hex8", "hex20", "tet4", "tet10"}:
        can_resident = (
            not has_mpc
            and not has_frame
            and _extract_solid_material(law, nlgeom) is not None
        )
        if mode == "resident" or (mode == "auto" and can_resident):
            backend = WarpSolidExecutionBackend(problem, device=device, verify=verify)
            problem.set_execution_backend(backend)
            return backend
        if not nlgeom:
            return WarpHybridSolidBackend(problem, device=device, rtol=rtol)

    msg = (
        f"No Warp backend available for ndim={ndim}, elm_type={mesh.elm_type!r}, "
        f"nlgeom={nlgeom!r}, mode={mode!r}"
    )
    raise ValueError(msg)
