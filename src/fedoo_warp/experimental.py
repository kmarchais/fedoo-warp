"""Hybrid and execution adapters for the experimental Fedoo execution fork."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.sparse.linalg import LinearOperator

from ._typing import override
from .backend import (
    WarpPlaneExecutionBackend,
    WarpSolidExecutionBackend,
    _check_solid_quadrature,
    _detect_regular_tri3_grid,
    _effective_nlgeom,
    _extract_plane_material,
    _extract_solid_material,
    _is_standard_stress_eq,
    _problem_has_mpc,
)
from .plane_kernels import StructuredWarpPlane, UnstructuredWarpPlane
from .solid_kernels import WarpSolidEngine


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
