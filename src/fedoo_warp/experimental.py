"""Hybrid and execution adapters for the experimental Fedoo execution fork."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from fedoo.core.increment import has_mpc, require_quadrature, stress_equilibrium
from scipy.sparse.linalg import LinearOperator

from ._typing import override
from .backend import (
    _SOLID_ELEMENTS,
    WarpPlaneExecutionBackend,
    WarpSolidExecutionBackend,
    _extract_plane_material,
    _extract_solid_material,
    _plane_engine,
)
from .solid_kernels import WarpSolidEngine


class _Hybrid:
    """Translate Fedoo's small-strain assembly and free DOFs for both engines."""

    engine: Any
    points: int

    def __init__(self, problem: Any, device: str, rtol: float) -> None:
        self.problem = problem
        self.assembly = problem.assembly
        self.mesh = self.assembly.mesh
        self.device = device
        self.rtol = float(rtol)
        self.n_nodes = self.mesh.n_nodes
        self.n_elem = self.mesh.n_elements
        self.n_dof = self.assembly.space.ndim * self.n_nodes
        self._fixed_mask = np.zeros(self.n_dof, dtype=bool)

    def gradient(self, assembly: Any, displacement: np.ndarray) -> np.ndarray | None:
        """Compute displacement gradients or defer unsupported cases to Fedoo."""
        if assembly._nlgeom or assembly.mesh_change:
            return None
        values = np.asarray(displacement, dtype=np.float64)
        if values.shape != (self.n_dof,):
            return None
        return self.engine.hybrid_grad(values)

    def vector(self, assembly: Any) -> np.ndarray | None:
        """Integrate the current stress into the signed internal load vector."""
        if assembly._nlgeom or assembly.mesh_change or assembly.mat_lumping:
            return None
        stress = np.asarray(assembly.sv["Stress"], dtype=np.float64)
        if stress.shape != (6, self.points):
            return None
        if isinstance(self, WarpHybridPlaneBackend):
            stress = np.ascontiguousarray(stress[[0, 1, 3]])
        return -self.engine.hybrid_vector(stress)

    def operator(self, assembly: Any) -> LinearOperator | None:
        """Build a matrix-free tangent, leaving MPC elimination to Fedoo."""
        if (
            assembly._nlgeom
            or assembly.mesh_change
            or assembly.mat_lumping
            or has_mpc(self.problem)
        ):
            return None
        tangent = np.asarray(assembly.sv["TangentMatrix"], dtype=np.float64)
        if isinstance(self, WarpHybridPlaneBackend):
            tangent = self._extract_c6(tangent)
        return _Tangent(self, tangent)

    def _solve(self, matrix: Any, rhs: np.ndarray) -> np.ndarray:
        problem = self.problem
        operator = problem.get_A()
        view = getattr(problem, "constraints", None)
        if view is None:
            # The original execution fork predates Fedoo's constraint view.
            constrained = problem._MFext is not None
            slave, free = problem._dof_slave, problem._dof_free
        else:
            constrained = view.has_mpc
            slave, free = view.slave_dofs, view.free_dofs
        if constrained or not isinstance(operator, _Tangent):
            from scipy.sparse.linalg import spsolve

            return spsolve(matrix, rhs)
        self._fixed_mask[:] = False
        self._fixed_mask[slave] = True
        full = np.zeros(self.n_dof)
        full[free] = rhs
        if isinstance(self, WarpHybridPlaneBackend):
            if not np.array_equal(self._last_slave, slave):
                self.engine.set_mask(self._fixed_mask)
                self._last_slave = slave
            result = self.engine.hybrid_solve(operator.tangent, full, rtol=self.rtol)
        else:
            result = self.engine.hybrid_solve(
                operator.tangent, self._fixed_mask, full, rtol=self.rtol
            )
        return result[free]


class _Tangent(LinearOperator):
    """Apply Bᵀ C B with the same material tangent used by the linear solver."""

    def __init__(self, backend: _Hybrid, tangent: np.ndarray) -> None:
        super().__init__(
            dtype=np.dtype(np.float64), shape=(backend.n_dof, backend.n_dof)
        )
        self.backend = backend
        self.tangent = tangent

    def _apply(self, values: np.ndarray, tangent: np.ndarray) -> np.ndarray:
        if not np.any(values):
            return np.zeros(self.backend.n_dof)
        engine = self.backend.engine
        grad = engine.hybrid_grad(np.asarray(values, dtype=np.float64).ravel())
        xx, yy, xy = grad[0, 0], grad[1, 1], grad[0, 1] + grad[1, 0]
        if isinstance(self.backend, WarpHybridPlaneBackend):
            c11, c12, c16, c22, c26, c66 = tangent
            stress = np.stack((
                c11 * xx + c12 * yy + c16 * xy,
                c12 * xx + c22 * yy + c26 * xy,
                c16 * xx + c26 * yy + c66 * xy,
            ))
        else:
            strain = np.stack((
                xx,
                yy,
                grad[2, 2],
                xy,
                grad[0, 2] + grad[2, 0],
                grad[1, 2] + grad[2, 1],
            ))
            stress = (
                np.einsum("ijg,jg->ig", tangent, strain)
                if tangent.ndim == 3
                else tangent @ strain
            )
        return engine.hybrid_vector(stress)

    @override
    def _matvec(self, x: np.ndarray) -> np.ndarray:
        return self._apply(x, self.tangent)

    @override
    def _rmatvec(self, x: np.ndarray) -> np.ndarray:
        if isinstance(self.backend, WarpHybridPlaneBackend):
            return self._matvec(x)
        return self._apply(x, self.tangent.swapaxes(0, 1))


class WarpHybridPlaneBackend(_Hybrid):
    """Run Tri3 assembly and linear solves on Warp under Fedoo Newton control."""

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        rtol: float = 1e-10,
        reuse_elastic: bool = False,
    ) -> None:
        super().__init__(problem, device, rtol)
        self.structured, self.engine = _plane_engine(
            self.mesh, (True, 1.0, 0.3, 1.0, 0.0), device
        )
        self.points = self.n_elem
        self._last_slave: np.ndarray | None = None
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


class WarpHybridSolidBackend(_Hybrid):
    """Run 3D assembly and BSR-PCG on Warp under Fedoo Newton control."""

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        rtol: float = 1e-10,
    ) -> None:
        super().__init__(problem, device, rtol)
        require_quadrature(self.assembly)
        self.engine = WarpSolidEngine(
            self.mesh.nodes,
            self.mesh.elements,
            self.mesh.elm_type,
            "HYBRID",
            None,
            device=device,
        )
        self.points = self.engine.n_gp
        self.assembly.set_backend(self)
        self.problem.set_solver(self._solve)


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
    law, nlgeom = stress_equilibrium(problem, global_frame=False)
    constrained = has_mpc(problem)
    has_frame = (
        law is not None
        and hasattr(law, "get_local_frame")
        and law.get_local_frame(assembly) is not None
    )

    if (
        ndim == 2
        and assembly.space.get_dimension() == "2Dplane"
        and mesh.elm_type == "tri3"
        and assembly.n_elm_gp == 1
        and not nlgeom
    ):
        can_resident = (
            not constrained
            and not has_frame
            and _extract_plane_material(law) is not None
        )
        if mode == "resident" or (mode == "auto" and can_resident):
            backend = WarpPlaneExecutionBackend(problem, device=device, verify=verify)
            problem.set_execution_backend(backend)
            return backend
        return WarpHybridPlaneBackend(
            problem, device=device, rtol=rtol, reuse_elastic=reuse_elastic
        )

    if ndim == 3 and mesh.elm_type in _SOLID_ELEMENTS:
        can_resident = (
            not constrained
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
