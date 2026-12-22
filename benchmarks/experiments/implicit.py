"""Load-controlled, small-strain plane strain with matrix-free Newton-CG."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp
from simcoon_warp.plasticity import plane_tangent
from warp.optim.linear import LinearOperator, cg

from ._typing import kernel
from .explicit import Field, Index, Vector, _element, _PlaneStrain
from .multilevel import bpx

if TYPE_CHECKING:
    from fedoo import Mesh

CGMetrics = tuple[wp.array[wp.int32], wp.array[Any], wp.array[Any]]


@kernel
def _project(
    output: Vector,
    previous_output: Vector,
    input_vector: Vector,
    free: Vector,
    alpha: Any,
    beta: Any,
) -> None:
    dof = wp.tid()
    value = input_vector.dtype(0.0)
    if beta != input_vector.dtype(0.0):
        value = beta * previous_output[dof]
    if free[dof] == input_vector.dtype(0.0):
        value += alpha * input_vector[dof]
    output[dof] = value


@kernel
def _action(
    triangles: Index,
    gradients: Field,
    area: Vector,
    tangent: Field,
    free: Vector,
    displacement: Vector,
    output: Vector,
    alpha: Any,
    node_count: int,
) -> None:
    element = wp.tid()
    strain_xx = displacement.dtype(0.0)
    strain_yy = displacement.dtype(0.0)
    shear_strain = displacement.dtype(0.0)
    for local_node in range(3):
        node = triangles[element, local_node]
        ux = free[node] * displacement[node]
        uy = free[node_count + node] * displacement[node_count + node]
        strain_xx += gradients[local_node, element] * ux
        strain_yy += gradients[local_node + 3, element] * uy
        shear_strain += (
            gradients[local_node + 3, element] * ux
            + gradients[local_node, element] * uy
        )
    stress_xx = (
        tangent[0, element] * strain_xx
        + tangent[1, element] * strain_yy
        + tangent[2, element] * shear_strain
    )
    stress_yy = (
        tangent[1, element] * strain_xx
        + tangent[3, element] * strain_yy
        + tangent[4, element] * shear_strain
    )
    shear_stress = (
        tangent[2, element] * strain_xx
        + tangent[4, element] * strain_yy
        + tangent[5, element] * shear_strain
    )
    for local_node in range(3):
        node = triangles[element, local_node]
        dx = alpha * area[element] * gradients[local_node, element]
        dy = alpha * area[element] * gradients[local_node + 3, element]
        wp.atomic_add(output, node, free[node] * (stress_xx * dx + shear_stress * dy))  # ty: ignore[invalid-argument-type]
        wp.atomic_add(
            output,  # ty: ignore[invalid-argument-type]  # A Warp field supports atomic updates inside a kernel.
            node_count + node,
            free[node_count + node] * (shear_stress * dx + stress_yy * dy),
        )


@kernel
def _residual(
    load: Vector, internal: Vector, free: Vector, residual: Vector, factor: Any
) -> None:
    dof = wp.tid()
    residual[dof] = free[dof] * (factor * load[dof] - internal[dof])


@kernel
def _add(displacement: Vector, correction: Vector) -> None:
    dof = wp.tid()
    displacement[dof] += displacement.dtype(correction[dof])


@kernel
def _convert(src: Vector, dst: Vector) -> None:
    i = wp.tid()
    dst[i] = dst.dtype(src[i])


class Implicit(_PlaneStrain):
    """Advance absolute load factors and commit only converged states."""

    def __init__(
        self,
        mesh: Mesh,
        force: np.ndarray,
        fixed: np.ndarray,
        *,
        young: float,
        poisson: float,
        yield_stress: float,
        hardening: float,
        device: str = "cuda:0",
        precision: str = "float64",
        graph_cg: bool = False,
        linear_rtol: float | None = None,
        preconditioner: str | None = None,
    ) -> None:
        if precision not in {"float64", "float32", "mixed"}:
            msg = "invalid precision"
            raise ValueError(msg)
        self.dtype = wp.float32 if precision == "float32" else wp.float64
        self.linear = wp.float64 if precision == "float64" else wp.float32
        self.linear_rtol = (
            linear_rtol
            if linear_rtol is not None
            else (1e-10 if precision == "float64" else 1e-4)
        )
        if not 0 < self.linear_rtol < 1:
            msg = "invalid inner tolerance"
            raise ValueError(msg)
        self._initialize(
            mesh,
            force,
            fixed,
            young=young,
            dtype=self.dtype,
            poisson=poisson,
            yield_stress=yield_stress,
            hardening=hardening,
            density=1.0,
            device=device,
        )
        self.free = wp.array(
            (~fixed).astype(np.float64).ravel(), dtype=self.dtype, device=device
        )
        if preconditioner not in {None, "bpx"}:
            msg = "unknown preconditioner"
            raise ValueError(msg)
        self.preconditioner = (
            bpx(mesh.nodes, fixed, device, self.linear) if preconditioner else None
        )
        self.cg_iterations = []
        self.scale = float(np.linalg.norm(force[~fixed]))
        self.factor = 0.0
        self.material.stress.zero_()
        self.tangent = wp.empty_like(self.strain)
        self.graph_cg = graph_cg and wp.get_device(device).is_cuda
        self.mixed = precision == "mixed"
        self.linear_grad = self._linear_copy(self.grad)
        self.linear_area = self._linear_copy(self.area)
        self.linear_free = self._linear_copy(self.free)
        self.linear_tangent = (
            wp.empty(self.tangent.shape, dtype=self.linear, device=device)
            if self.mixed
            else self.tangent
        )
        # Retain the original buffer names for scripts inspecting the solver.
        self.c, self.linear_c, self.M = (
            self.tangent,
            self.linear_tangent,
            self.preconditioner,
        )
        self.operator = LinearOperator(
            (2 * self.n, 2 * self.n), self.linear, device, self._matvec
        )

    def _linear_copy(self, source: wp.array[Any, Any]) -> wp.array[Any, Any]:
        if not self.mixed:
            return source
        destination = wp.empty(source.shape, dtype=self.linear, device=self.device)
        self._convert(source, destination)
        return destination

    def _convert(
        self, source: wp.array[Any, Any], destination: wp.array[Any, Any]
    ) -> None:
        wp.launch(
            _convert,
            source.size,
            inputs=[source.flatten(), destination.flatten()],
            device=self.device,
        )

    def _matvec(
        self,
        x: wp.array[Any, Any],
        y: wp.array[Any, Any],
        z: wp.array[Any, Any],
        alpha: float,
        beta: float,
    ) -> None:
        scale = self.linear(alpha)
        wp.launch(
            _project,
            2 * self.n,
            inputs=[z, y, x, self.linear_free, scale, self.linear(beta)],
            device=self.device,
        )
        wp.launch(
            _action,
            self.ne,
            inputs=[
                self.tri,
                self.linear_grad,
                self.linear_area,
                self.linear_tangent,
                self.linear_free,
                x,
                z,
                scale,
                self.n,
            ],
            device=self.device,
        )

    def solve(
        self,
        factor: float,
        *,
        rtol: float = 1e-8,
        atol: float = 1e-11,
        maxiter: int = 25,
    ) -> list[float]:
        """Return free-force residual norms, including the initial residual."""
        if (
            not np.isfinite([factor, rtol, atol]).all()
            or not 0 < rtol < 1
            or atol < 0
            or maxiter < 0
        ):
            msg = "invalid load factor or Newton settings"
            raise ValueError(msg)
        self.cg_iterations.clear()
        material = self.material
        trial_displacement = wp.clone(self.u)
        state = wp.empty_like(material.state)
        stress = wp.empty_like(material.stress)
        strain = wp.zeros_like(self.strain)
        internal = wp.empty_like(self.internal)
        residual = wp.empty(2 * self.n, dtype=self.dtype, device=self.device)
        rhs = (
            wp.empty(residual.shape, dtype=self.linear, device=self.device)
            if self.mixed
            else residual
        )
        delta = wp.empty_like(rhs)
        captured = None
        history = []
        threshold = max(atol, rtol * self.scale * abs(factor))
        for iteration in range(maxiter + 1):
            wp.copy(state, material.state)
            internal.zero_()
            wp.launch(
                _element,
                self.ne,
                inputs=[
                    self.tri,
                    self.grad,
                    trial_displacement,
                    strain,
                    self.area,
                    state,
                    stress,
                    internal,
                    *material.params,
                ],
                device=self.device,
            )
            wp.launch(
                _residual,
                2 * self.n,
                inputs=[
                    self.external.flatten(),
                    internal.flatten(),
                    self.free,
                    residual,
                    self.dtype(factor),
                ],
                device=self.device,
            )
            residual_norm = float(np.sqrt(wp.utils.array_inner(residual, residual)))
            history.append(residual_norm)
            if not np.isfinite(residual_norm):
                msg = "nonfinite Newton residual"
                raise RuntimeError(msg)
            if residual_norm <= threshold:
                wp.copy(self.u, trial_displacement)
                wp.copy(self.internal, internal)
                wp.copy(self.strain, strain)
                wp.copy(material.state, state)
                wp.copy(material.stress, stress)
                self.factor = factor
                return history
            if iteration == maxiter:
                break
            wp.launch(
                plane_tangent,
                self.ne,
                # Start from the elastic predictor. Tiny roundoff at yield must
                # not select a plastic loading tangent when unloading.
                inputs=[
                    state if iteration == 0 else material.state,
                    state,
                    stress,
                    self.tangent,
                    *material.params,
                ],
                device=self.device,
            )
            if self.mixed:
                self._convert(residual, rhs)
                self._convert(self.tangent, self.linear_tangent)
            delta.zero_()
            if self.graph_cg:
                # The RHS and tangent change in place. Capture once per load so
                # that all corrections share buffers and the same absolute target.
                if captured is None:
                    with wp.ScopedCapture(device=self.device) as capture:
                        metrics = self._cg(rhs, delta, threshold, 0)
                    captured = capture.graph, metrics
                graph, metrics = captured
                wp.capture_launch(graph)
                iteration_buffer, residual_squared, tolerance_squared = cast(
                    "CGMetrics",
                    metrics,
                )
                steps = int(iteration_buffer.numpy()[0])
                cg_residual = float(np.sqrt(residual_squared.numpy()[0]))
                cg_tolerance = float(np.sqrt(tolerance_squared.numpy()[0]))
            else:
                steps, cg_residual, cg_tolerance = cast(
                    "tuple[int, float, float]", self._cg(rhs, delta, threshold, 5)
                )
            self.cg_iterations.append(steps)
            if not np.isfinite(cg_residual) or cg_residual > cg_tolerance:
                msg = (
                    f"CG failed at Newton iteration {iteration}, residual {cg_residual}"
                )
                raise RuntimeError(msg)
            wp.launch(
                _add,
                2 * self.n,
                inputs=[trial_displacement.flatten(), delta],
                device=self.device,
            )
        msg = f"Newton failed at load {factor}, residual {history[-1]}"
        raise RuntimeError(msg)

    def _cg(
        self,
        rhs: wp.array[Any, Any],
        delta: wp.array[Any, Any],
        threshold: float,
        check_every: int,
    ) -> tuple[object, ...]:
        result = cg(
            self.operator,
            rhs,
            delta,
            M=self.preconditioner,
            tol=self.linear_rtol,
            atol=threshold * 0.01,
            maxiter=4 * self.n,
            check_every=check_every,
        )
        if not isinstance(result, tuple):
            msg = "expected synchronous CG result"
            raise TypeError(msg)
        return result
