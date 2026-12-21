"""Load-controlled, small-strain plane strain with matrix-free Newton-CG."""

from typing import Any, cast

import numpy as np
import warp as wp
from simcoon_warp.plasticity import plane_tangent
from warp.optim.linear import LinearOperator, cg

from .explicit import Field, Index, Vector, _element, _PlaneStrain
from .multilevel import bpx


@wp.kernel
def _project(z: Vector, y: Vector, x: Vector, free: Vector, a: Any, b: Any):
    i = wp.tid()
    value = x.dtype(0.0)
    if b != x.dtype(0.0):
        value = b * y[i]
    if free[i] == x.dtype(0.0):
        value += a * x[i]
    z[i] = value


@wp.kernel
def _action(
    tri: Index,
    grad: Field,
    area: Vector,
    c: Field,
    free: Vector,
    x: Vector,
    z: Vector,
    a: Any,
    n: int,
):
    i = wp.tid()
    xx = x.dtype(0.0)
    yy = x.dtype(0.0)
    xy = x.dtype(0.0)
    for j in range(3):
        k = tri[i, j]
        ux = free[k] * x[k]
        uy = free[n + k] * x[n + k]
        xx += grad[j, i] * ux
        yy += grad[j + 3, i] * uy
        xy += grad[j + 3, i] * ux + grad[j, i] * uy
    sx = c[0, i] * xx + c[1, i] * yy + c[2, i] * xy
    sy = c[1, i] * xx + c[3, i] * yy + c[4, i] * xy
    t = c[2, i] * xx + c[4, i] * yy + c[5, i] * xy
    for j in range(3):
        k = tri[i, j]
        dx = a * area[i] * grad[j, i]
        dy = a * area[i] * grad[j + 3, i]
        wp.atomic_add(z, k, free[k] * (sx * dx + t * dy))  # ty: ignore[invalid-argument-type]
        wp.atomic_add(z, n + k, free[n + k] * (t * dx + sy * dy))  # ty: ignore[invalid-argument-type]


@wp.kernel
def _residual(load: Vector, internal: Vector, free: Vector, r: Vector, factor: Any):
    i = wp.tid()
    r[i] = free[i] * (factor * load[i] - internal[i])


@wp.kernel
def _add(x: Vector, d: Vector):
    i = wp.tid()
    x[i] += x.dtype(d[i])


@wp.kernel
def _convert(src: Vector, dst: Vector):
    i = wp.tid()
    dst[i] = dst.dtype(src[i])


class Implicit(_PlaneStrain):
    """Call solve with successive absolute load factors. Only converged states commit."""

    def __init__(
        self,
        mesh,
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
    ):
        if precision not in ("float64", "float32", "mixed"):
            raise ValueError("invalid precision")
        self.dtype = wp.float32 if precision == "float32" else wp.float64
        self.linear = wp.float64 if precision == "float64" else wp.float32
        self.linear_rtol = (
            linear_rtol
            if linear_rtol is not None
            else (1e-10 if precision == "float64" else 1e-4)
        )
        if not 0 < self.linear_rtol < 1:
            raise ValueError("invalid inner tolerance")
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
        if preconditioner not in (None, "bpx"):
            raise ValueError("unknown preconditioner")
        self.M = bpx(mesh, fixed, device, self.linear) if preconditioner else None
        self.cg_iterations = []
        self.scale = float(np.linalg.norm(force[~fixed]))
        self.factor = 0.0
        self.material.stress.zero_()
        self.c = wp.empty_like(self.strain)
        self.graph_cg = graph_cg and wp.get_device(device).is_cuda
        self.mixed = precision == "mixed"
        self.linear_grad = self._linear_copy(self.grad)
        self.linear_area = self._linear_copy(self.area)
        self.linear_free = self._linear_copy(self.free)
        self.linear_c = (
            wp.empty(self.c.shape, dtype=self.linear, device=device)
            if self.mixed
            else self.c
        )
        self.operator = LinearOperator(
            (2 * self.n, 2 * self.n), self.linear, device, self._matvec
        )

    def _linear_copy(self, x):
        if not self.mixed:
            return x
        out = wp.empty(x.shape, dtype=self.linear, device=self.device)
        self._convert(x, out)
        return out

    def _convert(self, x, out):
        wp.launch(
            _convert, x.size, inputs=[x.flatten(), out.flatten()], device=self.device
        )

    def _matvec(self, x, y, z, alpha, beta):
        a = self.linear(alpha)
        wp.launch(
            _project,
            2 * self.n,
            inputs=[z, y, x, self.linear_free, a, self.linear(beta)],
            device=self.device,
        )
        wp.launch(
            _action,
            self.ne,
            inputs=[
                self.tri,
                self.linear_grad,
                self.linear_area,
                self.linear_c,
                self.linear_free,
                x,
                z,
                a,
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
    ):
        """Return free-force residual norms, including the initial residual."""
        if (
            not np.isfinite([factor, rtol, atol]).all()
            or not 0 < rtol < 1
            or atol < 0
            or maxiter < 0
        ):
            raise ValueError("invalid load factor or Newton settings")
        self.cg_iterations.clear()
        mat = self.material
        u = wp.clone(self.u)
        state = wp.empty_like(mat.state)
        stress = wp.empty_like(mat.stress)
        strain = wp.zeros_like(self.strain)
        internal = wp.empty_like(self.internal)
        r = wp.empty(2 * self.n, dtype=self.dtype, device=self.device)
        rhs = (
            wp.empty(r.shape, dtype=self.linear, device=self.device)
            if self.mixed
            else r
        )
        delta = wp.empty_like(rhs)
        captured = None
        history = []
        threshold = max(atol, rtol * self.scale * abs(factor))
        for iteration in range(maxiter + 1):
            wp.copy(state, mat.state)
            internal.zero_()
            wp.launch(
                _element,
                self.ne,
                inputs=[
                    self.tri,
                    self.grad,
                    u,
                    strain,
                    self.area,
                    state,
                    stress,
                    internal,
                    *mat.params,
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
                    r,
                    self.dtype(factor),
                ],
                device=self.device,
            )
            norm = float(np.sqrt(wp.utils.array_inner(r, r)))
            history.append(norm)
            if not np.isfinite(norm):
                raise RuntimeError("nonfinite Newton residual")
            if norm <= threshold:
                wp.copy(self.u, u)
                wp.copy(self.internal, internal)
                wp.copy(self.strain, strain)
                wp.copy(mat.state, state)
                wp.copy(mat.stress, stress)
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
                    state if iteration == 0 else mat.state,
                    state,
                    stress,
                    self.c,
                    *mat.params,
                ],
                device=self.device,
            )
            if self.mixed:
                self._convert(r, rhs)
                self._convert(self.c, self.linear_c)
            delta.zero_()
            if self.graph_cg:
                # The RHS and tangent change in place. Capture once per load so
                # that all corrections share buffers and the same absolute target.
                if captured is None:
                    with wp.ScopedCapture(device=self.device) as capture:
                        metrics = self._cg(rhs, delta, threshold, 0)
                    captured = capture.graph
                wp.capture_launch(captured)
                it, rr, tt = cast(tuple[wp.array, wp.array, wp.array], metrics)
                steps = int(it.numpy()[0])
                err = float(np.sqrt(rr.numpy()[0]))
                tol = float(np.sqrt(tt.numpy()[0]))
            else:
                steps, err, tol = cast(
                    tuple[int, float, float], self._cg(rhs, delta, threshold, 5)
                )
            self.cg_iterations.append(steps)
            if not np.isfinite(err) or err > tol:
                raise RuntimeError(
                    f"CG failed at Newton iteration {iteration}, residual {err}"
                )
            wp.launch(_add, 2 * self.n, inputs=[u.flatten(), delta], device=self.device)
        raise RuntimeError(f"Newton failed at load {factor}, residual {history[-1]}")

    def _cg(self, rhs, delta, threshold, check_every):
        result = cg(
            self.operator,
            rhs,
            delta,
            M=self.M,
            tol=self.linear_rtol,
            atol=threshold * 0.01,
            maxiter=4 * self.n,
            check_every=check_every,
        )
        if not isinstance(result, tuple):
            raise TypeError("expected synchronous CG result")
        return result
