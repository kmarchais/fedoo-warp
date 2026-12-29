"""Periodic permeability of a cubic pore grid by staggered-grid Stokes solves.

Use unit pressure gradients on the undeformed pore space. The mean flux is
averaged over the entire cell, including the stationary solid. Each column
of the result is K/L² for one gradient, independent of fluid viscosity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator, cg

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    Indices = Scalars = Vectors = Vector = Pair = Any
else:
    Vector = wp.vec3d
    Pair = wp.vec2d
    Indices = wp.array[wp.vec3i]
    Scalars = wp.array[wp.float64]
    Vectors = wp.array[wp.vec3d]

AXES = (0, 1, 2)
RESIDUAL_LIMIT = 1.0e-7
kernel = cast("Callable[[Callable[..., None]], wp.Kernel]", wp.kernel)


@kernel
def _gradient(
    next_cell: Indices, pressure: Scalars, force: Vector, rhs: Vectors
) -> None:
    i = wp.tid()
    j = next_cell[i]
    rhs[i] = (
        force
        + wp.vec3d(pressure[j[0]], pressure[j[1]], pressure[j[2]])
        - wp.vec3d(pressure[i])
    )


@kernel
def _relax(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Warp binds each device buffer positionally.
    prev: Indices,
    after: Indices,
    diagonal: Vectors,
    rhs: Vectors,
    current: Vectors,
    old: Vectors,
    weights: Pair,
) -> None:
    i = wp.tid()
    before = prev[i]
    following = after[i]
    velocity = current[i]
    delta = rhs[i] - wp.cw_mul(velocity, diagonal[i])
    for axis in range(3):
        delta += current[before[axis]] + current[following[axis]]
    updated = velocity + weights[0] * delta + weights[1] * (velocity - old[i])
    for axis in range(3):
        if following[axis] == 0:
            updated[axis] = wp.float64(0.0)
    old[i] = updated


@kernel
def _divergence(
    prev: Indices, velocity: Vectors, y: Scalars, z: Scalars, scale: Pair
) -> None:
    i = wp.tid()
    value = wp.float64(0.0)
    for axis in range(3):
        value += velocity[i][axis] - velocity[prev[i][axis]][axis]
    z[i] = scale[0] * value + scale[1] * y[i]


def stencil(void: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index each positive fluid face by its owner. Index zero is a wall."""
    if (
        void.dtype != bool
        or void.shape != (len(void),) * 3
        or not void.any()
        or void.all()
    ):
        msg = "Expected a cubic boolean mask with both pores and solid"
        raise ValueError(msg)
    ids = np.zeros_like(void, dtype=np.int32)
    ids[void] = np.arange(1, 1 + void.sum())

    def adjacent(step: int) -> np.ndarray:
        return np.pad(
            np.column_stack([np.roll(ids, step, axis)[void] for axis in AXES]),
            ((1, 0), (0, 0)),
        )

    prev, after = adjacent(1), adjacent(-1)
    diagonal = np.full(after.shape, 6.0)
    # An absent normal face has zero velocity. At a tangential wall
    # reflect the velocity with opposite sign across the half-grid gap.
    for axis in AXES:
        for tangent in AXES:
            if axis != tangent:
                for neighbor in (prev, after):
                    diagonal[:, axis] += after[neighbor[:, tangent], axis] == 0
    return prev, after, diagonal


def polynomial(n: int, degree: int) -> list[wp.vec2d]:
    """Chebyshev iteration for the positive velocity Laplacian.

    Its upper spectral bound is 12. The lower endpoint is an estimate,
    so the final solve checks momentum independently of the polynomial.
    """
    low = min(1.0, 64.0 / n**2, (40.0 / degree) ** 2)
    center, radius = (12 + low) / 2, (12 - low) / 2
    alpha = 1 / center
    weights = [wp.vec2d(alpha, 0.0)]
    for k in range(1, degree):
        beta = (radius * alpha) ** 2 / (2 if k == 1 else 4)
        alpha = 1 / (center - beta / alpha)
        weights.append(wp.vec2d(alpha, beta))
    return weights


@dataclass
class Flow:
    """One pressure-gradient experiment and its dimensionless residuals.

    Optional face velocities are indexed by the cell on the negative side
    of each face. Averaging over the spatial indices gives the Darcy flux.
    """

    flux: np.ndarray
    momentum: float
    divergence: float
    iterations: int
    faces: np.ndarray | None = None


class Stokes:
    """Eliminate face velocities and solve for periodic pressure by CG."""

    def __init__(self, void: np.ndarray, degree: int | None = None) -> None:
        self.n = len(void)
        self.stencil = stencil(void)
        self.void = void.copy()
        prev, after, diagonal = self.stencil
        self.count = len(prev)
        self.prev = wp.array(prev, dtype=wp.vec3i)
        self.after = wp.array(after, dtype=wp.vec3i)
        self.diagonal = wp.array(diagonal, dtype=wp.vec3d)
        self.rhs = wp.empty(self.count, dtype=wp.vec3d)
        self.first = wp.empty_like(self.rhs)
        self.second = wp.empty_like(self.rhs)
        self.weights = polynomial(self.n, degree or 5 * self.n)

    def velocity(self, pressure: Scalars, force: wp.vec3d) -> Vectors:
        """Apply the same linear approximate inverse throughout CG."""
        wp.launch(_gradient, self.count, inputs=[self.after, pressure, force, self.rhs])
        current, old = self.first, self.second
        current.zero_()
        old.zero_()
        for weights in self.weights:
            wp.launch(
                _relax,
                self.count,
                inputs=[
                    self.prev,
                    self.after,
                    self.diagonal,
                    self.rhs,
                    current,
                    old,
                    weights,
                ],
            )
            current, old = old, current
        return current

    def apply(
        self, x: Scalars, y: Scalars, z: Scalars, alpha: float, beta: float
    ) -> None:
        """Apply the pressure Schur complement on the compatible subspace."""
        velocity = self.velocity(x, wp.vec3d(0.0))
        wp.launch(
            _divergence,
            self.count,
            inputs=[self.prev, velocity, y, z, wp.vec2d(-alpha, beta)],
        )

    def solution(self, velocity: np.ndarray, rhs: np.ndarray, iterations: int) -> Flow:
        """Recompute the original finite-volume equations on the host."""
        prev, after, diagonal = self.stencil
        imbalance = rhs - diagonal * velocity
        continuity = np.zeros(self.count)
        for axis in AXES:
            imbalance += velocity[prev[:, axis]] + velocity[after[:, axis]]
            continuity += velocity[:, axis] - velocity[prev[:, axis], axis]
        imbalance[after == 0] = 0
        scale = np.sqrt(self.count - 1)
        return Flow(
            velocity.sum(axis=0) / self.n**5,
            float(np.linalg.norm(imbalance) / scale),
            float(np.linalg.norm(continuity) / scale),
            iterations,
        )

    def solve(self, axis: int, *, keep_faces: bool = False) -> Flow:
        """Return the response to a unit driving force along one axis."""
        if axis not in AXES:
            msg = "Expected an axis index in 0, 1, 2"
            raise ValueError(msg)
        pressure = wp.zeros(self.count, dtype=wp.float64)
        rhs = wp.zeros_like(pressure)
        force = wp.vec3d(*np.eye(3)[axis])
        velocity = self.velocity(pressure, force)
        wp.launch(
            _divergence,
            self.count,
            inputs=[self.prev, velocity, pressure, rhs, wp.vec2d(1.0, 0.0)],
        )
        operator = LinearOperator(
            (self.count, self.count), wp.float64, pressure.device, self.apply
        )
        count, _, _ = cast(
            "tuple[int,float,float]",
            cg(
                operator,
                rhs,
                pressure,
                tol=1.0e-10,
                atol=1.0e-11,
                maxiter=500,
                check_every=5,
            ),
        )
        velocity = self.velocity(pressure, force).numpy()
        result = self.solution(velocity, self.rhs.numpy(), count)
        if keep_faces:
            result.faces = np.zeros((*self.void.shape, 3))
            result.faces[self.void] = velocity[1:] / self.n**2
        return result


def permeability(void: np.ndarray) -> np.ndarray:
    """Reject unconverged or nonreciprocal flow before ranking any design."""
    for multiplier in (5, 10, 20):
        system = Stokes(void, multiplier * len(void))
        flows = [system.solve(i) for i in AXES]
        if all(
            flow.momentum < RESIDUAL_LIMIT and flow.divergence < RESIDUAL_LIMIT
            for flow in flows
        ):
            tensor = np.column_stack([flow.flux for flow in flows])
            if not np.allclose(tensor, tensor.T, atol=1.0e-11, rtol=1.0e-6):
                msg = "Permeability violates Stokes reciprocity"
                raise ValueError(msg)
            return tensor
    msg = "Stokes residual exceeds the acceptance limit"
    raise ValueError(msg)
