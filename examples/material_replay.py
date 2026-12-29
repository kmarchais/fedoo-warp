"""Single-point Tet4 replays for the resident path adjoint."""

from typing import TYPE_CHECKING, cast

import warp as wp

from examples.nonlinear_adjoint import BULK, SHEAR, Matrix, Real
from fedoo_warp.solid_kernels import IndexArray, ScalarArray, ScalarField, TensorArray

if TYPE_CHECKING:
    from collections.abc import Callable
kernel = cast("Callable[[Callable[..., None]], wp.Kernel]", wp.kernel)


@kernel
def neohc(
    shape: TensorArray, motion: TensorArray, shear: ScalarArray, forces: TensorArray
) -> None:
    """Differentiate the first Piola stress with bulk modulus held fixed."""
    i = wp.tid()
    inverse = wp.inverse(shape[i])
    eye = wp.identity(n=3, dtype=Real)
    deformation = eye + motion[i] * inverse
    jac = wp.determinant(deformation)
    left = deformation * wp.transpose(deformation)
    deviator = left - wp.trace(left) / Real(3.0) * eye
    kirchhoff = (
        shear[0] * wp.pow(jac, Real(-2.0) / Real(3.0)) * deviator
        + Real(BULK) * jac * wp.log(jac) * eye
    )
    piola = kirchhoff * wp.transpose(wp.inverse(deformation))
    forces[i] = (
        wp.abs(wp.determinant(shape[i])) / Real(6.0) * piola * wp.transpose(inverse)
    )


@kernel
def backstrain(state: ScalarField, start: int, output: TensorArray) -> None:
    """Take one copy per constant-strain tetrahedron."""
    i = wp.tid()
    xy = Real(0.5) * state[start + 3, i]
    xz = Real(0.5) * state[start + 4, i]
    yz = Real(0.5) * state[start + 5, i]
    output[i] = Matrix(
        state[start, i],
        xy,
        xz,
        xy,
        state[start + 1, i],
        yz,
        xz,
        yz,
        state[start + 2, i],
    )


@kernel
def epcha(  # ruff: ignore[too-many-locals, too-many-parameters, too-many-positional-parameters] - Separate history buffers preserve the reverse tape.
    shape: TensorArray,
    motion: TensorArray,
    strength: ScalarArray,
    plastic: TensorArray,
    accumulated: ScalarArray,
    first: TensorArray,
    second: TensorArray,
    forces: TensorArray,
    updated: TensorArray,
    equivalent: ScalarArray,
    alpha: TensorArray,
    beta: TensorArray,
    failed: IndexArray,
) -> None:
    """Replay the two-backstress return with static iterations for Warp reverse mode."""
    i = wp.tid()
    inverse = wp.inverse(shape[i])
    eye = wp.identity(n=3, dtype=Real)
    gradient = motion[i] * inverse
    strain = Real(0.5) * (gradient + wp.transpose(gradient))
    shear = Real(SHEAR)
    third = Real(1.0) / Real(3.0)
    p = plastic[i]
    a = first[i]
    b = second[i]
    eqp = accumulated[i]
    increment = Real(0.0)
    active = True
    for _iteration in range(12):
        flow = Real(2.0) * (
            shear * (strain - p) - third * (Real(5000.0) * a + Real(2000.0) * b)
        )
        dev = flow - third * wp.trace(flow) * eye
        squared = Real(1.5) * wp.ddot(dev, dev)
        decay = wp.exp(Real(-10.0) * eqp)
        radius = strength[0] + Real(100.0) * (Real(1.0) - decay)
        if active and (increment > Real(0.0) or squared > radius * radius):
            mises = wp.sqrt(squared)
            excess = mises - radius
            normal = (Real(1.5) / mises) * dev
            rate_a = normal - Real(50.0) * a
            rate_b = normal - Real(20.0) * b
            modulus = (
                Real(3.0) * shear
                + Real(1000.0) * decay
                + Real(2.0)
                * third
                * wp.ddot(normal, Real(5000.0) * rate_a + Real(2000.0) * rate_b)
            )
            scaled = increment * modulus
            norm = wp.sqrt(excess * excess + scaled * scaled)
            residual = norm + excess - scaled
            change = residual / (modulus * (Real(2.0) + (excess - scaled) / norm))
            increment += change
            eqp += change
            p += change * normal
            a += change * rate_a
            b += change * rate_b
            active = wp.abs(residual) >= Real(1.0e-9) * strength[0]
    if active and increment > Real(0.0):
        wp.atomic_max(failed, 0, 1)
    elastic = strain - p
    stress = (
        Real(2.0) * shear * elastic
        + (Real(BULK) - Real(2.0) * third * shear) * wp.trace(elastic) * eye
    )
    forces[i] = (
        wp.abs(wp.determinant(shape[i])) / Real(6.0) * stress * wp.transpose(inverse)
    )
    updated[i] = p
    equivalent[i] = eqp
    alpha[i] = a
    beta[i] = b
