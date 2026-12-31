"""Warp solids with FP64 Newton updates and optional mixed linear solves."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp
from fedoo.core.newton import force_error, solve_equilibrium
from fedoo.lib_elements.operators import reference_rule
from simcoon_warp import chaboche as chaboche_law
from simcoon_warp.chaboche import VoigtVector, epcha_point, load_voigt
from simcoon_warp.hyperelastic import (
    hencky_log_strain,
    neohc_cauchy_and_pk1,
    neohc_work_increment,
)
from simcoon_warp.plasticity import epicp_3d_point
from simcoon_warp.viscoelastic import (
    isotropic_3d,
    visco_coefficients,
    visco_point_update,
)
from warp.optim.linear import cg, preconditioner
from warp.sparse import bsr_from_triplets

from ._typing import kernel
from .aggregation import AggregationCG
from .solid_cg import SparseSolidCG, StructuredSolidCG, structured_hex8_colors
from .solid_grid import grid_side, solid_bpx

_ROOT_HARDENING_EXPONENT = 0.5
_SUBSTEPPED_EPCHA_SIZE = 11
Float64: Any = wp.float64
Vector3D: Any = wp.vec3d
Tensor3D: Any = wp.mat33d
WorkVector: Any = wp.vec4d
IDENTITY: Any = wp.constant(
    Tensor3D(
        Float64(1.0),
        Float64(0.0),
        Float64(0.0),
        Float64(0.0),
        Float64(1.0),
        Float64(0.0),
        Float64(0.0),
        Float64(0.0),
        Float64(1.0),
    )
)
_BUCKETS = 256
_EPICP_STRENGTH_IDX = 3
_EPICP_HARDENING_IDX = 4
_EPICP_EXPONENT_IDX = 5

if TYPE_CHECKING:
    from collections.abc import Callable

    IndexArray = IndexField = ScalarArray = ScalarField = ScalarField3D = (
        VectorArray
    ) = TensorArray = TensorField = VectorField3D = Any
else:
    IndexArray = wp.array[wp.int32]
    IndexField = wp.array2d[wp.int32]
    ScalarArray = wp.array[Float64]
    ScalarField = wp.array2d[Float64]
    ScalarField3D = wp.array3d[Float64]
    VectorArray = wp.array[Vector3D]
    TensorArray = wp.array[Tensor3D]
    TensorField = wp.array2d[Tensor3D]
    VectorField3D = wp.array3d[Vector3D]


@wp.func
def _voigt_idx(i: int, j: int) -> int:
    return i if i == j else i + j + 2


@wp.func
def _small_strain(
    cells: IndexField,
    grad: VectorField3D,
    displacement: VectorArray,
    element: int,
    quadrature: int,
    initial: Tensor3D,
) -> VoigtVector:
    """Add the given macro gradient before computing engineering strain."""
    grad_u = initial
    for local_node in range(cells.shape[1]):
        grad_u += wp.outer(
            displacement[cells[element, local_node]],
            grad[element, quadrature, local_node],
        )
    return VoigtVector(
        grad_u[0, 0],
        grad_u[1, 1],
        grad_u[2, 2],
        grad_u[0, 1] + grad_u[1, 0],
        grad_u[0, 2] + grad_u[2, 0],
        grad_u[1, 2] + grad_u[2, 1],
    )


@wp.func
def _stress_tensor(stress_vector: VoigtVector) -> Tensor3D:
    return Tensor3D(
        stress_vector[0],
        stress_vector[3],
        stress_vector[4],
        stress_vector[3],
        stress_vector[1],
        stress_vector[5],
        stress_vector[4],
        stress_vector[5],
        stress_vector[2],
    )


@kernel
def _solid_geom(
    cells: IndexField,
    xyz: VectorArray,
    reference_gradients: ScalarField3D,
    reference_weights: ScalarArray,
    grad: VectorField3D,
    weight: ScalarField,
    failure_flag: IndexArray,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    jacobian = Tensor3D()
    for local_node in range(width):
        position = xyz[cells[element, local_node]]
        d0 = reference_gradients[quadrature, 0, local_node]
        d1 = reference_gradients[quadrature, 1, local_node]
        d2 = reference_gradients[quadrature, 2, local_node]
        jacobian[0, 0] = jacobian[0, 0] + d0 * position[0]
        jacobian[0, 1] = jacobian[0, 1] + d0 * position[1]
        jacobian[0, 2] = jacobian[0, 2] + d0 * position[2]
        jacobian[1, 0] = jacobian[1, 0] + d1 * position[0]
        jacobian[1, 1] = jacobian[1, 1] + d1 * position[1]
        jacobian[1, 2] = jacobian[1, 2] + d1 * position[2]
        jacobian[2, 0] = jacobian[2, 0] + d2 * position[0]
        jacobian[2, 1] = jacobian[2, 1] + d2 * position[1]
        jacobian[2, 2] = jacobian[2, 2] + d2 * position[2]
    determinant = wp.determinant(jacobian)
    if not (determinant > Float64(0.0)):
        wp.atomic_max(failure_flag, 0, 1)
        return
    inv_j = wp.inverse(jacobian)
    weight[element, quadrature] = reference_weights[quadrature] * determinant
    for local_node in range(width):
        d0 = reference_gradients[quadrature, 0, local_node]
        d1 = reference_gradients[quadrature, 1, local_node]
        d2 = reference_gradients[quadrature, 2, local_node]
        g0 = inv_j[0, 0] * d0 + inv_j[0, 1] * d1 + inv_j[0, 2] * d2  # ty: ignore[not-subscriptable]
        g1 = inv_j[1, 0] * d0 + inv_j[1, 1] * d1 + inv_j[1, 2] * d2  # ty: ignore[not-subscriptable]
        g2 = inv_j[2, 0] * d0 + inv_j[2, 1] * d1 + inv_j[2, 2] * d2  # ty: ignore[not-subscriptable]
        grad[element, quadrature, local_node] = Vector3D(g0, g1, g2)


@kernel
def _solid_assemble_general(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    free: VectorArray,
    full_tangent: ScalarField,
    rows: IndexArray,
    cols: IndexArray,
    blocks: TensorArray,
) -> None:
    """Assemble BSR 3x3 blocks from 81-entry 4th-order GP tangents (q*ne + e)."""
    element, local_row, local_column = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    quadrature_count = weight.shape[1]
    row_node = cells[element, local_row]
    column_node = cells[element, local_column]
    block_index = (element * width + local_row) * width + local_column
    rows[block_index] = row_node
    cols[block_index] = column_node
    row_mask = free[row_node]
    column_mask = free[column_node]
    block = Tensor3D()
    for quadrature in range(quadrature_count):
        point = quadrature * element_count + element
        point_weight = weight[element, quadrature]
        row_gradient = grad[element, quadrature, local_row]
        column_gradient = grad[element, quadrature, local_column]
        for row in range(3):
            if row_mask[row] == Float64(0.0):
                continue
            for column in range(3):
                if column_mask[column] == Float64(0.0):
                    continue
                entry = Float64(0.0)
                for k in range(3):
                    row9 = 3 * row + k
                    for tensor_column in range(3):
                        col9 = 3 * column + tensor_column
                        entry += (
                            row_gradient[k]
                            * full_tangent[point, 9 * row9 + col9]
                            * column_gradient[tensor_column]
                        )
                block[row, column] = block[row, column] + point_weight * entry
    if row_node == column_node and local_row == local_column:
        for row in range(3):
            if row_mask[row] == Float64(0.0):
                block[row, row] = Float64(1.0)
    blocks[block_index] = block


@kernel
def _solid_assemble_sym21(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    free: VectorArray,
    tang21: ScalarField,
    rows: IndexArray,
    cols: IndexArray,
    blocks: TensorArray,
) -> None:
    """Assemble BSR 3x3 blocks from packed 21-entry symmetric Voigt tangents."""
    element, local_row, local_column = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    quadrature_count = weight.shape[1]
    row_node = cells[element, local_row]
    column_node = cells[element, local_column]
    block_index = (element * width + local_row) * width + local_column
    rows[block_index] = row_node
    cols[block_index] = column_node
    row_mask = free[row_node]
    column_mask = free[column_node]
    k00 = Float64(0.0)
    k01 = Float64(0.0)
    k02 = Float64(0.0)
    k10 = Float64(0.0)
    k11 = Float64(0.0)
    k12 = Float64(0.0)
    k20 = Float64(0.0)
    k21 = Float64(0.0)
    k22 = Float64(0.0)
    if (
        row_mask[0] != Float64(0.0)
        or row_mask[1] != Float64(0.0)
        or row_mask[2] != Float64(0.0)
    ) and (
        column_mask[0] != Float64(0.0)
        or column_mask[1] != Float64(0.0)
        or column_mask[2] != Float64(0.0)
    ):
        for quadrature in range(quadrature_count):
            point = quadrature * element_count + element
            w = weight[element, quadrature]
            ga = grad[element, quadrature, local_row]
            gb = grad[element, quadrature, local_column]
            gx, gy, gz = ga[0], ga[1], ga[2]
            hx, hy, hz = gb[0], gb[1], gb[2]
            c00 = Float64(tang21[point, 0])
            c01 = Float64(tang21[point, 1])
            c02 = Float64(tang21[point, 2])
            c03 = Float64(tang21[point, 3])
            c04 = Float64(tang21[point, 4])
            c05 = Float64(tang21[point, 5])
            c11 = Float64(tang21[point, 6])
            c12 = Float64(tang21[point, 7])
            c13 = Float64(tang21[point, 8])
            c14 = Float64(tang21[point, 9])
            c15 = Float64(tang21[point, 10])
            c22 = Float64(tang21[point, 11])
            c23 = Float64(tang21[point, 12])
            c24 = Float64(tang21[point, 13])
            c25 = Float64(tang21[point, 14])
            c33 = Float64(tang21[point, 15])
            c34 = Float64(tang21[point, 16])
            c35 = Float64(tang21[point, 17])
            c44 = Float64(tang21[point, 18])
            c45 = Float64(tang21[point, 19])
            c55 = Float64(tang21[point, 20])
            t0 = c00 * hx + c03 * hy + c04 * hz
            t1 = c01 * hx + c13 * hy + c14 * hz
            t2 = c02 * hx + c23 * hy + c24 * hz
            t3 = c03 * hx + c33 * hy + c34 * hz
            t4 = c04 * hx + c34 * hy + c44 * hz
            t5 = c05 * hx + c35 * hy + c45 * hz
            k00 += w * (gx * t0 + gy * t3 + gz * t4)
            k10 += w * (gy * t1 + gx * t3 + gz * t5)
            k20 += w * (gz * t2 + gx * t4 + gy * t5)
            t0 = c01 * hy + c03 * hx + c05 * hz
            t1 = c11 * hy + c13 * hx + c15 * hz
            t2 = c12 * hy + c23 * hx + c25 * hz
            t3 = c13 * hy + c33 * hx + c35 * hz
            t4 = c14 * hy + c34 * hx + c45 * hz
            t5 = c15 * hy + c35 * hx + c55 * hz
            k01 += w * (gx * t0 + gy * t3 + gz * t4)
            k11 += w * (gy * t1 + gx * t3 + gz * t5)
            k21 += w * (gz * t2 + gx * t4 + gy * t5)
            t0 = c02 * hz + c04 * hx + c05 * hy
            t1 = c12 * hz + c14 * hx + c15 * hy
            t2 = c22 * hz + c24 * hx + c25 * hy
            t3 = c23 * hz + c34 * hx + c35 * hy
            t4 = c24 * hz + c44 * hx + c45 * hy
            t5 = c25 * hz + c45 * hx + c55 * hy
            k02 += w * (gx * t0 + gy * t3 + gz * t4)
            k12 += w * (gy * t1 + gx * t3 + gz * t5)
            k22 += w * (gz * t2 + gx * t4 + gy * t5)
    block = Tensor3D(
        k00 * row_mask[0] * column_mask[0],
        k01 * row_mask[0] * column_mask[1],
        k02 * row_mask[0] * column_mask[2],
        k10 * row_mask[1] * column_mask[0],
        k11 * row_mask[1] * column_mask[1],
        k12 * row_mask[1] * column_mask[2],
        k20 * row_mask[2] * column_mask[0],
        k21 * row_mask[2] * column_mask[1],
        k22 * row_mask[2] * column_mask[2],
    )
    if row_node == column_node and local_row == local_column:
        for row in range(3):
            if row_mask[row] == Float64(0.0):
                block[row, row] = Float64(1.0)
    blocks[block_index] = block


@kernel
def _solid_bc_rhs_sym21(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    free: VectorArray,
    tang21: ScalarField,
    du_bc: VectorArray,
    rhs: VectorArray,
) -> None:
    """Subtract K_fc * du_bc from rhs using the packed 21-entry symmetric tangent."""
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    point = quadrature * element_count + element
    point_weight = weight[element, quadrature]
    grad_u = Tensor3D()
    any_nz = wp.int32(0)
    for b in range(width):
        delta_bc = du_bc[cells[element, b]]
        if (
            delta_bc[0] != Float64(0.0)
            or delta_bc[1] != Float64(0.0)
            or delta_bc[2] != Float64(0.0)
        ):
            any_nz = 1
            grad_u += wp.outer(delta_bc, grad[element, quadrature, b])
    if any_nz == 0:
        return
    e0 = grad_u[0, 0]
    e1 = grad_u[1, 1]
    e2 = grad_u[2, 2]
    e3 = grad_u[0, 1] + grad_u[1, 0]
    e4 = grad_u[0, 2] + grad_u[2, 0]
    e5 = grad_u[1, 2] + grad_u[2, 1]
    c00 = Float64(tang21[point, 0])
    c01 = Float64(tang21[point, 1])
    c02 = Float64(tang21[point, 2])
    c03 = Float64(tang21[point, 3])
    c04 = Float64(tang21[point, 4])
    c05 = Float64(tang21[point, 5])
    c11 = Float64(tang21[point, 6])
    c12 = Float64(tang21[point, 7])
    c13 = Float64(tang21[point, 8])
    c14 = Float64(tang21[point, 9])
    c15 = Float64(tang21[point, 10])
    c22 = Float64(tang21[point, 11])
    c23 = Float64(tang21[point, 12])
    c24 = Float64(tang21[point, 13])
    c25 = Float64(tang21[point, 14])
    c33 = Float64(tang21[point, 15])
    c34 = Float64(tang21[point, 16])
    c35 = Float64(tang21[point, 17])
    c44 = Float64(tang21[point, 18])
    c45 = Float64(tang21[point, 19])
    c55 = Float64(tang21[point, 20])
    s0 = c00 * e0 + c01 * e1 + c02 * e2 + c03 * e3 + c04 * e4 + c05 * e5
    s1 = c01 * e0 + c11 * e1 + c12 * e2 + c13 * e3 + c14 * e4 + c15 * e5
    s2 = c02 * e0 + c12 * e1 + c22 * e2 + c23 * e3 + c24 * e4 + c25 * e5
    s3 = c03 * e0 + c13 * e1 + c23 * e2 + c33 * e3 + c34 * e4 + c35 * e5
    s4 = c04 * e0 + c14 * e1 + c24 * e2 + c34 * e3 + c44 * e4 + c45 * e5
    s5 = c05 * e0 + c15 * e1 + c25 * e2 + c35 * e3 + c45 * e4 + c55 * e5
    stress_inc = Tensor3D(s0, s3, s4, s3, s1, s5, s4, s5, s2)
    for a in range(width):
        i = cells[element, a]
        free_mask = free[i]
        f_loc = stress_inc * grad[element, quadrature, a]
        out = Vector3D(
            -point_weight * free_mask[0] * f_loc[0],
            -point_weight * free_mask[1] * f_loc[1],
            -point_weight * free_mask[2] * f_loc[2],
        )
        wp.atomic_add(rhs, i, out)


@kernel
def _solid_assemble_isotropic(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    free: VectorArray,
    bulk: Float64,
    shear: Float64,
    rows: IndexArray,
    cols: IndexArray,
    blocks: TensorArray,
) -> None:
    element, local_row, local_column = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    quadrature_count = weight.shape[1]
    row_node = cells[element, local_row]
    column_node = cells[element, local_column]
    block_index = (element * width + local_row) * width + local_column
    rows[block_index] = row_node
    cols[block_index] = column_node
    row_mask = free[row_node]
    column_mask = free[column_node]
    lame_lambda = bulk - Float64(2.0) * shear / Float64(3.0)
    block = Tensor3D()
    for quadrature in range(quadrature_count):
        point_weight = weight[element, quadrature]
        row_gradient = grad[element, quadrature, local_row]
        column_gradient = grad[element, quadrature, local_column]
        dot_xy = wp.dot(row_gradient, column_gradient)
        for row in range(3):
            if row_mask[row] == Float64(0.0):
                continue
            for column in range(3):
                if column_mask[column] == Float64(0.0):
                    continue
                val = lame_lambda * row_gradient[row] * column_gradient[
                    column
                ] + shear * (
                    row_gradient[column] * column_gradient[row]
                    + (dot_xy if row == column else Float64(0.0))
                )
                block[row, column] = block[row, column] + point_weight * val
    if row_node == column_node and local_row == local_column:
        for row in range(3):
            if row_mask[row] == Float64(0.0):
                block[row, row] = Float64(1.0)
    blocks[block_index] = block


@kernel
def _solid_bc_rhs(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    free: VectorArray,
    full_tangent: ScalarField,
    du_bc: VectorArray,
    rhs: VectorArray,
) -> None:
    """Subtract K_fc * du_bc from rhs on free DOFs for clean initial prediction."""
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    point = quadrature * element_count + element
    point_weight = weight[element, quadrature]
    # Compute dF = sum_b du_bc[b] outer grad[b]
    gradient_increment = Tensor3D()
    any_nz = wp.int32(0)  # Mutable loop flag in Warp codegen.
    for b in range(width):
        delta_bc = du_bc[cells[element, b]]
        if (
            delta_bc[0] != Float64(0.0)
            or delta_bc[1] != Float64(0.0)
            or delta_bc[2] != Float64(0.0)
        ):
            any_nz = 1
            column_gradient = grad[element, quadrature, b]
            for s in range(3):
                for tensor_column in range(3):
                    gradient_increment[s, tensor_column] = (
                        gradient_increment[s, tensor_column]
                        + delta_bc[s] * column_gradient[tensor_column]
                    )
    if any_nz == 0:
        return
    # Contract the material tangent with the gradient increment.
    stress_increment = Tensor3D()
    for r in range(3):
        for k in range(3):
            row9 = 3 * r + k
            acc = Float64(0.0)
            for s in range(3):
                for tensor_column in range(3):
                    acc += (
                        full_tangent[point, 9 * row9 + 3 * s + tensor_column]
                        * gradient_increment[s, tensor_column]
                    )
            stress_increment[r, k] = acc
    for a in range(width):
        i = cells[element, a]
        free_mask = free[i]
        row_gradient = grad[element, quadrature, a]
        f_loc = stress_increment * row_gradient
        out = Vector3D(
            -point_weight * free_mask[0] * f_loc[0],
            -point_weight * free_mask[1] * f_loc[1],
            -point_weight * free_mask[2] * f_loc[2],
        )
        wp.atomic_add(rhs, i, out)


@kernel
def _solid_bc_rhs_iso(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    free: VectorArray,
    bulk: Float64,
    shear: Float64,
    du_bc: VectorArray,
    rhs: VectorArray,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    point_weight = weight[element, quadrature]
    grad_u = Tensor3D()
    any_nz = wp.int32(0)  # Mutable loop flag in Warp codegen.
    for b in range(width):
        delta_bc = du_bc[cells[element, b]]
        if (
            delta_bc[0] != Float64(0.0)
            or delta_bc[1] != Float64(0.0)
            or delta_bc[2] != Float64(0.0)
        ):
            any_nz = 1
            grad_u += wp.outer(delta_bc, grad[element, quadrature, b])
    if any_nz == 0:
        return
    strain = (grad_u + wp.transpose(grad_u)) * Float64(0.5)
    dsigma = isotropic_3d(strain, bulk, shear)
    for a in range(width):
        i = cells[element, a]
        free_mask = free[i]
        f_loc = dsigma * grad[element, quadrature, a]
        out = Vector3D(
            -point_weight * free_mask[0] * f_loc[0],
            -point_weight * free_mask[1] * f_loc[1],
            -point_weight * free_mask[2] * f_loc[2],
        )
        wp.atomic_add(rhs, i, out)


def piola_tangent(
    scalar: Callable[..., Any], finite: Callable[..., Any]
) -> Callable[..., bool]:
    r"""Pack the total Lagrangian neo-Hookean tangent :math:`\partial P/\partial F`.

    For :math:`P=s F + h F^{-\mathsf{T}}`, differentiate both stress
    factors and the inverse transpose. Rows and columns use row-major order.
    """

    def store(
        gradient: Any,
        inverse_t: Any,
        shear: Any,
        shift: Any,
        curvature: Any,
        packed: Any,
        point: int,
    ) -> bool:
        factor = scalar(2.0) * shear / scalar(3.0)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    for m in range(3):
                        x = inverse_t[i, j]
                        y = inverse_t[k, m]
                        entry = (
                            (shear if i == k and j == m else scalar(0.0))
                            - factor * (x * gradient[k, m] + y * gradient[i, j])
                            + curvature * x * y
                            - shift * inverse_t[i, m] * inverse_t[k, j]
                        )
                        if not finite(entry):
                            return False
                        packed[point, 9 * (3 * i + j) + 3 * k + m] = entry
        return True

    return store


@lru_cache(maxsize=1)
def _neohc_kernel() -> wp.Kernel:
    """Compile the finite-strain point update only for a neo-Hookean solve."""
    compile_point = wp.func(module="unique")
    tangent = compile_point(piola_tangent(Float64, wp.isfinite))

    @compile_point
    def integrate(
        element: int,
        quadrature: int,
        cells: IndexField,
        grad: VectorField3D,
        weight: ScalarField,
        displacement: VectorArray,
        props: ScalarArray,
        old_strain: ScalarField,
        _old_stress: ScalarField,
        old_f: TensorArray,
        old_work: ScalarField,
        trial_strain: ScalarField,
        trial_stress: ScalarField,
        trial_f: TensorArray,
        trial_work: ScalarField,
        full_tangent: ScalarField,
        internal_force: VectorArray,
    ) -> bool:
        shear_modulus = props[0]
        bulk_modulus = props[1]
        element_count = cells.shape[0]
        width = cells.shape[1]
        point = quadrature * element_count + element
        def_grad = IDENTITY
        for local_node in range(width):
            def_grad += wp.outer(
                displacement[cells[element, local_node]],
                grad[element, quadrature, local_node],
            )
        (
            ok,
            cauchy,
            pk1,
            inverse_transpose,
            jacobian,
            scaled_shear,
            volumetric_stress,
            trace,
        ) = neohc_cauchy_and_pk1(shear_modulus, bulk_modulus, def_grad)
        if ok == 0:
            return False
        e_new = hencky_log_strain(def_grad)
        delta_strain = e_new - load_voigt(old_strain, 0, point)
        work_increment = neohc_work_increment(
            shear_modulus,
            bulk_modulus,
            def_grad,
            old_f[point],
            delta_strain,
        )
        trial_f[point] = def_grad
        for k in range(6):
            trial_strain[k, point] = e_new[k]
            trial_stress[k, point] = cauchy[k]
        trial_work[0, point] = old_work[0, point] + work_increment
        trial_work[1, point] = old_work[1, point] + work_increment
        trial_work[2, point] = old_work[2, point]
        trial_work[3, point] = old_work[3, point]

        c_bulk = (
            volumetric_stress
            + bulk_modulus * jacobian
            + Float64(2.0) * scaled_shear * trace / Float64(9.0)
        )
        c_iso = volumetric_stress - scaled_shear * trace / Float64(3.0)
        if not tangent(
            def_grad,
            inverse_transpose,
            scaled_shear,
            c_iso,
            c_bulk,
            full_tangent,
            point,
        ):
            return False

        point_weight = weight[element, quadrature]
        for local_node in range(width):
            wp.atomic_add(
                internal_force,
                cells[element, local_node],
                (pk1 * grad[element, quadrature, local_node]) * point_weight,
            )

        return True

    return solid_kernel(integrate)


def plastic_quadrature(
    scalar: Callable[..., Any],
    vector: Callable[[], Any],
    trial: Callable[..., Any],
    scatter: Callable[..., Any],
    finite: Callable[..., Any],
) -> Callable[..., bool]:
    """Compile strain, trial state, tangent packing and B-transpose times stress.

    At each point, gather engineering strain from nodal displacements, pack
    the upper triangle of the symmetric tangent and add volume times the stress
    tensor applied to each shape gradient. Numba uses thread-local forces.
    Warp accumulates nodal forces atomically.
    All trials read the same committed history, including rejected Newton steps.
    """

    def integrate(
        element: int,
        quadrature: int,
        cells: Any,
        grad: Any,
        weight: Any,
        displacement: Any,
        props: Any,
        old_strain: Any,
        old_stress: Any,
        old_state: Any,
        old_work: Any,
        strain: Any,
        stress: Any,
        state: Any,
        work: Any,
        packed: Any,
        force: Any,
    ) -> bool:
        point = quadrature * cells.shape[0] + element
        current = vector()
        for node in range(cells.shape[1]):
            motion = displacement[cells[element, node]]
            gradient = grad[element, quadrature, node]
            for i in range(3):
                current[i] = current[i] + motion[i] * gradient[i]
            current[3] = current[3] + motion[0] * gradient[1] + motion[1] * gradient[0]
            current[4] = current[4] + motion[0] * gradient[2] + motion[2] * gradient[0]
            current[5] = current[5] + motion[1] * gradient[2] + motion[2] * gradient[1]
        previous = vector()
        initial = vector()
        for i in range(6):
            previous[i] = old_strain[i, point]
            initial[i] = old_stress[i, point]
        valid, sigma, tangent = trial(
            current,
            previous,
            initial,
            old_state,
            state,
            point,
            props,
            old_work,
            work,
            strain,
        )
        if not valid:
            return False
        for i in range(6):
            stress[i, point] = sigma[i]
            for j in range(6):
                if not finite(tangent[i, j]):
                    return False
                if j >= i:
                    # The resident CG and SPD solvers require the symmetric part.
                    packed[point, 6 * i - i * (i + 1) // 2 + j] = scalar(0.5) * (
                        tangent[i, j] + tangent[j, i]
                    )
        volume = weight[element, quadrature]
        for node in range(cells.shape[1]):
            gradient = grad[element, quadrature, node]
            x = volume * (
                sigma[0] * gradient[0] + sigma[3] * gradient[1] + sigma[4] * gradient[2]
            )
            y = volume * (
                sigma[3] * gradient[0] + sigma[1] * gradient[1] + sigma[5] * gradient[2]
            )
            z = volume * (
                sigma[4] * gradient[0] + sigma[5] * gradient[1] + sigma[2] * gradient[2]
            )
            scatter(force, cells[element, node], x, y, z)
        return True

    return integrate


@wp.func
def scatter_force(
    force: VectorArray, node: int, x: Float64, y: Float64, z: Float64
) -> None:
    """Add one quadrature point's nodal force to the global vector."""
    wp.atomic_add(force, node, Vector3D(x, y, z))


def solid_kernel(integrate: Any) -> wp.Kernel:
    """Launch a point integrator with either flat history or tensor history."""
    # Warp specializes the two history fields to the arrays supplied at launch.
    material_kernel = cast(
        "Callable[[Callable[..., None]], wp.Kernel]",
        wp.kernel(module="unique", enable_backward=False),
    )

    @material_kernel
    def evaluate(
        cells: IndexField,
        grad: VectorField3D,
        weight: ScalarField,
        displacement: VectorArray,
        props: ScalarArray,
        old_strain: ScalarField,
        old_stress: ScalarField,
        old_state: Any,
        old_work: ScalarField,
        strain: ScalarField,
        stress: ScalarField,
        state: Any,
        work: ScalarField,
        packed: ScalarField,
        force: VectorArray,
        bad: IndexArray,
    ) -> None:
        # Warp chooses the tid tuple length from the 2-D launch at runtime.
        e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
        if not integrate(
            e,
            q,
            cells,
            grad,
            weight,
            displacement,
            props,
            old_strain,
            old_stress,
            old_state,
            old_work,
            strain,
            stress,
            state,
            work,
            packed,
            force,
        ):
            wp.atomic_max(bad, 0, 1)

    return evaluate


@lru_cache(maxsize=32)
def _plastic_kernel(
    law: str,
    point_function: wp.Function | None,
    pass_props: bool,
    *,
    substep: bool = False,
) -> wp.Kernel:
    """Specialize one strain, history and internal force kernel per plastic law."""
    chaboche = law == "EPCHA"
    chaboche_update = chaboche_law.substepped_point if substep else epcha_point
    update: Any = point_function if point_function is not None else epicp_3d_point
    compile_point = wp.func(module="unique")

    @compile_point
    def trial(  # ruff: ignore[missing-return-annotation-for-private-function]  # Warp infers tuples of device values.
        current: VoigtVector,
        previous: VoigtVector,
        initial: VoigtVector,
        old_state: ScalarField,
        state: ScalarField,
        point: int,
        props: ScalarArray,
        old_work: ScalarField,
        work: ScalarField,
        strain: ScalarField,
    ):
        if wp.static(chaboche):
            ok, stress, tangent, energy = chaboche_update(
                props,
                previous,
                current - previous,
                initial,
                old_state,
                state,
                point,
                0,
            )
            if ok == 0:
                return False, stress, tangent
        else:
            plastic = load_voigt(old_state, 2, point)
            if wp.static(pass_props):
                stress, eqp, history, tangent, total, elastic, stored, loss = update(
                    current,
                    previous,
                    initial,
                    old_state[1, point],
                    plastic,
                    props,
                )
            else:
                bulk = props[0] / (
                    Float64(3.0) * (Float64(1.0) - Float64(2.0) * props[1])
                )
                shear = props[0] / (Float64(2.0) * (Float64(1.0) + props[1]))
                stress, eqp, history, tangent, total, elastic, stored, loss = update(
                    current,
                    previous,
                    initial,
                    old_state[1, point],
                    plastic,
                    bulk,
                    shear,
                    props[_EPICP_STRENGTH_IDX],
                    props[_EPICP_HARDENING_IDX],
                    props[_EPICP_EXPONENT_IDX] == Float64(_ROOT_HARDENING_EXPONENT),
                )
            energy = WorkVector(total, elastic, stored, loss)
            if not wp.isfinite(eqp):
                return False, stress, tangent
            state[0, point] = old_state[0, point]
            state[1, point] = eqp
            for i in range(6):
                if not wp.isfinite(history[i]):
                    return False, stress, tangent
                state[2 + i, point] = history[i]
        for i in range(6):
            if not (wp.isfinite(current[i]) and wp.isfinite(stress[i])):
                return False, stress, tangent
            strain[i, point] = current[i]
        for i in range(4):
            if not wp.isfinite(energy[i]):
                return False, stress, tangent
            work[i, point] = old_work[i, point] + energy[i]
        return True, stress, tangent

    integrate = compile_point(
        plastic_quadrature(
            Float64,
            VoigtVector,
            trial,
            scatter_force,
            wp.isfinite,
        )
    )
    return solid_kernel(integrate)


@lru_cache(maxsize=1)
def _eliso_kernel() -> wp.Kernel:
    """Compile the linear elastic solid kernel lazily on first use."""
    material_kernel = cast(
        "Callable[[Callable[..., None]], wp.Kernel]",
        wp.kernel(module="unique", enable_backward=False),
    )

    @material_kernel
    def _solid_eval_eliso(
        cells: IndexField,
        grad: VectorField3D,
        weight: ScalarField,
        displacement: VectorArray,
        bulk: Float64,
        shear: Float64,
        old_strain: ScalarField,
        old_stress: ScalarField,
        old_work: ScalarField,
        trial_strain: ScalarField,
        trial_stress: ScalarField,
        trial_work: ScalarField,
        internal_force: VectorArray,
    ) -> None:
        element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
        element_count = cells.shape[0]
        width = cells.shape[1]
        point = quadrature * element_count + element
        grad_u = Tensor3D()
        for local_node in range(width):
            grad_u += wp.outer(
                displacement[cells[element, local_node]],
                grad[element, quadrature, local_node],
            )
        strain = (grad_u + wp.transpose(grad_u)) * Float64(0.5)
        stress_tensor = isotropic_3d(strain, bulk, shear)
        strain_vector = VoigtVector(
            strain[0, 0],
            strain[1, 1],
            strain[2, 2],
            Float64(2.0) * strain[0, 1],
            Float64(2.0) * strain[0, 2],
            Float64(2.0) * strain[1, 2],
        )
        sn = VoigtVector(
            stress_tensor[0, 0],
            stress_tensor[1, 1],
            stress_tensor[2, 2],
            stress_tensor[0, 1],
            stress_tensor[0, 2],
            stress_tensor[1, 2],
        )
        work_increment = Float64(0.0)
        for k in range(6):
            trial_strain[k, point] = strain_vector[k]
            trial_stress[k, point] = sn[k]
            work_increment += (
                Float64(0.5)
                * (old_stress[k, point] + sn[k])
                * (strain_vector[k] - old_strain[k, point])
            )
        trial_work[0, point] = old_work[0, point] + work_increment
        trial_work[1, point] = old_work[1, point] + work_increment
        trial_work[2, point] = old_work[2, point]
        trial_work[3, point] = old_work[3, point]
        point_weight = weight[element, quadrature]
        for local_node in range(width):
            wp.atomic_add(
                internal_force,
                cells[element, local_node],
                (stress_tensor * grad[element, quadrature, local_node]) * point_weight,
            )

    return _solid_eval_eliso


@lru_cache(maxsize=1)
def _visco_kernel() -> wp.Kernel:
    """Compile the viscoelastic solid kernel lazily on first use."""
    material_kernel = cast(
        "Callable[[Callable[..., None]], wp.Kernel]",
        wp.kernel(module="unique", enable_backward=False),
    )

    @material_kernel
    def _solid_eval_visco(
        cells: IndexField,
        grad: VectorField3D,
        weight: ScalarField,
        displacement: VectorArray,
        mat: ScalarField,
        zener: int,
        dt: Float64,
        ev_old: TensorField,
        ev_new: TensorField,
        acc_old: ScalarField,
        acc_new: ScalarField,
        prev_strain_m: TensorArray,
        prev_stress_m: TensorArray,
        trial_strain_m: TensorArray,
        trial_stress_m: TensorArray,
        work_old: ScalarField,
        work_new: ScalarField,
        internal_force: VectorArray,
        write_trial: int,
    ) -> None:
        element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
        element_count = cells.shape[0]
        width = cells.shape[1]
        point = quadrature * element_count + element
        grad_u = Tensor3D()
        for local_node in range(width):
            grad_u += wp.outer(
                displacement[cells[element, local_node]],
                grad[element, quadrature, local_node],
            )
        strain = (grad_u + wp.transpose(grad_u)) * Float64(0.5)
        stress_tensor = visco_point_update(
            point,
            0,
            strain,
            mat,
            zener,
            dt,
            ev_old,
            ev_new,
            acc_old,
            acc_new,
            prev_strain_m,
            prev_stress_m,
            work_old,
            work_new,
            write_trial,
        )
        if write_trial != 0:
            trial_strain_m[point] = strain
            trial_stress_m[point] = stress_tensor
        point_weight = weight[element, quadrature]
        for local_node in range(width):
            wp.atomic_add(
                internal_force,
                cells[element, local_node],
                (stress_tensor * grad[element, quadrature, local_node]) * point_weight,
            )

    return _solid_eval_visco


@kernel
def _solid_residual(
    ext_force: VectorArray,
    internal_force: VectorArray,
    free: VectorArray,
    u_trial: VectorArray,
    rhs: VectorArray,
    res_buckets: ScalarArray,
    fint_buckets: ScalarArray,
    bad: IndexArray,
) -> None:
    r"""Accumulate squared norms of free residual and full internal force.

    The Newton right-hand side is :math:`r=P(f_\mathrm{ext}-f_\mathrm{int})`.
    The diagonal mask :math:`P` zeros the prescribed components. The internal
    force norm still includes reactions.
    """
    node = int(wp.tid())  # ty: ignore[invalid-argument-type]
    displacement = u_trial[node]
    internal_force_node = internal_force[node]
    if not (
        wp.isfinite(displacement[0])
        and wp.isfinite(displacement[1])
        and wp.isfinite(displacement[2])
        and wp.isfinite(internal_force_node[0])
        and wp.isfinite(internal_force_node[1])
        and wp.isfinite(internal_force_node[2])
    ):
        wp.atomic_max(bad, 0, 1)
    free_mask = free[node]
    external_force = ext_force[node]
    rx = free_mask[0] * (external_force[0] - internal_force_node[0])
    ry = free_mask[1] * (external_force[1] - internal_force_node[1])
    rz = free_mask[2] * (external_force[2] - internal_force_node[2])
    rhs[node] = Vector3D(rx, ry, rz)
    bucket = node & (_BUCKETS - 1)
    wp.atomic_add(res_buckets, bucket, rx * rx + ry * ry + rz * rz)
    wp.atomic_add(
        fint_buckets,
        bucket,
        internal_force_node[0] * internal_force_node[0]
        + internal_force_node[1] * internal_force_node[1]
        + internal_force_node[2] * internal_force_node[2],
    )


@kernel
def _solid_add_du(
    displacement: VectorArray, correction: VectorArray, free: VectorArray
) -> None:
    node = int(wp.tid())  # ty: ignore[invalid-argument-type]
    free_mask = free[node]
    increment = correction[node]
    current = displacement[node]
    displacement[node] = Vector3D(
        current[0] + free_mask[0] * increment[0],
        current[1] + free_mask[1] * increment[1],
        current[2] + free_mask[2] * increment[2],
    )


@kernel
def _solid_set_trial_u(
    base_displacement: VectorArray,
    correction: VectorArray,
    free: VectorArray,
    alpha: Float64,
    trial_displacement: VectorArray,
) -> None:
    node = int(wp.tid())  # ty: ignore[invalid-argument-type]
    free_mask = free[node]
    increment = correction[node]
    base = base_displacement[node]
    trial_displacement[node] = Vector3D(
        base[0] + alpha * free_mask[0] * increment[0],
        base[1] + alpha * free_mask[1] * increment[1],
        base[2] + alpha * free_mask[2] * increment[2],
    )


@kernel
def _solid_dot_free(
    vec_a: VectorArray,
    vec_b: VectorArray,
    free: VectorArray,
    buckets: ScalarArray,
) -> None:
    node = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fm = free[node]
    a = vec_a[node]
    b = vec_b[node]
    val = fm[0] * a[0] * b[0] + fm[1] * a[1] * b[1] + fm[2] * a[2] * b[2]
    wp.atomic_add(buckets, node & (_BUCKETS - 1), val)


@kernel
def _solid_apply_bc_delta(
    previous_displacement: VectorArray,
    u_bc: VectorArray,
    free: VectorArray,
    u_trial: VectorArray,
    boundary_increment: VectorArray,
) -> None:
    node = int(wp.tid())  # ty: ignore[invalid-argument-type]
    free_mask = free[node]
    previous = previous_displacement[node]
    prescribed = u_bc[node]
    ut0 = previous[0] if free_mask[0] != Float64(0.0) else prescribed[0]
    ut1 = previous[1] if free_mask[1] != Float64(0.0) else prescribed[1]
    ut2 = previous[2] if free_mask[2] != Float64(0.0) else prescribed[2]
    u_trial[node] = Vector3D(ut0, ut1, ut2)
    boundary_increment[node] = Vector3D(
        ut0 - previous[0], ut1 - previous[1], ut2 - previous[2]
    )


@kernel
def _solid_finish_sum(buckets: ScalarArray, out: ScalarArray) -> None:
    total = Float64(0.0)
    for k in range(_BUCKETS):
        total += buckets[k]
    out[0] = total


@kernel
def _solid_grad_hybrid(
    cells: IndexField,
    grad: VectorField3D,
    displacement: VectorArray,
    out_grad: ScalarField3D,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    point = quadrature * element_count + element
    grad_u = Tensor3D()
    for local_node in range(width):
        grad_u += wp.outer(
            displacement[cells[element, local_node]],
            grad[element, quadrature, local_node],
        )
    for i in range(3):
        for j in range(3):
            out_grad[i, j, point] = grad_u[i, j]


@kernel
def _solid_vec_hybrid(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    stress6: ScalarField,
    internal_force: VectorArray,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    point = quadrature * element_count + element
    stress_tensor = Tensor3D(
        stress6[0, point],
        stress6[3, point],
        stress6[4, point],
        stress6[3, point],
        stress6[1, point],
        stress6[5, point],
        stress6[4, point],
        stress6[5, point],
        stress6[2, point],
    )
    point_weight = weight[element, quadrature]
    for local_node in range(width):
        wp.atomic_add(
            internal_force,
            cells[element, local_node],
            (stress_tensor * grad[element, quadrature, local_node]) * point_weight,
        )


@kernel
def _solid_tang6_to_81(voigt_tangent: ScalarField3D, full_tangent: ScalarField) -> None:
    point = int(wp.tid())  # ty: ignore[invalid-argument-type]
    for i in range(9):
        voigt_row = _voigt_idx(i // 3, i % 3)
        for j in range(9):
            voigt_column = _voigt_idx(j // 3, j % 3)
            full_tangent[point, 9 * i + j] = voigt_tangent[
                voigt_row, voigt_column, point
            ]


def _solid_geometry(
    nodes: np.ndarray, elements: np.ndarray, elm_type: str, *, combine: bool = False
) -> tuple[IndexField, VectorField3D, ScalarField, IndexArray]:
    """Apply Fedoo's quadrature on the device for ordinary and periodic solids."""
    if elm_type not in {"hex8", "hex20", "tet4", "tet10"}:
        msg = f"Unsupported 3D element type {elm_type!r}"
        raise ValueError(msg)
    ref_d, ref_w = reference_rule(elm_type)
    if combine:
        # Identical gradients and histories give identical point updates.
        # Sum the original weights so force and stiffness integrate the full cell.
        if not np.all(ref_d == ref_d[:1]):
            msg = "Cannot combine distinct element gradients"
            raise ValueError(msg)
        ref_d = ref_d[:1]
        ref_w = np.array([ref_w.sum()])
    n_elem, width = elements.shape
    nq = len(ref_w)
    if ref_d.shape != (nq, 3, width) or nodes.shape[1:] != (3,):
        msg = "Incompatible solid connectivity or coordinates"
        raise ValueError(msg)
    cells = wp.array(np.ascontiguousarray(elements, dtype=np.int32), dtype=wp.int32)
    xyz = wp.array(np.ascontiguousarray(nodes, dtype=np.float64), dtype=Vector3D)
    grad = wp.empty((n_elem, nq, width), dtype=Vector3D)
    weight = wp.empty((n_elem, nq), dtype=Float64)
    bad = wp.zeros(1, dtype=wp.int32)
    wp.launch(
        _solid_geom,
        (n_elem, nq),
        inputs=[
            cells,
            xyz,
            wp.array(ref_d, dtype=Float64),
            wp.array(ref_w, dtype=Float64),
            grad,
            weight,
            bad,
        ],
    )
    if int(bad.numpy()[0]):
        msg = "invalid 3D element orientation (detJ <= 0)"
        raise ValueError(msg)
    return cells, grad, weight, bad


def _mat3_to_voigt(tensor: np.ndarray, *, strain: bool = False) -> np.ndarray:
    out = tensor[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].T.copy()
    if strain:
        out[3:] *= 2.0
    return out


class WarpSolidEngine:
    """Solve elastic, plastic and viscoelastic 3D solids on Warp."""

    def __init__(
        self,
        nodes: np.ndarray,
        elements: np.ndarray,
        elm_type: str,
        law_name: str,
        props: np.ndarray | None,
        *,
        device: str = "cuda:0",
        epicp_point: wp.Function | None = None,
        epicp_pass_props: bool = False,
        mixed_precision: bool = False,
    ) -> None:
        if props is None and law_name != "HYBRID":
            msg = f"{law_name} requires material properties"
            raise ValueError(msg)
        self.device = device
        self.force_scale = lambda norm: max(norm, 1.0)
        self.elm_type = elm_type
        self.law_name = law_name
        self.epicp_point = epicp_point
        self.epicp_pass_props = epicp_pass_props
        self.n_nodes = len(nodes)
        self.grid_side = (
            grid_side(nodes)
            if elm_type == "hex8" and wp.get_device(device).is_cuda
            else 0
        )
        self.grid_pre: Any = None
        colors = (
            structured_hex8_colors(self.grid_side, elements)
            if mixed_precision and self.grid_side > 0 and law_name != "HYBRID"
            else None
        )
        if mixed_precision and (
            law_name == "HYBRID" or not wp.get_device(device).is_cuda
        ):
            msg = "Mixed precision requires a resident CUDA solid solver"
            raise ValueError(msg)
        self.stencil: StructuredSolidCG | None = (
            StructuredSolidCG(self.grid_side, colors, device=device)
            if colors is not None
            else None
        )
        self.mixed_precision = mixed_precision
        self.aggregation: tuple[np.ndarray, float] | None = None
        self.sparse_cg = (
            SparseSolidCG(self.n_nodes, device)
            if mixed_precision and colors is None
            else None
        )
        self.n_elem, self.width = elements.shape
        self.props = (
            np.empty(0, dtype=np.float64)
            if props is None
            else np.ascontiguousarray(props, dtype=np.float64).ravel()
        )
        self.has_trial = False
        self._last_force_scale = 1.0
        self._cached_iso_key: tuple[Any, ...] | None = None
        self._cached_bsr: Any = None
        self._cached_pre: Any = None
        self._visco_mat_host: np.ndarray | None = None

        combine = elm_type == "tet4" and law_name == "EPICP" and epicp_point is None
        self._copies = len(reference_rule(elm_type)[1]) if combine else 1
        with wp.ScopedDevice(device):
            self.cells, self.grad, self.weight, self.bad = _solid_geometry(
                nodes, elements, elm_type, combine=combine
            )
            self.nq = self.weight.shape[1]
            self.n_gp = self.n_elem * self.nq
            if self.stencil is not None:
                # All elements on a uniform Cartesian cube share one reference cell
                # when every element uses the same local node ordering.
                rel = elements - elements[:, :1]
                if np.all(rel == rel[:1]):
                    self.stencil.set_uniform_geometry(
                        self.grad[0].numpy(), self.weight[0].numpy()
                    )

            self.u = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.trial_u = wp.zeros(self.n_nodes, dtype=Vector3D)
            self._u_prev = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.u_bc = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.du_bc = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.free = wp.ones(self.n_nodes, dtype=Vector3D)
            self.ext_force = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.fint = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.trial_fint = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.rhs = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.du = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.res_buckets = wp.zeros(_BUCKETS, dtype=Float64)
            self.fint_buckets = wp.zeros(_BUCKETS, dtype=Float64)
            self.res_sq = wp.zeros(1, dtype=Float64)
            self.fint_sq = wp.zeros(1, dtype=Float64)

            if self.stencil is None or law_name == "HYBRID":
                size = self.n_elem * self.width * self.width
                self.rows: Any = wp.empty(size, dtype=wp.int32)
                self.cols: Any = wp.empty(size, dtype=wp.int32)
                self.blocks: Any = wp.empty(size, dtype=Tensor3D)
            else:
                self.rows = None
                self.cols = None
                self.blocks = None

            self.old_strain = wp.zeros((6, self.n_gp), dtype=Float64)
            self.trial_strain = wp.zeros((6, self.n_gp), dtype=Float64)
            self.old_stress = wp.zeros((6, self.n_gp), dtype=Float64)
            self.trial_stress = wp.zeros((6, self.n_gp), dtype=Float64)
            self.old_work = wp.zeros((4, self.n_gp), dtype=Float64)
            self.trial_work = wp.zeros((4, self.n_gp), dtype=Float64)

            self.tang81: Any = None
            self.tang21: Any = None
            self._accepted_tangent: Any = None
            self.old_state: Any = None
            self.trial_state: Any = None
            self.old_f: Any = None
            self.trial_f: Any = None
            self.d_props: Any = None
            self.ev_old: Any = None
            self.ev_new: Any = None
            self.acc_old: Any = None
            self.acc_new: Any = None
            self.prev_strain_m: Any = None
            self.prev_stress_m: Any = None
            self.trial_strain_m: Any = None
            self.trial_stress_m: Any = None
            self.visco_mat_dev: Any = None
            self._nb = 0
            self._mask_key: bytes | None = None

            if law_name == "NEOHC":
                self.d_props = wp.array(self.props, dtype=Float64)
                eye = np.broadcast_to(
                    np.eye(3, dtype=np.float64), (self.n_gp, 3, 3)
                ).copy()
                self.old_f = wp.array(eye, dtype=Tensor3D)
                self.trial_f = wp.array(eye, dtype=Tensor3D)
                self.tang81 = wp.empty((self.n_gp, 81), dtype=Float64)
            elif law_name in {"EPCHA", "EPICP"}:
                self.d_props = wp.array(self.props, dtype=Float64)
                self.old_state = wp.zeros(
                    (33 if law_name == "EPCHA" else 8, self.n_gp), dtype=Float64
                )
                self.trial_state = wp.zeros_like(self.old_state)
                self.tang21 = wp.empty((self.n_gp, 21), dtype=Float64)
            elif law_name in {"ZENER_closed", "PRONK_closed"}:
                mat, _ = visco_coefficients(law_name, 1.0, self.props)
                self._visco_mat_host = mat
                self._nb = len(mat) - 1
                self.visco_mat_dev = wp.array(mat, dtype=Float64)
                self.ev_old = wp.zeros((self.n_gp, self._nb), dtype=Tensor3D)
                self.ev_new = wp.zeros((self.n_gp, self._nb), dtype=Tensor3D)
                self.acc_old = wp.zeros((self.n_gp, self._nb), dtype=Float64)
                self.acc_new = wp.zeros((self.n_gp, self._nb), dtype=Float64)
                self.prev_strain_m = wp.zeros(self.n_gp, dtype=Tensor3D)
                self.prev_stress_m = wp.zeros(self.n_gp, dtype=Tensor3D)
                self.trial_strain_m = wp.zeros(self.n_gp, dtype=Tensor3D)
                self.trial_stress_m = wp.zeros(self.n_gp, dtype=Tensor3D)
            elif law_name == "HYBRID":
                self.tang81 = wp.empty((self.n_gp, 81), dtype=Float64)
                self._hybrid_grad_out = wp.empty((3, 3, self.n_gp), dtype=Float64)
                self._hybrid_s6 = wp.empty((6, self.n_gp), dtype=Float64)
                self._hybrid_t6 = wp.empty((6, 6, self.n_gp), dtype=Float64)

    def _set_free_mask(self, fixed_dof_flat: np.ndarray) -> bytes:
        # Fedoo DOF layout: [Ux(0..N-1), Uy(0..N-1), Uz(0..N-1)] -> (N, 3)
        free3 = (~fixed_dof_flat.reshape(3, self.n_nodes).T).astype(np.float64)
        key = free3.tobytes()
        if key != self._mask_key:
            if self.aggregation is not None:
                points, width = self.aggregation
                # Exclude partially constrained nodes from the coarse space too.
                fixed = np.flatnonzero(~free3.all(axis=1))
                self.sparse_cg = AggregationCG(points, fixed, width, self.device)
            self.free.assign(np.ascontiguousarray(free3))
            self._mask_key = key
            if self.stencil is not None:
                self.stencil.set_free_mask(free3)
                self.grid_pre = self.stencil
            elif self.grid_side and self.sparse_cg is None:
                self.grid_pre = solid_bpx(self.grid_side, self.free, free3)
            self._cached_iso_key = None
        return key

    def _linear_solve(
        self,
        stiffness_matrix: Any,
        linear_preconditioner: Any,
        rhs: wp.array[Any],
        *,
        tol: float = 1e-11,
        atol: float = 0.0,
    ) -> None:
        self.du.zero_()
        result = cg(
            stiffness_matrix,
            rhs,
            self.du,
            M=linear_preconditioner,
            tol=tol,
            atol=atol,
            maxiter=max(1000, 4 * self.n_nodes),
            check_every=10,
        )
        if not isinstance(result, tuple):
            msg = "expected synchronous Warp CG result"
            raise TypeError(msg)
        iteration, residual_error, target = cast("tuple[int, float, float]", result)
        if not np.isfinite(residual_error) or residual_error > max(target, 1e-8):
            msg = (
                f"3D Warp CG failed after {iteration} iterations, "
                f"{residual_error} > {target}"
            )
            raise RuntimeError(msg)

    def _dot_free(self, vec_a: wp.array[Any], vec_b: wp.array[Any]) -> float:
        self.res_buckets.zero_()
        wp.launch(
            _solid_dot_free,
            self.n_nodes,
            inputs=[vec_a, vec_b, self.free, self.res_buckets],
        )
        wp.launch(_solid_finish_sum, 1, inputs=[self.res_buckets, self.res_sq])
        return float(self.res_sq.numpy()[0])

    def _eval_nonlinear(self, u_arr: wp.array[Any]) -> bool:
        self.trial_fint.zero_()
        self.bad.zero_()
        finite_strain = self.law_name == "NEOHC"
        if finite_strain:
            evaluate = _neohc_kernel()
        elif self.law_name in {"EPCHA", "EPICP"}:
            evaluate = _plastic_kernel(
                self.law_name,
                self.epicp_point,
                self.epicp_pass_props,
                substep=self.law_name == "EPCHA"
                and len(self.props) == _SUBSTEPPED_EPCHA_SIZE,
            )
        else:
            raise ValueError(self.law_name)
        wp.launch(
            evaluate,
            (self.n_elem, self.nq),
            inputs=[
                self.cells,
                self.grad,
                self.weight,
                u_arr,
                self.d_props,
                self.old_strain,
                self.old_stress,
                self.old_f if finite_strain else self.old_state,
                self.old_work,
                self.trial_strain,
                self.trial_stress,
                self.trial_f if finite_strain else self.trial_state,
                self.trial_work,
                self.tang81 if finite_strain else self.tang21,
                self.trial_fint,
                self.bad,
            ],
        )
        return int(self.bad.numpy()[0]) == 0

    def _compute_residual(self) -> tuple[bool, float]:
        self.res_buckets.zero_()
        self.fint_buckets.zero_()
        wp.launch(
            _solid_residual,
            self.n_nodes,
            inputs=[
                self.ext_force,
                self.trial_fint,
                self.free,
                self.trial_u,
                self.rhs,
                self.res_buckets,
                self.fint_buckets,
                self.bad,
            ],
        )
        wp.launch(_solid_finish_sum, 1, inputs=[self.res_buckets, self.res_sq])
        wp.launch(_solid_finish_sum, 1, inputs=[self.fint_buckets, self.fint_sq])
        if int(self.bad.numpy()[0]):
            return False, float("inf")
        error, scale = force_error(
            float(self.res_sq.numpy()[0]),
            float(self.fint_sq.numpy()[0]),
            self.force_scale,
        )
        if math.isfinite(scale):
            self._last_force_scale = scale
        return math.isfinite(error), error

    def solve_epicp_adjoint(self, tangent: wp.array[Any]) -> None:
        """Solve a saved symmetric Tet4 J2 tangent from rhs into du in FP64."""
        if self.elm_type != "tet4" or self.law_name != "EPICP":
            msg = "The symmetric adjoint requires Tet4 EPICP"
            raise ValueError(msg)
        self.solve_adjoint_correction(tangent)

    def solve_adjoint_correction(self, tangent: wp.array[Any]) -> None:
        """Apply the FP64 Tet4 Newton inverse, a preconditioner for EPCHA."""
        if self.elm_type != "tet4" or self.law_name not in {"EPICP", "EPCHA", "NEOHC"}:
            raise ValueError(self.law_name)
        with wp.ScopedDevice(self.device):
            self._assemble_and_solve_tangent(
                tangent,
                is_sym21=self.law_name != "NEOHC",
                rtol=1e-11,
                abs_tol=0.0,
                full_precision=True,
            )

    def _assemble_and_solve_tangent(
        self,
        tangent: wp.array[Any],
        *,
        is_sym21: bool,
        rtol: float,
        abs_tol: float,
        full_precision: bool = False,
    ) -> None:
        if self.stencil is not None:
            self._cached_iso_key = None
            if is_sym21:
                self.stencil.assemble_sym21(self.cells, self.grad, self.weight, tangent)
            else:
                self.stencil.assemble_gen81(self.cells, self.grad, self.weight, tangent)
            self._solve_mixed(self.stencil, rtol, abs_tol)
            return

        if is_sym21:
            wp.launch(
                _solid_assemble_sym21,
                (self.n_elem, self.width, self.width),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    self.free,
                    tangent,
                    self.rows,
                    self.cols,
                    self.blocks,
                ],
            )
        else:
            wp.launch(
                _solid_assemble_general,
                (self.n_elem, self.width, self.width),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    self.free,
                    tangent,
                    self.rows,
                    self.cols,
                    self.blocks,
                ],
            )
        if self.sparse_cg is not None and not full_precision:
            self._cached_iso_key = None
            self.sparse_cg.assemble(self.rows, self.cols, self.blocks)
            self._solve_mixed(self.sparse_cg, rtol, abs_tol)
            return
        stiffness = bsr_from_triplets(
            self.n_nodes, self.n_nodes, self.rows, self.cols, self.blocks
        )
        preconditioner_op = self.grid_pre or preconditioner(stiffness, "diag")
        self._linear_solve(
            stiffness, preconditioner_op, self.rhs, tol=rtol, atol=abs_tol
        )

    def _solve_mixed(
        self, solver: StructuredSolidCG | SparseSolidCG, rtol: float, abs_tol: float
    ) -> None:
        iterations, error = solver.solve(
            self.rhs,
            self.free,
            self.du,
            rtol=rtol,
            abs_tol=abs_tol,
            maxiter=max(1000, 4 * self.n_nodes),
        )
        if not math.isfinite(error):
            msg = f"3D Warp mixed CG failed after {iterations} iterations ({error})"
            raise RuntimeError(msg)

    def _solve_isotropic(
        self,
        mask_key: bytes,
        bulk: float,
        shear: float,
        *,
        rtol: float = 1e-11,
        abs_tol: float = 0.0,
    ) -> None:
        key = (mask_key, round(bulk, 12), round(shear, 12))
        if self.stencil is not None:
            if self._cached_iso_key != key:
                self.stencil.assemble_isotropic(
                    self.cells, self.grad, self.weight, bulk, shear
                )
                self._cached_iso_key = key
            self._solve_mixed(self.stencil, rtol, abs_tol)
            return
        if self.sparse_cg is not None:
            if self._cached_iso_key != key:
                self._assemble_iso_blocks(bulk, shear)
                self.sparse_cg.assemble(self.rows, self.cols, self.blocks)
                self._cached_iso_key = key
            self._solve_mixed(self.sparse_cg, rtol, abs_tol)
            return
        stiffness, preconditioner_op = self._get_iso_bsr(mask_key, bulk, shear)
        self._linear_solve(
            stiffness, preconditioner_op, self.rhs, tol=rtol, atol=abs_tol
        )

    def _evaluate(self, step: float) -> tuple[bool, float, float]:
        wp.launch(
            _solid_set_trial_u,
            self.n_nodes,
            inputs=[self._u_prev, self.du, self.free, Float64(step), self.trial_u],
        )
        if not self._eval_nonlinear(self.trial_u):
            return False, math.inf, math.inf
        valid, error = self._compute_residual()
        return valid, error, self._last_force_scale

    def _assemble_iso_blocks(self, bulk: float, shear: float) -> None:
        wp.launch(
            _solid_assemble_isotropic,
            (self.n_elem, self.width, self.width),
            inputs=[
                self.cells,
                self.grad,
                self.weight,
                self.free,
                Float64(bulk),
                Float64(shear),
                self.rows,
                self.cols,
                self.blocks,
            ],
        )

    def _get_iso_bsr(
        self, mask_key: bytes, bulk: float, shear: float
    ) -> tuple[Any, Any]:
        key = (mask_key, round(bulk, 12), round(shear, 12))
        if self._cached_iso_key != key:
            self._assemble_iso_blocks(bulk, shear)
            self._cached_bsr = bsr_from_triplets(
                self.n_nodes, self.n_nodes, self.rows, self.cols, self.blocks
            )
            self._cached_pre = self.grid_pre or preconditioner(self._cached_bsr, "diag")
            self._cached_iso_key = key
        return self._cached_bsr, self._cached_pre

    def _advance_linear(
        self, mask_key: bytes, dt: float, tol_nr: float
    ) -> tuple[bool, int, float]:
        if self.law_name == "ELISO":
            bulk = float(self.props[0] / (3.0 * (1.0 - 2.0 * self.props[1])))
            shear = float(self.props[0] / (2.0 * (1.0 + self.props[1])))
        else:
            _, (bulk_val, shear_val) = visco_coefficients(self.law_name, dt, self.props)
            bulk, shear = float(bulk_val), float(shear_val)
        wp.launch(
            _solid_apply_bc_delta,
            self.n_nodes,
            inputs=[self.u, self.u_bc, self.free, self.trial_u, self.du_bc],
        )

        def eval_linear(write_trial: int) -> tuple[bool, float]:
            self.trial_fint.zero_()
            if self.law_name == "ELISO":
                wp.launch(
                    _eliso_kernel(),
                    (self.n_elem, self.nq),
                    inputs=[
                        self.cells,
                        self.grad,
                        self.weight,
                        self.trial_u,
                        Float64(bulk),
                        Float64(shear),
                        self.old_strain,
                        self.old_stress,
                        self.old_work,
                        self.trial_strain,
                        self.trial_stress,
                        self.trial_work,
                        self.trial_fint,
                    ],
                )
            else:
                z = 1 if self.law_name == "ZENER_closed" else 0
                wp.launch(
                    _visco_kernel(),
                    (self.n_elem, self.nq),
                    inputs=[
                        self.cells,
                        self.grad,
                        self.weight,
                        self.trial_u,
                        self.visco_mat_dev,
                        z,
                        Float64(dt),
                        self.ev_old,
                        self.ev_new,
                        self.acc_old,
                        self.acc_new,
                        self.prev_strain_m,
                        self.prev_stress_m,
                        self.trial_strain_m,
                        self.trial_stress_m,
                        self.old_work,
                        self.trial_work,
                        self.trial_fint,
                        write_trial,
                    ],
                )
            self.bad.zero_()
            return self._compute_residual()

        ok, residual_error = eval_linear(0)
        if not ok:
            return False, 0, float("inf")
        n_iter = 0
        if residual_error > tol_nr:
            if self.mixed_precision:
                for _ in range(3):
                    self._solve_isotropic(
                        mask_key,
                        bulk,
                        shear,
                        rtol=1e-5,
                        abs_tol=0.01 * tol_nr * self._last_force_scale,
                    )
                    wp.launch(
                        _solid_add_du,
                        self.n_nodes,
                        inputs=[self.trial_u, self.du, self.free],
                    )
                    n_iter = 1
                    ok, residual_error = eval_linear(0)
                    if not ok or residual_error <= tol_nr:
                        break
            else:
                self._solve_isotropic(mask_key, bulk, shear, rtol=1e-11)
                wp.launch(
                    _solid_add_du,
                    self.n_nodes,
                    inputs=[self.trial_u, self.du, self.free],
                )
                n_iter = 1
        ok, residual_error = eval_linear(1)
        self.has_trial = ok and residual_error <= tol_nr
        return self.has_trial, n_iter, residual_error

    def advance(
        self,
        *,
        fixed_dof: np.ndarray,
        u_bc_flat: np.ndarray,
        ext_force_flat: np.ndarray,
        dt: float,
        tol_nr: float,
        max_subiter: int,
        elastic_initial_guess: bool = False,
    ) -> tuple[bool, int, float]:
        """Run Newton corrections without committing the trial history."""
        with wp.ScopedDevice(self.device):
            mask_key = self._set_free_mask(fixed_dof)
            self.u_bc.assign(
                np.ascontiguousarray(
                    u_bc_flat.reshape(3, self.n_nodes).T, dtype=np.float64
                )
            )
            self.ext_force.assign(
                np.ascontiguousarray(
                    ext_force_flat.reshape(3, self.n_nodes).T, dtype=np.float64
                )
            )

            # Fast linear single-solve path for ELISO, ZENER_closed and PRONK_closed
            if self.law_name in {"ELISO", "ZENER_closed", "PRONK_closed"}:
                return self._advance_linear(mask_key, dt, tol_nr)

            # Nonlinear 3D Newton (NEOHC, EPCHA, EPICP) with tangent BC predictor
            self.has_trial = False
            wp.launch(
                _solid_apply_bc_delta,
                self.n_nodes,
                inputs=[self.u, self.u_bc, self.free, self.trial_u, self.du_bc],
            )
            wp.copy(self._u_prev, self.trial_u)
            is_sym21 = self.tang21 is not None
            predictor_tol = 5e-4 if self.mixed_precision else 1e-11
            # Fedoo can request the elastic predictor, notably at reversal.
            # The subsequent Newton iterations still use the plastic tangent.
            if elastic_initial_guess and self.law_name in {"EPICP", "EPCHA"}:
                young, poisson_ratio = self.props[:2]
                bulk = float(young / (3.0 * (1.0 - 2.0 * poisson_ratio)))
                shear = float(young / (2.0 * (1.0 + poisson_ratio)))
                wp.copy(self.trial_fint, self.fint)
                self.bad.zero_()
                self._compute_residual()
                wp.launch(
                    _solid_bc_rhs_iso,
                    (self.n_elem, self.nq),
                    inputs=[
                        self.cells,
                        self.grad,
                        self.weight,
                        self.free,
                        Float64(bulk),
                        Float64(shear),
                        self.du_bc,
                        self.rhs,
                    ],
                )
                self._solve_isotropic(mask_key, bulk, shear, rtol=predictor_tol)
            else:
                # At yield, a zero strain increment may pick the elastic branch.
                # Use the actual tangent and force from the last accepted J2 step.
                if self._accepted_tangent is None:
                    if not self._eval_nonlinear(self.u):
                        return False, 0, float("inf")
                    predictor_tangent = self.tang21 if is_sym21 else self.tang81
                else:
                    predictor_tangent = self._accepted_tangent
                    wp.copy(self.trial_fint, self.fint)
                self.bad.zero_()
                self._compute_residual()
                wp.launch(
                    _solid_bc_rhs_sym21 if is_sym21 else _solid_bc_rhs,
                    (self.n_elem, self.nq),
                    inputs=[
                        self.cells,
                        self.grad,
                        self.weight,
                        self.free,
                        predictor_tangent,
                        self.du_bc,
                        self.rhs,
                    ],
                )
                self._assemble_and_solve_tangent(
                    predictor_tangent,
                    is_sym21=is_sym21,
                    rtol=predictor_tol,
                    abs_tol=0.0,
                )

            tangent = self.tang21 if is_sym21 else self.tang81

            def correct(_index: int, error: float, scale: float) -> None:
                cg_rtol, cg_abs = 1e-11, 0.0
                if self.mixed_precision:
                    cg_rtol = min(5e-3, max(1e-5, 0.02 * error))
                    cg_abs = 0.01 * tol_nr * scale
                self._assemble_and_solve_tangent(
                    tangent,
                    is_sym21=is_sym21,
                    rtol=cg_rtol,
                    abs_tol=cg_abs,
                )
                wp.copy(self._u_prev, self.trial_u)

            self.has_trial, count, error = solve_equilibrium(
                None,
                correct,
                self._evaluate,
                limit=max_subiter,
                tolerance=tol_nr,
                work=lambda: self._dot_free(self.rhs, self.du),
            )
            return self.has_trial, count, error

    def commit(self) -> None:
        """Accept the current trial as the starting state for the next increment."""
        if not self.has_trial:
            return
        with wp.ScopedDevice(self.device):
            if self.law_name == "EPICP":
                # Keep the predictor intact across failed trials and retries.
                scratch = self._accepted_tangent
                if scratch is None:
                    scratch = wp.empty_like(self.tang21)
                self._accepted_tangent, self.tang21 = self.tang21, scratch
            wp.copy(self.u, self.trial_u)
            wp.copy(self.fint, self.trial_fint)
            wp.copy(self.old_work, self.trial_work)
            if self.law_name in {"ZENER_closed", "PRONK_closed"}:
                wp.copy(self.ev_old, self.ev_new)
                wp.copy(self.acc_old, self.acc_new)
                wp.copy(self.prev_strain_m, self.trial_strain_m)
                wp.copy(self.prev_stress_m, self.trial_stress_m)
            else:
                wp.copy(self.old_strain, self.trial_strain)
                wp.copy(self.old_stress, self.trial_stress)
                if self.old_f is not None:
                    wp.copy(self.old_f, self.trial_f)
                if self.old_state is not None:
                    wp.copy(self.old_state, self.trial_state)
        self.has_trial = False

    def rollback(self) -> None:
        """Discard the trial and retain the last converged state."""
        self.has_trial = False

    def download_u_flat(self) -> np.ndarray:
        """Return displacements grouped by component in Fedoo order."""
        src = self.trial_u if self.has_trial else self.u
        return np.ascontiguousarray(src.numpy().T.ravel())

    def download_fint_flat(self) -> np.ndarray:
        """Return internal forces grouped by component in Fedoo order."""
        src = self.trial_fint if self.has_trial else self.fint
        return np.ascontiguousarray(src.numpy().T.ravel())

    def _point_field(self, values: np.ndarray) -> np.ndarray:
        # Fedoo orders all elements of each integration point consecutively.
        return np.tile(values, self._copies) if self._copies > 1 else values

    def download_stress(self) -> np.ndarray:
        """Return the active stress field in Simcoon order."""
        if self.law_name in {"ZENER_closed", "PRONK_closed"}:
            src = self.trial_stress_m if self.has_trial else self.prev_stress_m
            return _mat3_to_voigt(src.numpy(), strain=False)
        return self._point_field(
            (self.trial_stress if self.has_trial else self.old_stress).numpy()
        )

    def download_strain(self) -> np.ndarray:
        """Return the active strain field in Simcoon order."""
        if self.law_name in {"ZENER_closed", "PRONK_closed"}:
            src = self.trial_strain_m if self.has_trial else self.prev_strain_m
            return _mat3_to_voigt(src.numpy(), strain=True)
        return self._point_field(
            (self.trial_strain if self.has_trial else self.old_strain).numpy()
        )

    def download_wm(self) -> np.ndarray:
        """Return the mechanical work history for each integration point."""
        src = self.trial_work if self.has_trial else self.old_work
        return self._point_field(src.numpy())

    def download_statev(self) -> np.ndarray:
        """Reconstruct the material history in Simcoon state variable order."""
        if self.law_name == "NEOHC":
            return np.zeros((1, self.n_gp), dtype=np.float64)
        if self.law_name == "ELISO":
            return np.zeros((1, self.n_gp), dtype=np.float64)
        if self.law_name in {"ZENER_closed", "PRONK_closed"}:
            if self._visco_mat_host is None:
                msg = "Viscoelastic coefficients are unavailable"
                raise RuntimeError(msg)
            z = self.law_name == "ZENER_closed"
            viscous_strain = (self.ev_new if self.has_trial else self.ev_old).numpy()
            acc = (self.acc_new if self.has_trial else self.acc_old).numpy()
            state = np.zeros(
                (8 if z else 7 + 7 * self._nb, self.n_gp), dtype=np.float64
            )
            for branch in range(self._nb):
                start = 1 if z else 7 + 7 * branch
                state[start] = acc[:, branch]
                state[start + 1 : start + 7] = _mat3_to_voigt(
                    viscous_strain[:, branch], strain=True
                )
                if not z:
                    ratio = (
                        self._visco_mat_host[branch + 1, :2]
                        / self._visco_mat_host[0, :2]
                    )
                    volumetric_strain = (
                        np.trace(viscous_strain[:, branch], axis1=1, axis2=2)[
                            :, None, None
                        ]
                        * np.eye(3)
                        / 3.0
                    )
                    state[1:7] += _mat3_to_voigt(
                        viscous_strain[:, branch] * ratio[1]
                        + volumetric_strain * (ratio[0] - ratio[1]),
                        strain=True,
                    )
            return state
        return self._point_field(
            (self.trial_state if self.has_trial else self.old_state).numpy()
        )

    def download_F(self) -> np.ndarray:  # ruff: ignore[non-lowercase-function-name]  # F is the public deformation-gradient field.
        """Return deformation gradients for the active finite-strain state."""
        if self.old_f is None:
            msg = "Deformation gradients require a finite-strain law"
            raise RuntimeError(msg)
        src = self.trial_f if self.has_trial else self.old_f
        return np.ascontiguousarray(np.transpose(src.numpy(), (1, 2, 0)))

    # 3D Hybrid prototyping helpers (any custom Python 3D law)
    def hybrid_grad(self, u_flat: np.ndarray) -> np.ndarray:
        """Evaluate gradients for a displacement vector supplied by Fedoo."""
        with wp.ScopedDevice(self.device):
            self.trial_u.assign(
                np.ascontiguousarray(
                    u_flat.reshape(3, self.n_nodes).T, dtype=np.float64
                )
            )
            wp.launch(
                _solid_grad_hybrid,
                (self.n_elem, self.nq),
                inputs=[self.cells, self.grad, self.trial_u, self._hybrid_grad_out],
            )
            return self._hybrid_grad_out.numpy()

    def hybrid_vector(self, stress6: np.ndarray) -> np.ndarray:
        """Integrate a host stress field into nodal internal forces."""
        with wp.ScopedDevice(self.device):
            self._hybrid_s6.assign(np.ascontiguousarray(stress6, dtype=np.float64))
            self.trial_fint.zero_()
            wp.launch(
                _solid_vec_hybrid,
                (self.n_elem, self.nq),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    self._hybrid_s6,
                    self.trial_fint,
                ],
            )
            return np.ascontiguousarray(self.trial_fint.numpy().T.ravel())

    def hybrid_solve(
        self,
        tang6: np.ndarray,
        fixed_dof: np.ndarray,
        rhs_flat: np.ndarray,
        rtol: float = 1e-10,
    ) -> np.ndarray:
        """Solve a linear correction using the supplied material tangent."""
        with wp.ScopedDevice(self.device):
            self._set_free_mask(fixed_dof)
            voigt_tangent = np.asarray(tang6, dtype=np.float64)
            if voigt_tangent.shape == (6, 6):
                voigt_tangent = np.broadcast_to(
                    voigt_tangent[:, :, None], (6, 6, self.n_gp)
                ).copy()
            elif voigt_tangent.strides[2] == 0:
                voigt_tangent = np.broadcast_to(
                    voigt_tangent[:, :, :1], (6, 6, self.n_gp)
                ).copy()
            self._hybrid_t6.assign(np.ascontiguousarray(voigt_tangent))
            wp.launch(
                _solid_tang6_to_81, self.n_gp, inputs=[self._hybrid_t6, self.tang81]
            )
            wp.launch(
                _solid_assemble_general,
                (self.n_elem, self.width, self.width),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    self.free,
                    self.tang81,
                    self.rows,
                    self.cols,
                    self.blocks,
                ],
            )
            stiffness = bsr_from_triplets(
                self.n_nodes, self.n_nodes, self.rows, self.cols, self.blocks
            )
            preconditioner_op = self.grid_pre or preconditioner(stiffness, "diag")
            self.rhs.assign(
                np.ascontiguousarray(
                    rhs_flat.reshape(3, self.n_nodes).T, dtype=np.float64
                )
            )
            self._linear_solve(stiffness, preconditioner_op, self.rhs, tol=rtol)
            return np.ascontiguousarray(self.du.numpy().T.ravel())
