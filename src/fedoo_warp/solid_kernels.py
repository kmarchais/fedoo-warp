"""Pure-Warp FP64 3D solid engine (hex8, hex20, tet4, tet10) for Fedoo + Simcoon."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp
from fedoo.lib_elements.hexahedron import Hex8, Hex20
from fedoo.lib_elements.tetrahedron import Tet4, Tet10
from simcoon_warp.chaboche import (
    _epcha_primal,  # ruff: ignore[import-private-name]  # Same point update as the Simcoon batch.
    epcha_consistent_tangent,
    epcha_work_increments,
)
from simcoon_warp.chaboche import vec6d as VoigtVector  # ruff: ignore[lowercase-imported-as-non-lowercase]  # Public alias in the original material package.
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

from ._convergence import force_error
from ._typing import kernel
from .solid_grid import grid_side, solid_bpx

_ROOT_HARDENING_EXPONENT = 0.5
Float64: Any = wp.float64
Vector3D: Any = wp.vec3d
Tensor3D: Any = wp.mat33d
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


@kernel
def _solid_eval_neohc(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    displacement: VectorArray,
    shear_modulus: Float64,
    bulk_modulus: Float64,
    old_f: TensorArray,
    old_strain: ScalarField,
    old_work: ScalarField,
    trial_f: TensorArray,
    trial_strain: ScalarField,
    trial_stress: ScalarField,
    trial_work: ScalarField,
    full_tangent: ScalarField,
    internal_force: VectorArray,
    failure_flag: IndexArray,
) -> None:
    r"""Assemble a total Lagrangian neo-Hookean trial.

    For :math:`F=I+\sum_a u_a\otimes\nabla_X N_a`, the force contribution
    at node :math:`a` is :math:`w\,P(F)\nabla_X N_a`. Here :math:`w` includes
    the reference volume and :math:`P` is the first Piola stress.
    """
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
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
        wp.atomic_max(failure_flag, 0, 1)
        return
    e_new = hencky_log_strain(def_grad)
    delta_strain = VoigtVector(
        e_new[0] - old_strain[0, point],
        e_new[1] - old_strain[1, point],
        e_new[2] - old_strain[2, point],
        e_new[3] - old_strain[3, point],
        e_new[4] - old_strain[4, point],
        e_new[5] - old_strain[5, point],
    )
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
    for i in range(3):
        for j in range(3):
            x = inverse_transpose[i, j]
            row9 = 3 * i + j
            for k in range(3):
                for tensor_column in range(3):
                    y = inverse_transpose[k, tensor_column]
                    col9 = 3 * k + tensor_column
                    val = (
                        (
                            scaled_shear
                            if (i == k and j == tensor_column)
                            else Float64(0.0)
                        )
                        - (Float64(2.0) * scaled_shear / Float64(3.0))
                        * (x * def_grad[k, tensor_column] + y * def_grad[i, j])
                        + c_bulk * x * y
                        - c_iso
                        * inverse_transpose[i, tensor_column]
                        * inverse_transpose[k, j]
                    )
                    full_tangent[point, 9 * row9 + col9] = val

    point_weight = weight[element, quadrature]
    for local_node in range(width):
        wp.atomic_add(
            internal_force,
            cells[element, local_node],
            (pk1 * grad[element, quadrature, local_node]) * point_weight,
        )


@kernel
def _solid_eval_epcha(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    displacement: VectorArray,
    props: ScalarArray,
    old_strain: ScalarField,
    old_stress: ScalarField,
    old_state: ScalarField,
    old_work: ScalarField,
    trial_strain: ScalarField,
    trial_stress: ScalarField,
    trial_state: ScalarField,
    trial_work: ScalarField,
    full_tangent: ScalarField,
    internal_force: VectorArray,
    failure_flag: IndexArray,
) -> None:
    r"""Assemble the small-strain Chaboche response at one Gauss point.

    The gradient ``grad_u`` and the strain for the material update are

    .. math::

        \nabla u=\sum_a u_a\otimes\nabla N_a, \quad
        \varepsilon=\tfrac12(\nabla u+\nabla u^\mathsf{T}).

    The six strain entries use engineering shear. The material receives
    :math:`\Delta\varepsilon=\varepsilon-\varepsilon_n` at fixed history.
    """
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
    strain_vector = VoigtVector(
        grad_u[0, 0],
        grad_u[1, 1],
        grad_u[2, 2],
        grad_u[0, 1] + grad_u[1, 0],
        grad_u[0, 2] + grad_u[2, 0],
        grad_u[1, 2] + grad_u[2, 1],
    )
    strain_old = VoigtVector(
        old_strain[0, point],
        old_strain[1, point],
        old_strain[2, point],
        old_strain[3, point],
        old_strain[4, point],
        old_strain[5, point],
    )
    delta_strain = strain_vector - strain_old
    stress_old = VoigtVector(
        old_stress[0, point],
        old_stress[1, point],
        old_stress[2, point],
        old_stress[3, point],
        old_stress[4, point],
        old_stress[5, point],
    )
    plastic_old = VoigtVector(
        old_state[2, point],
        old_state[3, point],
        old_state[4, point],
        old_state[5, point],
        old_state[6, point],
        old_state[7, point],
    )
    backstrain_1_old = VoigtVector(
        old_state[8, point],
        old_state[9, point],
        old_state[10, point],
        old_state[11, point],
        old_state[12, point],
        old_state[13, point],
    )
    backstrain_2_old = VoigtVector(
        old_state[14, point],
        old_state[15, point],
        old_state[16, point],
        old_state[17, point],
        old_state[18, point],
        old_state[19, point],
    )
    eqp_old = old_state[1, point]
    (
        ok,
        eqp,
        plastic_strain,
        backstrain_1,
        backstrain_2,
        stress_vector,
        delta_p,
        _den,
        _nv,
    ) = _epcha_primal(
        props[0],
        props[1],
        props[3],
        props[4],
        props[5],
        props[6],
        props[7],
        props[8],
        props[9],
        strain_old,
        delta_strain,
        eqp_old,
        plastic_old,
        backstrain_1_old,
        backstrain_2_old,
    )
    if ok == 0:
        wp.atomic_max(failure_flag, 0, 1)
        return
    tangent_ok, material_tangent = epcha_consistent_tangent(
        props[0],
        props[1],
        props[3],
        props[4],
        props[5],
        props[6],
        props[7],
        props[8],
        props[9],
        strain_old,
        delta_strain,
        eqp_old,
        plastic_old,
        backstrain_1_old,
        backstrain_2_old,
        delta_p,
        1,
    )
    if tangent_ok == 0:
        wp.atomic_max(failure_flag, 0, 1)
        return
    total_work, elastic_work, stored_work, dissipation = epcha_work_increments(
        props[4],
        props[5],
        props[6],
        props[8],
        delta_strain,
        stress_old,
        stress_vector,
        eqp_old,
        eqp,
        plastic_old,
        plastic_strain,
        backstrain_1_old,
        backstrain_1,
        backstrain_2_old,
        backstrain_2,
    )
    trial_state[0, point] = old_state[0, point]
    trial_state[1, point] = eqp
    for k in range(6):
        trial_strain[k, point] = strain_vector[k]
        trial_stress[k, point] = stress_vector[k]
        trial_state[2 + k, point] = plastic_strain[k]
        trial_state[8 + k, point] = backstrain_1[k]
        trial_state[14 + k, point] = backstrain_2[k]
    for k in range(20, 33):
        trial_state[k, point] = old_state[k, point]
    trial_work[0, point] = old_work[0, point] + total_work
    trial_work[1, point] = old_work[1, point] + elastic_work
    trial_work[2, point] = old_work[2, point] + stored_work
    trial_work[3, point] = old_work[3, point] + dissipation

    for i in range(9):
        voigt_row = _voigt_idx(i // 3, i % 3)
        for j in range(9):
            voigt_column = _voigt_idx(j // 3, j % 3)
            full_tangent[point, 9 * i + j] = material_tangent[voigt_row, voigt_column]

    stress_tensor = Tensor3D(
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
    point_weight = weight[element, quadrature]
    for local_node in range(width):
        wp.atomic_add(
            internal_force,
            cells[element, local_node],
            (stress_tensor * grad[element, quadrature, local_node]) * point_weight,
        )


@lru_cache(maxsize=32)
def _epicp_kernel(point_function: wp.Function | None) -> wp.Kernel:
    """Specialize the fused strain, J2 trial and force kernel once per law."""
    custom = point_function is not None
    update: Any = point_function if custom else epicp_3d_point
    material_kernel = cast(
        "Callable[[Callable[..., None]], wp.Kernel]",
        wp.kernel(module="unique", enable_backward=False),
    )

    @material_kernel
    def _solid_eval_epicp(
        cells: IndexField,
        grad: VectorField3D,
        weight: ScalarField,
        displacement: VectorArray,
        bulk: Float64,
        shear: Float64,
        yield_stress: Float64,
        hardening_modulus: Float64,
        root: bool,
        old_strain: ScalarField,
        old_stress: ScalarField,
        old_state: ScalarField,
        old_work: ScalarField,
        trial_strain: ScalarField,
        trial_stress: ScalarField,
        trial_state: ScalarField,
        trial_work: ScalarField,
        full_tangent: ScalarField,
        internal_force: VectorArray,
        bad: IndexArray,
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
        strain_vector = VoigtVector(
            grad_u[0, 0],
            grad_u[1, 1],
            grad_u[2, 2],
            grad_u[0, 1] + grad_u[1, 0],
            grad_u[0, 2] + grad_u[2, 0],
            grad_u[1, 2] + grad_u[2, 1],
        )
        strain_old = VoigtVector(
            old_strain[0, point],
            old_strain[1, point],
            old_strain[2, point],
            old_strain[3, point],
            old_strain[4, point],
            old_strain[5, point],
        )
        stress_old = VoigtVector(
            old_stress[0, point],
            old_stress[1, point],
            old_stress[2, point],
            old_stress[3, point],
            old_stress[4, point],
            old_stress[5, point],
        )
        plastic_old = VoigtVector(
            old_state[2, point],
            old_state[3, point],
            old_state[4, point],
            old_state[5, point],
            old_state[6, point],
            old_state[7, point],
        )
        (
            stress_vector,
            eqp,
            plastic_strain,
            material_tangent,
            total_work,
            elastic_work,
            stored_work,
            dissipation,
        ) = update(
            strain_vector,
            strain_old,
            stress_old,
            old_state[1, point],
            plastic_old,
            bulk,
            shear,
            yield_stress,
            hardening_modulus,
            root,
        )
        if wp.static(custom):
            if not (
                wp.isfinite(eqp)
                and wp.isfinite(total_work)
                and wp.isfinite(elastic_work)
                and wp.isfinite(stored_work)
                and wp.isfinite(dissipation)
            ):
                wp.atomic_max(bad, 0, 1)
            for component in range(6):
                if not (
                    wp.isfinite(stress_vector[component])
                    and wp.isfinite(plastic_strain[component])
                ):
                    wp.atomic_max(bad, 0, 1)
                for column in range(6):
                    if not wp.isfinite(material_tangent[component, column]):
                        wp.atomic_max(bad, 0, 1)
        trial_state[0, point] = old_state[0, point]
        trial_state[1, point] = eqp
        for k in range(6):
            trial_strain[k, point] = strain_vector[k]
            trial_stress[k, point] = stress_vector[k]
            trial_state[2 + k, point] = plastic_strain[k]
        trial_work[0, point] = old_work[0, point] + total_work
        trial_work[1, point] = old_work[1, point] + elastic_work
        trial_work[2, point] = old_work[2, point] + stored_work
        trial_work[3, point] = old_work[3, point] + dissipation
        for i in range(9):
            voigt_row = _voigt_idx(i // 3, i % 3)
            for j in range(9):
                voigt_column = _voigt_idx(j // 3, j % 3)
                full_tangent[point, 9 * i + j] = material_tangent[
                    voigt_row, voigt_column
                ]
        stress_tensor = Tensor3D(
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
        point_weight = weight[element, quadrature]
        for local_node in range(width):
            wp.atomic_add(
                internal_force,
                cells[element, local_node],
                (stress_tensor * grad[element, quadrature, local_node]) * point_weight,
            )

    return _solid_eval_epicp


@kernel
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


@kernel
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


def _reference_rule(elm_type: str) -> tuple[np.ndarray, np.ndarray]:

    rule = {"hex8": Hex8, "hex20": Hex20, "tet4": Tet4, "tet10": Tet10}[elm_type]()
    return (
        np.ascontiguousarray(rule.shape_function_derivative_gp, dtype=np.float64),
        np.ascontiguousarray(rule.w_pg, dtype=np.float64),
    )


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
    ) -> None:
        if props is None and law_name != "HYBRID":
            msg = f"{law_name} requires material properties"
            raise ValueError(msg)
        self.device = device
        self.force_scale = lambda norm: max(norm, 1.0)
        self.elm_type = elm_type
        self.law_name = law_name
        self.epicp_point = epicp_point
        self.n_nodes = len(nodes)
        self.grid_side = (
            grid_side(nodes)
            if elm_type == "hex8" and wp.get_device(device).is_cuda
            else 0
        )
        self.grid_pre = None
        self.n_elem, self.width = elements.shape
        ref_d, ref_w = _reference_rule(elm_type)
        self.nq = len(ref_w)
        self.n_gp = self.n_elem * self.nq
        self.props = (
            np.empty(0, dtype=np.float64)
            if props is None
            else np.ascontiguousarray(props, dtype=np.float64).ravel()
        )
        self.has_trial = False
        self._cached_iso_key: tuple[Any, ...] | None = None
        self._cached_bsr: Any = None
        self._cached_pre: Any = None
        self._visco_mat_host: np.ndarray | None = None

        with wp.ScopedDevice(device):
            self.cells = wp.array(
                np.ascontiguousarray(elements, dtype=np.int32), dtype=wp.int32
            )
            self.xyz = wp.array(
                np.ascontiguousarray(nodes, dtype=np.float64), dtype=Vector3D
            )
            self.grad = wp.empty((self.n_elem, self.nq, self.width), dtype=Vector3D)
            self.weight = wp.empty((self.n_elem, self.nq), dtype=Float64)
            self.bad = wp.zeros(1, dtype=wp.int32)
            wp.launch(
                _solid_geom,
                (self.n_elem, self.nq),
                inputs=[
                    self.cells,
                    self.xyz,
                    wp.array(ref_d, dtype=Float64),
                    wp.array(ref_w, dtype=Float64),
                    self.grad,
                    self.weight,
                    self.bad,
                ],
            )
            if int(self.bad.numpy()[0]):
                msg = "invalid 3D element orientation (detJ <= 0)"
                raise ValueError(msg)

            self.u = wp.zeros(self.n_nodes, dtype=Vector3D)
            self.trial_u = wp.zeros(self.n_nodes, dtype=Vector3D)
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

            size = self.n_elem * self.width * self.width
            self.rows = wp.empty(size, dtype=wp.int32)
            self.cols = wp.empty(size, dtype=wp.int32)
            self.blocks = wp.empty(size, dtype=Tensor3D)

            self.old_strain = wp.zeros((6, self.n_gp), dtype=Float64)
            self.trial_strain = wp.zeros((6, self.n_gp), dtype=Float64)
            self.old_stress = wp.zeros((6, self.n_gp), dtype=Float64)
            self.trial_stress = wp.zeros((6, self.n_gp), dtype=Float64)
            self.old_work = wp.zeros((4, self.n_gp), dtype=Float64)
            self.trial_work = wp.zeros((4, self.n_gp), dtype=Float64)

            self.tang81: Any = None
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
                eye = np.broadcast_to(
                    np.eye(3, dtype=np.float64), (self.n_gp, 3, 3)
                ).copy()
                self.old_f = wp.array(eye, dtype=Tensor3D)
                self.trial_f = wp.array(eye, dtype=Tensor3D)
                self.tang81 = wp.empty((self.n_gp, 81), dtype=Float64)
            elif law_name == "EPCHA":
                self.d_props = wp.array(self.props, dtype=Float64)
                self.old_state = wp.zeros((33, self.n_gp), dtype=Float64)
                self.trial_state = wp.zeros((33, self.n_gp), dtype=Float64)
                self.tang81 = wp.empty((self.n_gp, 81), dtype=Float64)
            elif law_name == "EPICP":
                self.old_state = wp.zeros((8, self.n_gp), dtype=Float64)
                self.trial_state = wp.zeros((8, self.n_gp), dtype=Float64)
                self.tang81 = wp.empty((self.n_gp, 81), dtype=Float64)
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
            self.free.assign(np.ascontiguousarray(free3))
            self._mask_key = key
            if self.grid_side:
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
    ) -> None:
        self.du.zero_()
        result = cg(
            stiffness_matrix,
            rhs,
            self.du,
            M=linear_preconditioner,
            tol=tol,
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

    def _eval_nonlinear(self, u_arr: wp.array[Any]) -> bool:
        self.trial_fint.zero_()
        self.bad.zero_()
        if self.law_name == "NEOHC":
            wp.launch(
                _solid_eval_neohc,
                (self.n_elem, self.nq),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    u_arr,
                    Float64(self.props[0]),
                    Float64(self.props[1]),
                    self.old_f,
                    self.old_strain,
                    self.old_work,
                    self.trial_f,
                    self.trial_strain,
                    self.trial_stress,
                    self.trial_work,
                    self.tang81,
                    self.trial_fint,
                    self.bad,
                ],
            )
        elif self.law_name == "EPCHA":
            wp.launch(
                _solid_eval_epcha,
                (self.n_elem, self.nq),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    u_arr,
                    self.d_props,
                    self.old_strain,
                    self.old_stress,
                    self.old_state,
                    self.old_work,
                    self.trial_strain,
                    self.trial_stress,
                    self.trial_state,
                    self.trial_work,
                    self.tang81,
                    self.trial_fint,
                    self.bad,
                ],
            )
        elif self.law_name == "EPICP":
            bulk = self.props[0] / (3.0 * (1.0 - 2.0 * self.props[1]))
            shear = self.props[0] / (2.0 * (1.0 + self.props[1]))
            wp.launch(
                _epicp_kernel(self.epicp_point),
                (self.n_elem, self.nq),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    u_arr,
                    Float64(bulk),
                    Float64(shear),
                    Float64(self.props[3]),
                    Float64(self.props[4]),
                    bool(self.props[5] == _ROOT_HARDENING_EXPONENT),
                    self.old_strain,
                    self.old_stress,
                    self.old_state,
                    self.old_work,
                    self.trial_strain,
                    self.trial_stress,
                    self.trial_state,
                    self.trial_work,
                    self.tang81,
                    self.trial_fint,
                    self.bad,
                ],
            )
        else:
            raise ValueError(self.law_name)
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
        error, _ = force_error(
            float(self.res_sq.numpy()[0]),
            float(self.fint_sq.numpy()[0]),
            self.force_scale,
        )
        return math.isfinite(error), error

    def _get_iso_bsr(
        self, mask_key: bytes, bulk: float, shear: float
    ) -> tuple[Any, Any]:
        key = (mask_key, round(bulk, 12), round(shear, 12))
        if self._cached_iso_key != key:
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
            self._cached_bsr = bsr_from_triplets(
                self.n_nodes, self.n_nodes, self.rows, self.cols, self.blocks
            )
            self._cached_pre = self.grid_pre or preconditioner(self._cached_bsr, "diag")
            self._cached_iso_key = key
        return self._cached_bsr, self._cached_pre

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
                if self.law_name == "ELISO":
                    bulk = self.props[0] / (3.0 * (1.0 - 2.0 * self.props[1]))
                    shear = self.props[0] / (2.0 * (1.0 + self.props[1]))
                else:
                    _, (bulk, shear) = visco_coefficients(self.law_name, dt, self.props)
                stiffness, preconditioner_op = self._get_iso_bsr(
                    mask_key, float(bulk), float(shear)
                )
                # Evaluate internal force at u_trial = u_old with new BCs applied
                wp.launch(
                    _solid_apply_bc_delta,
                    self.n_nodes,
                    inputs=[self.u, self.u_bc, self.free, self.trial_u, self.du_bc],
                )
                self.trial_fint.zero_()
                if self.law_name == "ELISO":
                    wp.launch(
                        _solid_eval_eliso,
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
                        _solid_eval_visco,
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
                            0,
                        ],
                    )
                self.bad.zero_()
                ok, residual_error = self._compute_residual()
                if not ok:
                    return False, 0, float("inf")
                n_iter = 0
                if residual_error > tol_nr:
                    self._linear_solve(
                        stiffness, preconditioner_op, self.rhs, tol=1e-11
                    )
                    wp.launch(
                        _solid_add_du,
                        self.n_nodes,
                        inputs=[self.trial_u, self.du, self.free],
                    )
                    n_iter = 1
                self.trial_fint.zero_()
                if self.law_name == "ELISO":
                    wp.launch(
                        _solid_eval_eliso,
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
                        _solid_eval_visco,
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
                            1,
                        ],
                    )
                ok, residual_error = self._compute_residual()
                self.has_trial = ok and residual_error <= tol_nr
                return self.has_trial, n_iter, residual_error

            # Nonlinear 3D Newton (NEOHC, EPCHA, EPICP) with tangent BC predictor
            wp.launch(
                _solid_apply_bc_delta,
                self.n_nodes,
                inputs=[self.u, self.u_bc, self.free, self.trial_u, self.du_bc],
            )
            # Fedoo can request the elastic predictor, notably at reversal.
            # The subsequent Newton iterations still use the plastic tangent.
            if elastic_initial_guess and self.law_name in {"EPICP", "EPCHA"}:
                young, poisson_ratio = self.props[:2]
                bulk = float(young / (3.0 * (1.0 - 2.0 * poisson_ratio)))
                shear = float(young / (2.0 * (1.0 + poisson_ratio)))
                stiffness, preconditioner_op = self._get_iso_bsr(mask_key, bulk, shear)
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
            else:
                # At yield, a zero strain increment may pick the elastic branch.
                # Use the actual tangent and force from the last accepted J2 step.
                if self._accepted_tangent is None:
                    if not self._eval_nonlinear(self.u):
                        return False, 0, float("inf")
                    predictor_tangent = self.tang81
                else:
                    predictor_tangent = self._accepted_tangent
                    wp.copy(self.trial_fint, self.fint)
                wp.launch(
                    _solid_assemble_general,
                    (self.n_elem, self.width, self.width),
                    inputs=[
                        self.cells,
                        self.grad,
                        self.weight,
                        self.free,
                        predictor_tangent,
                        self.rows,
                        self.cols,
                        self.blocks,
                    ],
                )
                stiffness = bsr_from_triplets(
                    self.n_nodes, self.n_nodes, self.rows, self.cols, self.blocks
                )
                preconditioner_op = self.grid_pre or preconditioner(stiffness, "diag")
                self.bad.zero_()
                self._compute_residual()
                wp.launch(
                    _solid_bc_rhs,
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
            self._linear_solve(stiffness, preconditioner_op, self.rhs, tol=1e-11)
            wp.launch(
                _solid_add_du, self.n_nodes, inputs=[self.trial_u, self.du, self.free]
            )

            last_err = float("inf")
            for iteration in range(1, max_subiter + 1):
                if not self._eval_nonlinear(self.trial_u):
                    self.has_trial = False
                    return False, iteration, float("inf")
                ok, last_err = self._compute_residual()
                if not ok:
                    self.has_trial = False
                    return False, iteration, float("inf")
                if last_err <= tol_nr:
                    self.has_trial = True
                    return True, iteration, last_err
                if iteration == max_subiter:
                    break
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
                self._linear_solve(stiffness, preconditioner_op, self.rhs, tol=1e-11)
                wp.launch(
                    _solid_add_du,
                    self.n_nodes,
                    inputs=[self.trial_u, self.du, self.free],
                )
            self.has_trial = False
            return False, max_subiter, last_err

    def commit(self) -> None:
        """Accept the current trial as the starting state for the next increment."""
        if not self.has_trial:
            return
        with wp.ScopedDevice(self.device):
            if self.law_name == "EPICP":
                # Keep the predictor intact across failed trials and retries.
                scratch = self._accepted_tangent
                if scratch is None:
                    scratch = wp.empty_like(self.tang81)
                self._accepted_tangent, self.tang81 = self.tang81, scratch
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

    def download_stress(self) -> np.ndarray:
        """Return the active stress field in Simcoon order."""
        if self.law_name in {"ZENER_closed", "PRONK_closed"}:
            src = self.trial_stress_m if self.has_trial else self.prev_stress_m
            return _mat3_to_voigt(src.numpy(), strain=False)
        return (self.trial_stress if self.has_trial else self.old_stress).numpy()

    def download_strain(self) -> np.ndarray:
        """Return the active strain field in Simcoon order."""
        if self.law_name in {"ZENER_closed", "PRONK_closed"}:
            src = self.trial_strain_m if self.has_trial else self.prev_strain_m
            return _mat3_to_voigt(src.numpy(), strain=True)
        return (self.trial_strain if self.has_trial else self.old_strain).numpy()

    def download_wm(self) -> np.ndarray:
        """Return the mechanical work history for each integration point."""
        src = self.trial_work if self.has_trial else self.old_work
        return src.numpy()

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
        return (self.trial_state if self.has_trial else self.old_state).numpy()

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
