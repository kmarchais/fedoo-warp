"""Warp plane-strain Tri3 engines for regular and irregular meshes."""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from simcoon_warp.plasticity import epicp_plane_point

from . import plane_accel
from ._convergence import force_error, search_direction
from ._typing import kernel, override

Float64 = wp.float64
Float32 = wp.float32
Int32 = wp.int32
UInt8 = wp.uint8
Real = Any  # Warp specializes the grid operator for FP32 and FP64.
_BUCKETS = 256
_PACKED_MIN_NODES = 512
_PACKED_MAX_DEGREE = 32
_GRID_MIN_NODES = 1024
_WARMED_STRUCTURED: set[str] = set()

if TYPE_CHECKING:
    ScalarArray64 = ScalarArray32 = IndexArray = FlagArray = Field64 = Field32 = (
        IndexField
    ) = Any
    RealArray = RealField = GridGradient = Any
else:
    ScalarArray64 = wp.array[Float64]
    ScalarArray32 = wp.array[Float32]
    IndexArray = wp.array[Int32]
    FlagArray = wp.array[UInt8]
    Field64 = wp.array2d[Float64]
    Field32 = wp.array2d[Float32]
    IndexField = wp.array2d[Int32]
    GridGradient = wp.vec4d
    RealArray = wp.array[Any]
    RealField = wp.array2d[Any]


# ---------------------------------------------------------------------------
# Structured 2D tri3 kernels (zero-atomic 6-triangle node gather + BPX-CG)
# ---------------------------------------------------------------------------


@kernel
def _sp_apply_bc(
    displacement: ScalarArray64,
    trial_displacement: ScalarArray64,
    u_bc: ScalarArray64,
    mask64: ScalarArray64,
    has_bc: int,
) -> None:
    dof = int(wp.tid())  # ty: ignore[invalid-argument-type]
    if has_bc != 0 and mask64[dof] == Float64(0.0):
        trial_displacement[dof] = u_bc[dof]
    else:
        trial_displacement[dof] = displacement[dof]


@wp.func
def _grid_gradient(
    element: int,
    side: int,
    cells: int,
    count: int,
    inverse_dx: Float64,
    inverse_dy: Float64,
    displacement: ScalarArray64,
) -> GridGradient:
    """Return du/dx, du/dy, dv/dx, dv/dy for either triangle of a grid cell."""
    pair = element // cells
    origin = (pair >> 1) * side + element - pair * cells
    upper = pair & 1
    left = origin + upper * side
    bottom = origin + upper
    return wp.vec4d(
        inverse_dx * (displacement[left + 1] - displacement[left]),
        inverse_dy * (displacement[bottom + side] - displacement[bottom]),
        inverse_dx * (displacement[count + left + 1] - displacement[count + left]),
        inverse_dy
        * (displacement[count + bottom + side] - displacement[count + bottom]),
    )


@kernel
def _sp_eval_mat(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    inverse_dx: Float64,
    inverse_dy: Float64,
    shear_modulus: Float64,
    bulk_modulus: Float64,
    yield_stress: Float64,
    hardening_modulus: Float64,
    is_eliso: int,
    predictor_mode: int,
    u_old: ScalarArray64,
    trial_displacement: ScalarArray64,
    old_stress: Field64,
    old_state: Field64,
    trial_stress: Field64,
    trial_state: Field64,
    tangent32: Field32,
    elastic_flag: FlagArray,
) -> None:
    element = int(wp.tid())  # ty: ignore[invalid-argument-type]
    gradient = _grid_gradient(
        element,
        nodes_per_side,
        cells_per_side,
        node_count,
        inverse_dx,
        inverse_dy,
        trial_displacement,
    )
    strain_xx = gradient[0]
    strain_yy = gradient[3]
    shear_strain = gradient[1] + gradient[2]
    if predictor_mode == 1:
        previous = _grid_gradient(
            element,
            nodes_per_side,
            cells_per_side,
            node_count,
            inverse_dx,
            inverse_dy,
            u_old,
        )
        previous_xx = previous[0]
        previous_yy = previous[3]
        previous_xy = previous[1] + previous[2]
        increment_xx = strain_xx - previous_xx
        increment_yy = strain_yy - previous_yy
        increment_xy = shear_strain - previous_xy
        lame_lambda = bulk_modulus - Float64(2.0) * shear_modulus / Float64(3.0)
        c11 = lame_lambda + Float64(2.0) * shear_modulus
        trial_stress[0, element] = (
            old_stress[0, element] + c11 * increment_xx + lame_lambda * increment_yy
        )
        trial_stress[1, element] = (
            old_stress[1, element] + lame_lambda * increment_xx + c11 * increment_yy
        )
        trial_stress[2, element] = old_stress[2, element] + lame_lambda * (
            increment_xx + increment_yy
        )
        trial_stress[3, element] = old_stress[3, element] + shear_modulus * increment_xy
        for component in range(5):
            trial_state[component, element] = old_state[component, element]
        elastic_flag[element] = UInt8(1)
        return

    eqp_old = old_state[0, element]
    (
        equivalent_strain,
        plastic_xx,
        plastic_yy,
        plastic_zz,
        plastic_xy,
        stress_xx,
        stress_yy,
        stress_zz,
        stress_xy,
        c11,
        c12,
        c16,
        c22,
        c26,
        c66,
    ) = epicp_plane_point(
        shear_modulus,
        bulk_modulus,
        yield_stress,
        hardening_modulus,
        strain_xx,
        strain_yy,
        shear_strain,
        eqp_old,
        old_state[1, element],
        old_state[2, element],
        old_state[3, element],
        old_state[4, element],
        is_eliso,
    )
    trial_state[0, element] = equivalent_strain
    trial_state[1, element] = plastic_xx
    trial_state[2, element] = plastic_yy
    trial_state[3, element] = plastic_zz
    trial_state[4, element] = plastic_xy
    trial_stress[0, element] = stress_xx
    trial_stress[1, element] = stress_yy
    trial_stress[2, element] = stress_zz
    trial_stress[3, element] = stress_xy
    if is_eliso != 0 or equivalent_strain == eqp_old:
        elastic_flag[element] = UInt8(1)
    else:
        elastic_flag[element] = UInt8(0)
        tangent32[0, element] = Float32(c11)
        tangent32[1, element] = Float32(c12)
        tangent32[2, element] = Float32(c16)
        tangent32[3, element] = Float32(c22)
        tangent32[4, element] = Float32(c26)
        tangent32[5, element] = Float32(c66)


@kernel
def _sp_gather_fint(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    half_dy: Float64,
    half_dx: Float64,
    stress: Field64,
    trial_displacement: ScalarArray64,
    ext_force: ScalarArray64,
    mask64: ScalarArray64,
    internal_force: ScalarArray64,
    residual32: ScalarArray32,
    res_buckets: ScalarArray64,
    fint_buckets: ScalarArray64,
    bad: IndexArray,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    row = i // nodes_per_side
    column = i - row * nodes_per_side
    force_x = Float64(0.0)
    force_y = Float64(0.0)
    if row < cells_per_side and column < cells_per_side:
        element = (2 * row) * cells_per_side + column
        force_x -= half_dy * stress[0, element] + half_dx * stress[3, element]
        force_y -= half_dy * stress[3, element] + half_dx * stress[1, element]
    if row < cells_per_side and column > 0:
        element = (2 * row) * cells_per_side + (column - 1)
        force_x += half_dy * stress[0, element]
        force_y += half_dy * stress[3, element]
        paired_element = (2 * row + 1) * cells_per_side + (column - 1)
        force_x -= half_dx * stress[3, paired_element]
        force_y -= half_dx * stress[1, paired_element]
    if row > 0 and column < cells_per_side:
        element = (2 * (row - 1)) * cells_per_side + column
        force_x += half_dx * stress[3, element]
        force_y += half_dx * stress[1, element]
        paired_element = (2 * (row - 1) + 1) * cells_per_side + column
        force_x -= half_dy * stress[0, paired_element]
        force_y -= half_dy * stress[3, paired_element]
    if row > 0 and column > 0:
        element = (2 * (row - 1) + 1) * cells_per_side + (column - 1)
        force_x += half_dy * stress[0, element] + half_dx * stress[3, element]
        force_y += half_dy * stress[3, element] + half_dx * stress[1, element]

    internal_force[i] = force_x
    internal_force[node_count + i] = force_y
    if not (
        wp.isfinite(trial_displacement[i])
        and wp.isfinite(trial_displacement[node_count + i])
        and wp.isfinite(force_x)
        and wp.isfinite(force_y)
    ):
        wp.atomic_max(bad, 0, 1)
    rx = mask64[i] * (ext_force[i] - force_x)
    ry = mask64[node_count + i] * (ext_force[node_count + i] - force_y)
    residual32[i] = Float32(rx)
    residual32[node_count + i] = Float32(ry)
    b = i & (_BUCKETS - 1)
    wp.atomic_add(res_buckets, b, rx * rx + ry * ry)
    wp.atomic_add(fint_buckets, b, force_x * force_x + force_y * force_y)


@kernel
def _finish_sum(buckets: RealArray, out: RealArray) -> None:
    k = int(wp.tid())  # ty: ignore[invalid-argument-type]
    v = buckets[k]
    buckets[k] = buckets.dtype(0.0)
    wp.atomic_add(out, 0, v)


@kernel
def _zero_scalar32(out: ScalarArray32, done: IndexArray) -> None:
    if done[0] != 0:
        return
    out[0] = Float32(0.0)


@kernel
def _zero_scalar64(out: ScalarArray64) -> None:
    out[0] = Float64(0.0)


_TILE_DIM = 256


@kernel
def _tile_finish(
    partial: RealArray, n_blocks: int, out: RealArray, done: IndexArray
) -> None:
    if done[0] != 0:
        return
    _bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    subtotal = partial.dtype(0.0)
    k = tid
    while k < n_blocks:
        subtotal += partial[k]
        k += _TILE_DIM
    tile_sum = wp.tile_sum(wp.tile(subtotal))
    wp.tile_store(out, tile_sum, offset=0)  # ty: ignore[no-matching-overload]


@wp.func
def _triangle_stress(  # ruff: ignore[missing-return-annotation-for-private-function]  # Warp infers the three scalar types.
    element: int,
    left: int,
    right: int,
    bottom: int,
    top: int,
    count: int,
    spacing: Real,
    tangent: RealField,
    flags: FlagArray,
    elastic: Real,
    direction: RealArray,
    mask: RealArray,
    masked: int,
):
    """Apply one Tri3 tangent. The tiled CG direction already vanishes at fixed DOFs."""
    inverse_dx, inverse_dy = spacing[0], spacing[1]
    ux_left = direction[left]
    ux_right = direction[right]
    uy_left = direction[count + left]
    uy_right = direction[count + right]
    ux_bottom = direction[bottom]
    ux_top = direction[top]
    uy_bottom = direction[count + bottom]
    uy_top = direction[count + top]
    if masked != 0:
        ux_left *= mask[left]
        ux_right *= mask[right]
        uy_left *= mask[count + left]
        uy_right *= mask[count + right]
        ux_bottom *= mask[bottom]
        ux_top *= mask[top]
        uy_bottom *= mask[count + bottom]
        uy_top *= mask[count + top]
    xx = inverse_dx * (ux_right - ux_left)
    yy = inverse_dy * (uy_top - uy_bottom)
    xy = inverse_dy * (ux_top - ux_bottom) + inverse_dx * (uy_right - uy_left)
    if flags[element] != UInt8(0):
        diagonal, lame, shear = elastic[0], elastic[1], elastic[2]
        return diagonal * xx + lame * yy, lame * xx + diagonal * yy, shear * xy
    return (
        tangent[0, element] * xx + tangent[1, element] * yy + tangent[2, element] * xy,
        tangent[1, element] * xx + tangent[3, element] * yy + tangent[4, element] * xy,
        tangent[2, element] * xx + tangent[4, element] * yy + tangent[5, element] * xy,
    )


@wp.func
def _structured_force(  # ruff: ignore[missing-return-annotation-for-private-function]  # Warp infers both scalar types.
    node: int,
    side: int,
    cells: int,
    count: int,
    spacing: Real,
    half_dy: Real,
    half_dx: Real,
    tangent: RealField,
    flags: FlagArray,
    elastic: Real,
    direction: RealArray,
    mask: RealArray,
    masked: int,
    zero: Real,
):
    """Gather the six incident triangles in the same order at either precision."""
    row = node // side
    column = node - row * side
    lower = 2 * row * cells + column
    above = node + side
    below = node - side
    force_x = zero
    force_y = zero
    if row < cells and column < cells:
        xx, yy, xy = _triangle_stress(
            lower,
            node,
            node + 1,
            node,
            above,
            count,
            spacing,
            tangent,
            flags,
            elastic,
            direction,
            mask,
            masked,
        )
        force_x -= half_dy * xx + half_dx * xy
        force_y -= half_dy * xy + half_dx * yy
    if row < cells and column > 0:
        xx, yy, xy = _triangle_stress(
            lower - 1,
            node - 1,
            node,
            node - 1,
            above - 1,
            count,
            spacing,
            tangent,
            flags,
            elastic,
            direction,
            mask,
            masked,
        )
        force_x += half_dy * xx
        force_y += half_dy * xy
        xx, yy, xy = _triangle_stress(
            lower + cells - 1,
            above - 1,
            above,
            node,
            above,
            count,
            spacing,
            tangent,
            flags,
            elastic,
            direction,
            mask,
            masked,
        )
        force_x -= half_dx * xy
        force_y -= half_dx * yy
    if row > 0 and column < cells:
        xx, yy, xy = _triangle_stress(
            lower - 2 * cells,
            below,
            below + 1,
            below,
            node,
            count,
            spacing,
            tangent,
            flags,
            elastic,
            direction,
            mask,
            masked,
        )
        force_x += half_dx * xy
        force_y += half_dx * yy
        xx, yy, xy = _triangle_stress(
            lower - cells,
            node,
            node + 1,
            below + 1,
            node + 1,
            count,
            spacing,
            tangent,
            flags,
            elastic,
            direction,
            mask,
            masked,
        )
        force_x -= half_dy * xx
        force_y -= half_dy * xy
    if row > 0 and column > 0:
        xx, yy, xy = _triangle_stress(
            lower - cells - 1,
            node - 1,
            node,
            below,
            node,
            count,
            spacing,
            tangent,
            flags,
            elastic,
            direction,
            mask,
            masked,
        )
        force_x += half_dy * xx + half_dx * xy
        force_y += half_dy * xy + half_dx * yy
    return force_x, force_y


@kernel
def _sp_action_dot_tiled_f32(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    inverse_dx: Float32,
    inverse_dy: Float32,
    half_dy: Float32,
    half_dx: Float32,
    f_diag: Float32,
    f_lam: Float32,
    f_g: Float32,
    tangent32: Field32,
    el_flag: FlagArray,
    mask32: ScalarArray32,
    direction: ScalarArray32,
    matrix_product: ScalarArray32,
    pap_partial: ScalarArray32,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = Float32(0.0)
    if i < node_count:
        cx = direction[i]
        cy = direction[node_count + i]
        mask_x = mask32[i]
        mask_y = mask32[node_count + i]
        force_x, force_y = _structured_force(
            i,
            nodes_per_side,
            cells_per_side,
            node_count,
            wp.vec2f(inverse_dx, inverse_dy),
            half_dy,
            half_dx,
            tangent32,
            el_flag,
            wp.vec3f(f_diag, f_lam, f_g),
            direction,
            mask32,
            0,
            Float32(0.0),
        )
        ax_out = force_x if mask_x != Float32(0.0) else cx
        ay_out = force_y if mask_y != Float32(0.0) else cy
        matrix_product[i] = ax_out
        matrix_product[node_count + i] = ay_out
        dot = cx * ax_out + cy * ay_out

    s_blk = wp.tile_sum(wp.tile(dot))
    wp.tile_store(pap_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _bpx_prolong_dot_tiled_f32(
    dof_count: int,
    coarse: ScalarArray32,
    r_vec: ScalarArray32,
    z_vec: ScalarArray32,
    mask: ScalarArray32,
    fine_side: int,
    rho_partial: ScalarArray32,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = Float32(0.0)
    if i < dof_count:
        coarse_side = (fine_side + 1) // 2
        fine_size = fine_side * fine_side
        component = i // fine_size
        offset = i - component * fine_size
        row = offset // fine_side
        col = offset - row * fine_side
        base = (
            component * coarse_side * coarse_side
            + (row >> 1) * coarse_side
            + (col >> 1)
        )
        right = base + (col & 1)
        down = (row & 1) * coarse_side
        coarse_sum = (
            coarse[base] + coarse[right] + coarse[base + down] + coarse[right + down]
        )
        edge_weight = (
            Float32(1.5) if (row == 0 or row == fine_side - 1) else Float32(1.0)
        ) * (Float32(1.5) if (col == 0 or col == fine_side - 1) else Float32(1.0))
        residual_entry = r_vec[i]
        correction_entry = (
            edge_weight * residual_entry + Float32(0.25) * mask[i] * coarse_sum
        )
        z_vec[i] = correction_entry
        dot = residual_entry * correction_entry
    s_blk = wp.tile_sum(wp.tile(dot))
    wp.tile_store(rho_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _cg_step_tiled(
    dof_count: int,
    residual: RealArray,
    matrix_product: RealArray,
    rho: RealArray,
    curvature: RealArray,
    err_partial: RealArray,
    compute_err: int,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    val = rho.dtype(0.0)
    if i < dof_count:
        denom = curvature[0]
        if denom > rho.dtype(0.0):
            alpha = rho[0] / denom
            residual_entry = residual[i] - alpha * matrix_product[i]
            residual[i] = residual_entry
            if compute_err != 0:
                val = residual_entry * residual_entry
    if compute_err != 0:
        s_blk = wp.tile_sum(wp.tile(val))
        wp.tile_store(err_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _cg_dir_x(
    solution: RealArray,
    direction: RealArray,
    preconditioned: RealArray,
    next_rho: RealArray,
    rho: RealArray,
    curvature: RealArray,
    done: IndexArray,
) -> None:
    """Fused x += alpha * p and p = z + beta * p (loads p once)."""
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    denom = curvature[0]
    previous_rho = rho[0]
    if denom <= rho.dtype(0.0):
        return
    direction_entry = direction[i]
    solution[i] = solution[i] + (previous_rho / denom) * direction_entry
    beta = (
        (next_rho[0] / previous_rho)
        if previous_rho > rho.dtype(0.0)
        else rho.dtype(0.0)
    )
    direction[i] = preconditioned[i] + beta * direction_entry


@kernel
def _sp_action_dot_f32(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    inverse_dx: Float32,
    inverse_dy: Float32,
    half_dy: Float32,
    half_dx: Float32,
    f_diag: Float32,
    f_lam: Float32,
    f_g: Float32,
    tangent32: Field32,
    el_flag: FlagArray,
    mask32: ScalarArray32,
    direction: ScalarArray32,
    matrix_product: ScalarArray32,
    pap_buckets: ScalarArray32,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    px = direction[i]
    py = direction[node_count + i]
    mask_x = mask32[i]
    mask_y = mask32[node_count + i]
    force_x, force_y = _structured_force(
        i,
        nodes_per_side,
        cells_per_side,
        node_count,
        wp.vec2f(inverse_dx, inverse_dy),
        half_dy,
        half_dx,
        tangent32,
        el_flag,
        wp.vec3f(f_diag, f_lam, f_g),
        direction,
        mask32,
        1,
        Float32(0.0),
    )
    ax_out = force_x if mask_x != Float32(0.0) else px
    ay_out = force_y if mask_y != Float32(0.0) else py
    matrix_product[i] = ax_out
    matrix_product[node_count + i] = ay_out
    wp.atomic_add(pap_buckets, i & (_BUCKETS - 1), px * ax_out + py * ay_out)


@kernel
def _bpx_restrict_f32(
    fine: ScalarArray32,
    coarse: ScalarArray32,
    mask: ScalarArray32,
    coarse_side: int,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fine_side = 2 * coarse_side - 1
    coarse_size = coarse_side * coarse_side
    component = i // coarse_size
    offset = i - component * coarse_size
    row = offset // coarse_side
    col = offset - row * coarse_side
    start = component * fine_side * fine_side
    total = Float32(0.0)
    for j in range(3):
        y = 2 * row + j - 1
        if y >= 0 and y < fine_side:
            wy = Float32(2 - wp.abs(j - 1))
            row_off = start + y * fine_side
            for k in range(3):
                u = 2 * col + k - 1
                if u >= 0 and u < fine_side:
                    w = wy * Float32(2 - wp.abs(k - 1)) * Float32(0.25)
                    total += w * fine[row_off + u]
    scale = Float32(4.5) if coarse_side == 2 else Float32(1.0)
    coarse[i] = total * mask[i] * scale


@kernel
def _bpx_prolong_f32(
    coarse: ScalarArray32,
    src: ScalarArray32,
    dst: ScalarArray32,
    mask: ScalarArray32,
    fine_side: int,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    coarse_side = (fine_side + 1) // 2
    fine_size = fine_side * fine_side
    component = i // fine_size
    offset = i - component * fine_size
    row = offset // fine_side
    col = offset - row * fine_side
    base = component * coarse_side * coarse_side + (row >> 1) * coarse_side + (col >> 1)
    right = base + (col & 1)
    down = (row & 1) * coarse_side
    coarse_sum = (
        coarse[base] + coarse[right] + coarse[base + down] + coarse[right + down]
    )
    edge_weight = (
        Float32(1.5) if (row == 0 or row == fine_side - 1) else Float32(1.0)
    ) * (Float32(1.5) if (col == 0 or col == fine_side - 1) else Float32(1.0))
    dst[i] = edge_weight * src[i] + Float32(0.25) * mask[i] * coarse_sum


@kernel
def _bpx_prolong_dot_f32(
    coarse: ScalarArray32,
    r_vec: ScalarArray32,
    z_vec: ScalarArray32,
    mask: ScalarArray32,
    fine_side: int,
    rho_buckets: ScalarArray32,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    coarse_side = (fine_side + 1) // 2
    fine_size = fine_side * fine_side
    component = i // fine_size
    offset = i - component * fine_size
    row = offset // fine_side
    col = offset - row * fine_side
    base = component * coarse_side * coarse_side + (row >> 1) * coarse_side + (col >> 1)
    right = base + (col & 1)
    down = (row & 1) * coarse_side
    coarse_sum = (
        coarse[base] + coarse[right] + coarse[base + down] + coarse[right + down]
    )
    edge_weight = (
        Float32(1.5) if (row == 0 or row == fine_side - 1) else Float32(1.0)
    ) * (Float32(1.5) if (col == 0 or col == fine_side - 1) else Float32(1.0))
    residual_entry = r_vec[i]
    correction_entry = (
        edge_weight * residual_entry + Float32(0.25) * mask[i] * coarse_sum
    )
    z_vec[i] = correction_entry
    wp.atomic_add(rho_buckets, i & (_BUCKETS - 1), residual_entry * correction_entry)


@kernel
def _cg_step(
    solution: RealArray,
    residual: RealArray,
    direction: RealArray,
    matrix_product: RealArray,
    rho: RealArray,
    curvature: RealArray,
    err_buckets: RealArray,
    compute_err: int,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    denom = curvature[0]
    if denom <= rho.dtype(0.0):
        return
    alpha = rho[0] / denom
    solution[i] = solution[i] + alpha * direction[i]
    residual_entry = residual[i] - alpha * matrix_product[i]
    residual[i] = residual_entry
    if compute_err != 0:
        wp.atomic_add(err_buckets, i & (_BUCKETS - 1), residual_entry * residual_entry)


@kernel
def _cg_dir(
    direction: RealArray,
    preconditioned: RealArray,
    next_rho: RealArray,
    rho: RealArray,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    previous_rho = rho[0]
    beta = (
        (next_rho[0] / previous_rho)
        if previous_rho > rho.dtype(0.0)
        else rho.dtype(0.0)
    )
    direction[i] = preconditioned[i] + beta * direction[i]


@kernel
def _cg_check(
    err_sq: RealArray,
    tol_sq: RealArray,
    curvature: RealArray,
    done: IndexArray,
    iters: IndexArray,
    stride: int,
) -> None:
    if done[0] != 0:
        return
    iters[0] = iters[0] + stride
    if (
        err_sq[0] <= tol_sq[0]
        or curvature[0] <= curvature.dtype(0.0)
        or not wp.isfinite(err_sq[0])
    ):
        done[0] = 1


# Register both precisions before the first launch. Discovering overloads one at a
# time recompiles the entire module and can invalidate CUDA graph capture.
for _field in (ScalarArray32, ScalarArray64):
    wp.overload(_finish_sum, [_field, _field])
    wp.overload(_tile_finish, [_field, int, _field, IndexArray])
    wp.overload(_cg_step_tiled, [int, *[_field] * 5, int, IndexArray])
    wp.overload(_cg_dir_x, [*[_field] * 6, IndexArray])
    wp.overload(_cg_step, [*[_field] * 7, int, IndexArray])
    wp.overload(_cg_dir, [*[_field] * 4, IndexArray])
    wp.overload(_cg_check, [*[_field] * 3, IndexArray, IndexArray, int])


@kernel
def _add_f32_to_f64(u: ScalarArray64, dx: ScalarArray32, mask64: ScalarArray64) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    u[i] = u[i] + mask64[i] * Float64(dx[i])


@kernel
def _add_scaled_f32_to_f64(
    u: ScalarArray64, pred: ScalarArray32, scale: Float64, mask64: ScalarArray64
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    u[i] = u[i] + mask64[i] * (Float64(pred[i]) * scale)


@kernel
def _save_predictor_from_x32(
    x32: ScalarArray32, inv_scale: Float32, pred: ScalarArray32
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    pred[i] = x32[i] * inv_scale


@kernel
def _sp_update_work(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    inverse_dx: Float64,
    inverse_dy: Float64,
    hardening_modulus: Float64,
    u_old: ScalarArray64,
    trial_displacement: ScalarArray64,
    old_stress: Field64,
    trial_stress: Field64,
    old_state: Field64,
    trial_state: Field64,
    work: Field64,
) -> None:
    element = int(wp.tid())  # ty: ignore[invalid-argument-type]
    pair = element // cells_per_side
    origin = (pair >> 1) * nodes_per_side + element - pair * cells_per_side
    upper = pair & 1
    left = origin + upper * nodes_per_side
    bottom = origin + upper
    right = left + 1
    top = bottom + nodes_per_side
    increment_xx = inverse_dx * (
        (trial_displacement[right] - u_old[right])
        - (trial_displacement[left] - u_old[left])
    )
    increment_yy = inverse_dy * (
        (trial_displacement[node_count + top] - u_old[node_count + top])
        - (trial_displacement[node_count + bottom] - u_old[node_count + bottom])
    )
    increment_xy = inverse_dy * (
        (trial_displacement[top] - u_old[top])
        - (trial_displacement[bottom] - u_old[bottom])
    ) + inverse_dx * (
        (trial_displacement[node_count + right] - u_old[node_count + right])
        - (trial_displacement[node_count + left] - u_old[node_count + left])
    )
    average_xx = Float64(0.5) * (old_stress[0, element] + trial_stress[0, element])
    average_yy = Float64(0.5) * (old_stress[1, element] + trial_stress[1, element])
    average_zz = Float64(0.5) * (old_stress[2, element] + trial_stress[2, element])
    average_xy = Float64(0.5) * (old_stress[3, element] + trial_stress[3, element])
    total = (
        average_xx * increment_xx
        + average_yy * increment_yy
        + average_xy * increment_xy
    )
    plastic = (
        average_xx * (trial_state[1, element] - old_state[1, element])
        + average_yy * (trial_state[2, element] - old_state[2, element])
        + average_zz * (trial_state[3, element] - old_state[3, element])
        + average_xy * (trial_state[4, element] - old_state[4, element])
    )
    plastic_increment = trial_state[0, element] - old_state[0, element]
    stored = (
        Float64(0.5)
        * hardening_modulus
        * (trial_state[0, element] + old_state[0, element])
        * plastic_increment
    )
    work[0, element] = work[0, element] + total
    work[1, element] = work[1, element] + total - plastic
    work[2, element] = work[2, element] + stored
    work[3, element] = work[3, element] + plastic - stored


@kernel
def _sp_strain6(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    inverse_dx: Float64,
    inverse_dy: Float64,
    displacement: ScalarArray64,
    strain6: Field64,
) -> None:
    element = int(wp.tid())  # ty: ignore[invalid-argument-type]
    gradient = _grid_gradient(
        element,
        nodes_per_side,
        cells_per_side,
        node_count,
        inverse_dx,
        inverse_dy,
        displacement,
    )
    strain_xx = gradient[0]
    strain_yy = gradient[3]
    shear_strain = gradient[1] + gradient[2]
    strain6[0, element] = strain_xx
    strain6[1, element] = strain_yy
    strain6[2, element] = Float64(0.0)
    strain6[3, element] = shear_strain
    strain6[4, element] = Float64(0.0)
    strain6[5, element] = Float64(0.0)


@kernel
def _sp_grad4(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    inverse_dx: Float64,
    inverse_dy: Float64,
    displacement: ScalarArray64,
    out4: Field64,
) -> None:
    element = int(wp.tid())  # ty: ignore[invalid-argument-type]
    gradient = _grid_gradient(
        element,
        nodes_per_side,
        cells_per_side,
        node_count,
        inverse_dx,
        inverse_dy,
        displacement,
    )
    for k in range(4):
        out4[k, element] = gradient[k]


@kernel
def _sp_vec_from_s3(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    half_dy: Float64,
    half_dx: Float64,
    plane_stress: Field64,
    out: ScalarArray64,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    row = i // nodes_per_side
    column = i - row * nodes_per_side
    force_x = Float64(0.0)
    force_y = Float64(0.0)
    if row < cells_per_side and column < cells_per_side:
        element = (2 * row) * cells_per_side + column
        force_x -= (
            half_dy * plane_stress[0, element] + half_dx * plane_stress[2, element]
        )
        force_y -= (
            half_dy * plane_stress[2, element] + half_dx * plane_stress[1, element]
        )
    if row < cells_per_side and column > 0:
        element = (2 * row) * cells_per_side + (column - 1)
        force_x += half_dy * plane_stress[0, element]
        force_y += half_dy * plane_stress[2, element]
        paired_element = (2 * row + 1) * cells_per_side + (column - 1)
        force_x -= half_dx * plane_stress[2, paired_element]
        force_y -= half_dx * plane_stress[1, paired_element]
    if row > 0 and column < cells_per_side:
        element = (2 * (row - 1)) * cells_per_side + column
        force_x += half_dx * plane_stress[2, element]
        force_y += half_dx * plane_stress[1, element]
        paired_element = (2 * (row - 1) + 1) * cells_per_side + column
        force_x -= half_dy * plane_stress[0, paired_element]
        force_y -= half_dy * plane_stress[2, paired_element]
    if row > 0 and column > 0:
        element = (2 * (row - 1) + 1) * cells_per_side + (column - 1)
        force_x += (
            half_dy * plane_stress[0, element] + half_dx * plane_stress[2, element]
        )
        force_y += (
            half_dy * plane_stress[2, element] + half_dx * plane_stress[1, element]
        )
    out[i] = force_x
    out[node_count + i] = force_y


@kernel
def _sp_action_f64(
    nodes_per_side: int,
    cells_per_side: int,
    node_count: int,
    inverse_dx: Float64,
    inverse_dy: Float64,
    half_dy: Float64,
    half_dx: Float64,
    tangent64: Field64,
    el_flag: FlagArray,
    mask64: ScalarArray64,
    input_vector: ScalarArray64,
    rhs: ScalarArray64,
    residual32: ScalarArray32,
    res_buckets: ScalarArray64,
) -> None:
    """Compute FP64 residual r = rhs - K_free * x for iterative refinement."""
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    mask_x = mask64[i]
    mask_y = mask64[node_count + i]
    # The hybrid caller has cleared every elastic flag and supplied the full tangent.
    force_x, force_y = _structured_force(
        i,
        nodes_per_side,
        cells_per_side,
        node_count,
        wp.vec2d(inverse_dx, inverse_dy),
        half_dy,
        half_dx,
        tangent64,
        el_flag,
        wp.vec3d(),
        input_vector,
        mask64,
        1,
        Float64(0.0),
    )
    rx = mask_x * (rhs[i] - force_x)
    ry = mask_y * (rhs[node_count + i] - force_y)
    residual32[i] = Float32(rx)
    residual32[node_count + i] = Float32(ry)
    wp.atomic_add(res_buckets, i & (_BUCKETS - 1), rx * rx + ry * ry)


@kernel
def _convert_c64_to_c32(tangent64: Field64, tangent32: Field32) -> None:
    component, element = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    tangent32[component, element] = Float32(tangent64[component, element])


@kernel
def _scale_vec64(src: ScalarArray64, dst: ScalarArray64, scale: Float64) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    dst[i] = src[i] * scale


@kernel
def _set_trial_f32_to_f64(
    base_u: ScalarArray64,
    dx32: ScalarArray32,
    mask64: ScalarArray64,
    alpha: Float64,
    trial_u: ScalarArray64,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    trial_u[i] = base_u[i] + alpha * mask64[i] * Float64(dx32[i])


@kernel
def _dot_res_x32(
    ext_force: ScalarArray64,
    internal_force: ScalarArray64,
    dx32: ScalarArray32,
    mask64: ScalarArray64,
    buckets: ScalarArray64,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    val = mask64[i] * (ext_force[i] - internal_force[i]) * Float64(dx32[i])
    wp.atomic_add(buckets, i & (_BUCKETS - 1), val)


@kernel
def _set_trial_f64(
    base_u: ScalarArray64,
    dx64: ScalarArray64,
    mask64: ScalarArray64,
    alpha: Float64,
    trial_u: ScalarArray64,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    trial_u[i] = base_u[i] + alpha * mask64[i] * dx64[i]


@kernel
def _dot_res_x64(
    ext_force: ScalarArray64,
    internal_force: ScalarArray64,
    dx64: ScalarArray64,
    mask64: ScalarArray64,
    buckets: ScalarArray64,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    val = mask64[i] * (ext_force[i] - internal_force[i]) * dx64[i]
    wp.atomic_add(buckets, i & (_BUCKETS - 1), val)


@kernel
def _init_tol_f32(
    res_sq: ScalarArray64, tol_sq: ScalarArray32, rtol2: Float32, floor_sq: Float32
) -> None:
    val = Float32(res_sq[0]) * rtol2
    tol_sq[0] = max(floor_sq, val)


class _Plane(ABC):
    """Common trial state, conjugate gradient loop and host field access."""

    def __init__(
        self,
        nodes: int,
        elements: int,
        young: float,
        poisson: float,
        yield_stress: float,
        hardening: float,
        is_eliso: bool,
        device: str,
        precision: type,
    ) -> None:
        self.device = device
        self.force_scale = lambda norm: max(norm, 1.0)
        self.node_count = nodes
        self.element_count = elements
        self.dof_count = 2 * nodes
        self.shear_modulus = young / (2.0 * (1.0 + poisson))
        self.bulk_modulus = young / (3.0 * (1.0 - 2.0 * poisson))
        self.yield_stress = float(yield_stress)
        self.hardening_modulus = float(hardening)
        self.is_eliso = int(is_eliso)
        self.has_trial = False

        with wp.ScopedDevice(device):
            self.u = wp.zeros(self.dof_count, dtype=Float64)
            self.trial_u = wp.zeros(self.dof_count, dtype=Float64)
            self._u_prev = wp.zeros(self.dof_count, dtype=Float64)
            self.u_bc = wp.zeros(self.dof_count, dtype=Float64)
            self.old_state = wp.zeros((5, self.element_count), dtype=Float64)
            self.trial_state = wp.zeros((5, self.element_count), dtype=Float64)
            self.old_stress = wp.zeros((4, self.element_count), dtype=Float64)
            self.trial_stress = wp.zeros((4, self.element_count), dtype=Float64)
            self.wm = wp.zeros((4, self.element_count), dtype=Float64)
            self.fint = wp.zeros(self.dof_count, dtype=Float64)
            self.trial_fint = wp.zeros(self.dof_count, dtype=Float64)
            self.res_buckets = wp.zeros(_BUCKETS, dtype=Float64)
            self.fint_buckets = wp.zeros(_BUCKETS, dtype=Float64)
            self.res_sq = wp.zeros(1, dtype=Float64)
            self.fint_sq = wp.zeros(1, dtype=Float64)
            self.pap_buckets = wp.zeros(_BUCKETS, dtype=precision)
            self.rho_buckets = wp.zeros(_BUCKETS, dtype=precision)
            self.err_buckets = wp.zeros(_BUCKETS, dtype=precision)
            self.n_blocks_n = (self.node_count + _TILE_DIM - 1) // _TILE_DIM
            self.n_blocks_d = (self.dof_count + _TILE_DIM - 1) // _TILE_DIM
            self.pap_partial = wp.zeros(self.n_blocks_n, dtype=precision)
            levels = self.n_blocks_d if precision is Float32 else self.n_blocks_n
            self.rho_partial = wp.zeros(levels, dtype=precision)
            self.err_partial = wp.zeros(self.n_blocks_d, dtype=precision)
            self._use_tiled = wp.get_device(device).is_cuda
            self.rho = wp.zeros(1, dtype=precision)
            self.next_rho = wp.zeros(1, dtype=precision)
            self.pap = wp.zeros(1, dtype=precision)
            self.err_sq = wp.zeros(1, dtype=precision)
            self.tol_sq = wp.zeros(1, dtype=precision)
            self.done = wp.zeros(1, dtype=Int32)
            self.cg_iters = wp.zeros(1, dtype=Int32)
            self.bad = wp.zeros(1, dtype=Int32)
            self.mask64 = wp.zeros(self.dof_count, dtype=Float64)
            self.ext_force = wp.zeros(self.dof_count, dtype=Float64)
            self._cg_vectors = [
                wp.zeros(self.dof_count, dtype=precision) for _ in range(5)
            ]
            self._s3: Any = None
            self.point_eval: Any = None
            self._scratch6: Any = None

    @abstractmethod
    def _apply_matrix(self) -> None: ...

    @abstractmethod
    def _precondition(self, rho_dst: wp.array[Any]) -> None: ...

    @abstractmethod
    def _strain6_device(self, src: wp.array[Any]) -> wp.array[Any]: ...

    def _cg_batch(self, batch: int) -> None:
        """Share CG iterations and specialize the matvec and preconditioner."""
        structured = isinstance(self, StructuredWarpPlane)
        x, residual, direction, product, z = self._cg_vectors
        stride = 5 if structured else 16
        done, curvature = self.done, self.pap
        rho, next_rho = self.rho, self.next_rho
        count, blocks = self.dof_count, self.n_blocks_d
        check_args = [
            self.err_sq,
            self.tol_sq,
            curvature,
            done,
            self.cg_iters,
            stride,
        ]

        def finish(partial: wp.array[Any], size: int, target: wp.array[Any]) -> None:
            wp.launch_tiled(
                _tile_finish,
                dim=[1],
                inputs=[partial, size, target, done],
                block_dim=_TILE_DIM,
            )

        def reduce_buckets(buckets: wp.array[Any], target: wp.array[Any]) -> None:
            if structured:
                wp.launch(_zero_scalar32, 1, inputs=[target, done])
            else:
                wp.launch(_zero_scalar64, 1, inputs=[target])
            wp.launch(_finish_sum, _BUCKETS, inputs=[buckets, target])

        for k in range(1, batch + 1):
            check = int(k % stride == 0 or (not structured and k == batch))
            self._apply_matrix()
            if self._use_tiled:
                finish(self.pap_partial, self.n_blocks_n, curvature)
                wp.launch_tiled(
                    _cg_step_tiled,
                    dim=[blocks],
                    inputs=[
                        count,
                        residual,
                        product,
                        rho,
                        curvature,
                        self.err_partial,
                        check,
                        done,
                    ],
                    block_dim=_TILE_DIM,
                )
                if check:
                    finish(self.err_partial, blocks, self.err_sq)
                self._precondition(next_rho)
                wp.launch(
                    _cg_dir_x,
                    count,
                    inputs=[x, direction, z, next_rho, rho, curvature, done],
                )
                # The tiled update fuses the solution and direction. Check after both.
                if check:
                    wp.launch(_cg_check, 1, inputs=check_args)
            else:
                reduce_buckets(self.pap_buckets, curvature)
                if check and not structured:
                    self.err_buckets.zero_()
                wp.launch(
                    _cg_step,
                    count,
                    inputs=[
                        x,
                        residual,
                        direction,
                        product,
                        rho,
                        curvature,
                        self.err_buckets,
                        check,
                        done,
                    ],
                )
                if check:
                    reduce_buckets(self.err_buckets, self.err_sq)
                    wp.launch(_cg_check, 1, inputs=check_args)
                self._precondition(next_rho)
                wp.launch(_cg_dir, count, inputs=[direction, z, next_rho, rho, done])
            rho, next_rho = next_rho, rho

    def rollback(self) -> None:
        """Discard the trial and retain the last converged state."""
        self.has_trial = False

    def download_u(self) -> np.ndarray:
        """Return nodal displacements in Fedoo order."""
        return (self.trial_u if self.has_trial else self.u).numpy()

    def download_stress4(self) -> np.ndarray:
        """Return the four plane-strain stress components."""
        return (self.trial_stress if self.has_trial else self.old_stress).numpy()

    def download_stress6_into(self, dst: np.ndarray) -> np.ndarray:
        """Fill a six-component host stress array in Voigt order."""
        src = self.trial_stress if self.has_trial else self.old_stress
        wp.copy(wp.array(dst[:4], copy=False, device="cpu"), src)
        dst[4:] = 0.0
        wp.synchronize()
        return dst

    def download_p(self) -> np.ndarray:
        """Return the accumulated plastic strain at every integration point."""
        src = self.trial_state if self.has_trial else self.old_state
        return src[0].numpy()

    def download_state5(self) -> np.ndarray:
        """Copy the compact plane plasticity history to the host."""
        return (self.trial_state if self.has_trial else self.old_state).numpy()

    def download_wm(self) -> np.ndarray:
        """Return the mechanical work history for each integration point."""
        return self.wm.numpy()

    def download_fint(self) -> np.ndarray:
        """Return the internal force vector in Fedoo order."""
        return (self.trial_fint if self.has_trial else self.fint).numpy()

    def download_strain6(self) -> np.ndarray:
        """Return engineering strains in six-component Voigt order."""
        return self._strain6_device(self.trial_u if self.has_trial else self.u).numpy()


class StructuredWarpPlane(_Plane):
    r"""Use node gathers and captured BPX-CG for a structured Tri3 grid.

    Each incident triangle contributes :math:`A_e B_e^\mathsf{T}\sigma_e`
    to its nodes. For a correction :math:`v`, the tangent action uses
    :math:`A_e B_e^\mathsf{T} C_e B_e v_e`, where :math:`A_e` is area and
    :math:`B_e` maps displacements to engineering strains.
    """

    def __init__(
        self,
        side: int,
        lx: float,
        ly: float,
        young: float,
        poisson: float,
        yield_stress: float,
        hardening: float,
        fixed_mask: np.ndarray,
        *,
        is_eliso: bool = False,
        device: str = "cuda:0",
    ) -> None:
        self.nodes_per_side = int(side)
        self.cells_per_side = self.nodes_per_side - 1
        super().__init__(
            self.nodes_per_side**2,
            2 * self.cells_per_side**2,
            young,
            poisson,
            yield_stress,
            hardening,
            is_eliso,
            device,
            Float32,
        )
        self.hx = float(lx) / self.cells_per_side
        self.hy = float(ly) / self.cells_per_side
        self.inverse_dx = 1.0 / self.hx
        self.inverse_dy = 1.0 / self.hy
        self.half_dy = 0.5 * self.hy
        self.half_dx = 0.5 * self.hx

        with wp.ScopedDevice(device):
            self.base_force = wp.zeros(self.dof_count, dtype=Float64)
            self.c32 = wp.zeros((6, self.element_count), dtype=Float32)
            self.el_flag = wp.ones(self.element_count, dtype=UInt8)
            self.f_lam = float(self.bulk_modulus - 2.0 * self.shear_modulus / 3.0)
            self.f_diag = float(self.f_lam + 2.0 * self.shear_modulus)
            self.f_g = float(self.shear_modulus)
            self.x32, self.r32, self.p32, self.ap32, self.z32 = self._cg_vectors
            self.predictor32 = wp.zeros(self.dof_count, dtype=Float32)
            self.has_predictor = False
            self.accepted_scale = 0.0
            self.pending_scale: float | None = None
            self.mask32 = wp.zeros(self.dof_count, dtype=Float32)

            # Lazy hybrid buffers
            self._c64: Any = None
            self._rhs64: Any = None
            self._x64: Any = None

            # Full BPX hierarchy down to coarsest 2x2 grid
            self.bpx_sides: list[int] = []
            self.bpx_bufs: list[Any] = []
            self.bpx_masks: list[Any] = []
            level_side = self.nodes_per_side
            self.bpx_sides.append(level_side)
            self.bpx_bufs.append(None)
            self.bpx_masks.append(self.mask32)
            while level_side > 2:
                level_side = (level_side + 1) // 2
                self.bpx_sides.append(level_side)
                self.bpx_bufs.append(
                    wp.zeros(2 * level_side * level_side, dtype=Float32)
                )
                self.bpx_masks.append(
                    wp.zeros(2 * level_side * level_side, dtype=Float32)
                )

            self.cg_graph: Any = None
            self.bpx_init_graph: Any = None
            self.set_mask(fixed_mask)
            self._build_graphs()

    def set_mask(self, fixed_mask: np.ndarray) -> None:
        """Update constrained degrees of freedom for the next solve."""
        free = (~np.asarray(fixed_mask, dtype=bool).ravel()).astype(np.float64)
        self.mask64.assign(free)
        f32 = free.astype(np.float32)
        self.mask32.assign(f32)
        cur = f32.reshape(2, self.nodes_per_side, self.nodes_per_side)
        for lvl in range(1, len(self.bpx_sides)):
            cur = cur[:, ::2, ::2]
            self.bpx_masks[lvl].assign(np.ascontiguousarray(cur.ravel()))
        self.has_predictor = False
        self.accepted_scale = 0.0

    def set_base_force(self, force: np.ndarray) -> None:
        """Upload the reference vector for proportional loading."""
        self.base_force.assign(np.ascontiguousarray(force, dtype=np.float64))
        self.has_predictor = False
        self.accepted_scale = 0.0

    def _build_graphs(self) -> None:
        use_graph = wp.get_device(self.device).is_cuda
        if not use_graph:
            return
        with wp.ScopedDevice(self.device):
            if self.device not in _WARMED_STRUCTURED:
                self._run_cg_init_unpacked()
                self._cg_batch(20)
                wp.synchronize()
                _WARMED_STRUCTURED.add(self.device)
            was_gc = gc.isenabled()
            gc.disable()
            try:
                wp.synchronize()
                with wp.ScopedCapture(force_module_load=False) as cap_init:
                    self._run_cg_init_unpacked()
                self.bpx_init_graph = cap_init.graph
                with wp.ScopedCapture(force_module_load=False) as cap_batch:
                    self._cg_batch(10)
                self.cg_graph = cap_batch.graph
            finally:
                if was_gc:
                    gc.enable()

    @override
    def _precondition(self, rho_dst: wp.array[Any]) -> None:
        fine = self.r32
        for lvl in range(1, len(self.bpx_sides)):
            ms = self.bpx_sides[lvl]
            wp.launch(
                _bpx_restrict_f32,
                2 * ms * ms,
                inputs=[fine, self.bpx_bufs[lvl], self.bpx_masks[lvl], ms, self.done],
            )
            fine = self.bpx_bufs[lvl]
        for lvl in range(len(self.bpx_sides) - 2, 0, -1):
            ns = self.bpx_sides[lvl]
            buf = self.bpx_bufs[lvl]
            wp.launch(
                _bpx_prolong_f32,
                2 * ns * ns,
                inputs=[fine, buf, buf, self.bpx_masks[lvl], ns, self.done],
            )
            fine = buf
        if self._use_tiled:
            wp.launch_tiled(
                _bpx_prolong_dot_tiled_f32,
                dim=[self.n_blocks_d],
                inputs=[
                    self.dof_count,
                    fine,
                    self.r32,
                    self.z32,
                    self.mask32,
                    self.nodes_per_side,
                    self.rho_partial,
                    self.done,
                ],
                block_dim=_TILE_DIM,
            )
            wp.launch_tiled(
                _tile_finish,
                dim=[1],
                inputs=[self.rho_partial, self.n_blocks_d, rho_dst, self.done],
                block_dim=_TILE_DIM,
            )
        else:
            wp.launch(
                _bpx_prolong_dot_f32,
                self.dof_count,
                inputs=[
                    fine,
                    self.r32,
                    self.z32,
                    self.mask32,
                    self.nodes_per_side,
                    self.rho_buckets,
                    self.done,
                ],
            )
            wp.launch(_zero_scalar32, 1, inputs=[rho_dst, self.done])
            wp.launch(_finish_sum, _BUCKETS, inputs=[self.rho_buckets, rho_dst])

    def _run_cg_init_unpacked(self) -> None:
        self.x32.zero_()
        self.done.zero_()
        self.cg_iters.zero_()
        self._precondition(self.rho)
        wp.copy(self.p32, self.z32)

    @override
    def _apply_matrix(self) -> None:
        grid = [
            self.nodes_per_side,
            self.cells_per_side,
            self.node_count,
            Float32(self.inverse_dx),
            Float32(self.inverse_dy),
            Float32(self.half_dy),
            Float32(self.half_dx),
            Float32(self.f_diag),
            Float32(self.f_lam),
            Float32(self.f_g),
            self.c32,
            self.el_flag,
            self.mask32,
            self.p32,
            self.ap32,
        ]
        if self._use_tiled:
            wp.launch_tiled(
                _sp_action_dot_tiled_f32,
                dim=[self.n_blocks_n],
                inputs=[*grid, self.pap_partial, self.done],
                block_dim=_TILE_DIM,
            )
        else:
            wp.launch(
                _sp_action_dot_f32,
                self.node_count,
                inputs=[*grid, self.pap_buckets, self.done],
            )

    def _solve_cg_f32(self, rtol: float, max_cg: int, floor_sq: float = 1e-28) -> int:
        wp.launch(
            _init_tol_f32,
            1,
            inputs=[self.res_sq, self.tol_sq, Float32(rtol * rtol), Float32(floor_sq)],
        )
        if self.bpx_init_graph is not None:
            wp.capture_launch(self.bpx_init_graph)
            batches = max(1, (max_cg + 19) // 20)
            for _ in range(batches):
                # Reuse a shorter graph twice, preserving the original 20-step
                # polling interval and the 5-step device convergence checks.
                wp.capture_launch(self.cg_graph)
                wp.capture_launch(self.cg_graph)
                if int(self.done.numpy()[0]):
                    break
        else:
            self._run_cg_init_unpacked()
            batches = max(1, (max_cg + 19) // 20)
            for _ in range(batches):
                self._cg_batch(20)
                if int(self.done.numpy()[0]):
                    break
        return int(self.cg_iters.numpy()[0])

    def _dot_res_x32(self) -> float:
        self.res_buckets.zero_()
        wp.launch(
            _dot_res_x32,
            self.dof_count,
            inputs=[
                self.ext_force,
                self.trial_fint,
                self.x32,
                self.mask64,
                self.res_buckets,
            ],
        )
        wp.launch(_zero_scalar64, 1, inputs=[self.res_sq])
        wp.launch(_finish_sum, _BUCKETS, inputs=[self.res_buckets, self.res_sq])
        return float(self.res_sq.numpy()[0])

    def _eval_trial(self, pred_mode: int) -> tuple[bool, float, float]:
        self.bad.zero_()
        if self.point_eval is not None and pred_mode == 0:
            self.point_eval(self._strain6_device(self.trial_u))
        else:
            wp.launch(
                _sp_eval_mat,
                self.element_count,
                inputs=[
                    self.nodes_per_side,
                    self.cells_per_side,
                    self.node_count,
                    Float64(self.inverse_dx),
                    Float64(self.inverse_dy),
                    Float64(self.shear_modulus),
                    Float64(self.bulk_modulus),
                    Float64(self.yield_stress),
                    Float64(self.hardening_modulus),
                    self.is_eliso,
                    pred_mode,
                    self.u,
                    self.trial_u,
                    self.old_stress,
                    self.old_state,
                    self.trial_stress,
                    self.trial_state,
                    self.c32,
                    self.el_flag,
                ],
            )
        wp.launch(
            _sp_gather_fint,
            self.node_count,
            inputs=[
                self.nodes_per_side,
                self.cells_per_side,
                self.node_count,
                Float64(self.half_dy),
                Float64(self.half_dx),
                self.trial_stress,
                self.trial_u,
                self.ext_force,
                self.mask64,
                self.trial_fint,
                self.r32,
                self.res_buckets,
                self.fint_buckets,
                self.bad,
            ],
        )
        wp.launch(_zero_scalar64, 1, inputs=[self.res_sq])
        wp.launch(_zero_scalar64, 1, inputs=[self.fint_sq])
        wp.launch(_finish_sum, _BUCKETS, inputs=[self.res_buckets, self.res_sq])
        wp.launch(_finish_sum, _BUCKETS, inputs=[self.fint_buckets, self.fint_sq])
        err, force_scale = force_error(
            float(self.res_sq.numpy()[0]),
            float(self.fint_sq.numpy()[0]),
            self.force_scale,
        )
        if int(self.bad.numpy()[0]) or not np.isfinite(err):
            return False, float("inf"), force_scale
        return True, err, force_scale

    def _line_search_step(
        self, last_err: float, tol_nr: float, w0: float
    ) -> tuple[bool, float, float]:
        def evaluate(step: float) -> tuple[bool, float, float]:
            wp.launch(
                _set_trial_f32_to_f64,
                self.dof_count,
                inputs=[
                    self._u_prev,
                    self.x32,
                    self.mask64,
                    Float64(step),
                    self.trial_u,
                ],
            )
            return self._eval_trial(0)

        return search_direction(evaluate, self._dot_res_x32, last_err, tol_nr, w0)

    def advance(
        self,
        *,
        ext_force: np.ndarray | None,
        u_bc: np.ndarray | None,
        scale: float | None,
        tol_nr: float,
        max_subiter: int,
        cg_rtol: float = 1e-4,
    ) -> tuple[bool, int, int, float]:
        """Run Newton corrections without committing the trial history."""
        with wp.ScopedDevice(self.device):
            if scale is not None:
                wp.launch(
                    _scale_vec64,
                    self.dof_count,
                    inputs=[self.base_force, self.ext_force, Float64(scale)],
                )
            elif ext_force is not None:
                self.ext_force.assign(np.ascontiguousarray(ext_force, dtype=np.float64))
            else:
                self.ext_force.zero_()

            has_bc = 0
            if u_bc is not None:
                self.u_bc.assign(np.ascontiguousarray(u_bc, dtype=np.float64))
                has_bc = 1
            wp.launch(
                _sp_apply_bc,
                self.dof_count,
                inputs=[self.u, self.trial_u, self.u_bc, self.mask64, has_bc],
            )
            used_predictor = False
            if (
                has_bc == 0
                and scale is not None
                and self.has_predictor
                and scale != self.accepted_scale
            ):
                wp.launch(
                    _add_scaled_f32_to_f64,
                    self.dof_count,
                    inputs=[
                        self.trial_u,
                        self.predictor32,
                        Float64(scale - self.accepted_scale),
                        self.mask64,
                    ],
                )
                used_predictor = True
            self.pending_scale = scale if has_bc == 0 else None
            total_cg = 0
            max_cg = max(64, 4 * self.nodes_per_side)

            pred_mode = 1 if (self.is_eliso == 0 and not used_predictor) else 0
            ok, last_err, force_scale = self._eval_trial(pred_mode)
            if not ok:
                self.has_trial = False
                return False, 0, total_cg, float("inf")
            if (pred_mode == 0 or has_bc == 0) and last_err <= tol_nr:
                self.has_trial = True
                return True, 0, total_cg, last_err

            for iteration in range(max_subiter):
                newton_target = tol_nr * force_scale
                floor_sq = (0.01 * newton_target) ** 2
                total_cg += self._solve_cg_f32(cg_rtol, max_cg, floor_sq=floor_sq)
                if (
                    iteration == 0
                    and not self.has_predictor
                    and has_bc == 0
                    and scale is not None
                    and scale != self.accepted_scale
                ):
                    wp.launch(
                        _save_predictor_from_x32,
                        self.dof_count,
                        inputs=[
                            self.x32,
                            Float32(1.0 / (scale - self.accepted_scale)),
                            self.predictor32,
                        ],
                    )
                    self.has_predictor = True
                if iteration == 0 and pred_mode != 0:
                    wp.launch(
                        _add_f32_to_f64,
                        self.dof_count,
                        inputs=[self.trial_u, self.x32, self.mask64],
                    )
                    ok, last_err, force_scale = self._eval_trial(0)
                else:
                    w0 = self._dot_res_x32()
                    wp.copy(self._u_prev, self.trial_u)
                    ok, last_err, force_scale = self._line_search_step(
                        last_err, tol_nr, w0
                    )
                if not ok:
                    self.has_trial = False
                    return False, iteration + 1, total_cg, float("inf")
                if last_err <= tol_nr:
                    self.has_trial = True
                    return True, iteration + 1, total_cg, last_err

            self.has_trial = False
            return False, max_subiter, total_cg, last_err

    def commit(self) -> None:
        """Accept the current trial as the starting state for the next increment."""
        if not self.has_trial:
            return
        with wp.ScopedDevice(self.device):
            if self.pending_scale is not None:
                self.accepted_scale = self.pending_scale
            wp.launch(
                _sp_update_work,
                self.element_count,
                inputs=[
                    self.nodes_per_side,
                    self.cells_per_side,
                    self.node_count,
                    Float64(self.inverse_dx),
                    Float64(self.inverse_dy),
                    Float64(self.hardening_modulus),
                    self.u,
                    self.trial_u,
                    self.old_stress,
                    self.trial_stress,
                    self.old_state,
                    self.trial_state,
                    self.wm,
                ],
            )
            wp.copy(self.u, self.trial_u)
            wp.copy(self.old_stress, self.trial_stress)
            wp.copy(self.old_state, self.trial_state)
            wp.copy(self.fint, self.trial_fint)
        self.has_trial = False

    @override
    def _strain6_device(self, src: wp.array[Any]) -> wp.array[Any]:
        with wp.ScopedDevice(self.device):
            if self._scratch6 is None:
                self._scratch6 = wp.empty((6, self.element_count), dtype=Float64)
            wp.launch(
                _sp_strain6,
                self.element_count,
                inputs=[
                    self.nodes_per_side,
                    self.cells_per_side,
                    self.node_count,
                    Float64(self.inverse_dx),
                    Float64(self.inverse_dy),
                    src,
                    self._scratch6,
                ],
            )
            return self._scratch6

    # Hybrid prototyping helpers (Fedoo Newton + Warp kinematics/forces/solve)
    def hybrid_grad(self, u_host: np.ndarray) -> np.ndarray:
        """Evaluate gradients for a displacement vector supplied by Fedoo."""
        with wp.ScopedDevice(self.device):
            if self._x64 is None:
                self._x64 = wp.empty(self.dof_count, dtype=Float64)
            if self._scratch6 is None:
                self._scratch6 = wp.empty((6, self.element_count), dtype=Float64)
            self._x64.assign(np.ascontiguousarray(u_host, dtype=np.float64))
            wp.launch(
                _sp_grad4,
                self.element_count,
                inputs=[
                    self.nodes_per_side,
                    self.cells_per_side,
                    self.node_count,
                    Float64(self.inverse_dx),
                    Float64(self.inverse_dy),
                    self._x64,
                    self._scratch6,
                ],
            )
            out4 = self._scratch6[:4].numpy()
            grad = np.zeros((3, 3, self.element_count), dtype=np.float64)
            grad[0, 0] = out4[0]
            grad[0, 1] = out4[1]
            grad[1, 0] = out4[2]
            grad[1, 1] = out4[3]
            return grad

    def hybrid_vector(self, s3_host: np.ndarray) -> np.ndarray:
        """Integrate a host stress field into nodal internal forces."""
        with wp.ScopedDevice(self.device):
            if self._s3 is None:
                self._s3 = wp.empty((3, self.element_count), dtype=Float64)
            self._s3.assign(np.ascontiguousarray(s3_host, dtype=np.float64))
            wp.launch(
                _sp_vec_from_s3,
                self.node_count,
                inputs=[
                    self.nodes_per_side,
                    self.cells_per_side,
                    self.node_count,
                    Float64(self.half_dy),
                    Float64(self.half_dx),
                    self._s3,
                    self.trial_fint,
                ],
            )
            return self.trial_fint.numpy()

    def hybrid_solve(
        self, c6_host: np.ndarray, rhs_host: np.ndarray, rtol: float = 1e-10
    ) -> np.ndarray:
        """Solve a linear correction using the supplied material tangent."""
        with wp.ScopedDevice(self.device):
            if self._c64 is None:
                self._c64 = wp.empty((6, self.element_count), dtype=Float64)
                self._rhs64 = wp.empty(self.dof_count, dtype=Float64)
                self._x64 = wp.empty(self.dof_count, dtype=Float64)
            self._c64.assign(np.ascontiguousarray(c6_host, dtype=np.float64))
            self.el_flag.zero_()
            wp.launch(
                _convert_c64_to_c32,
                (6, self.element_count),
                inputs=[self._c64, self.c32],
            )
            self._rhs64.assign(np.ascontiguousarray(rhs_host, dtype=np.float64))
            self._x64.zero_()
            rhs_norm = float(np.linalg.norm(rhs_host))
            if not np.isfinite(rhs_norm):
                message = "Nonfinite right-hand side norm in the plane solve"
                raise FloatingPointError(message)
            if rhs_norm == 0.0:
                return np.zeros(self.dof_count, dtype=np.float64)
            target = rtol * rhs_norm
            max_cg = max(64, 4 * self.nodes_per_side)
            for _ in range(6):
                self.res_buckets.zero_()
                wp.launch(
                    _sp_action_f64,
                    self.node_count,
                    inputs=[
                        self.nodes_per_side,
                        self.cells_per_side,
                        self.node_count,
                        Float64(self.inverse_dx),
                        Float64(self.inverse_dy),
                        Float64(self.half_dy),
                        Float64(self.half_dx),
                        self._c64,
                        self.el_flag,
                        self.mask64,
                        self._x64,
                        self._rhs64,
                        self.r32,
                        self.res_buckets,
                    ],
                )
                wp.launch(_zero_scalar64, 1, inputs=[self.res_sq])
                wp.launch(_finish_sum, _BUCKETS, inputs=[self.res_buckets, self.res_sq])
                residual_squared = float(self.res_sq.numpy()[0])
                if not 0 <= residual_squared < np.inf:
                    message = "Invalid squared residual in the plane solve"
                    raise FloatingPointError(message)
                err = float(np.sqrt(residual_squared))
                if err <= target:
                    break
                self._solve_cg_f32(1e-4, max_cg)
                wp.launch(
                    _add_f32_to_f64,
                    self.dof_count,
                    inputs=[self._x64, self.x32, self.mask64],
                )
            return self._x64.numpy()


# ---------------------------------------------------------------------------
# Unstructured 2D tri3 kernels (zero-atomic CSR node gather + FP64 Block-Jacobi PCG)
# ---------------------------------------------------------------------------


@kernel
def _up_eval_mat(
    node_count: int,
    shear_modulus: Float64,
    bulk_modulus: Float64,
    yield_stress: Float64,
    hardening_modulus: Float64,
    is_eliso: int,
    predictor_mode: int,
    triangles: IndexField,
    grad: Field64,
    u_old: ScalarArray64,
    trial_displacement: ScalarArray64,
    old_stress: Field64,
    old_state: Field64,
    c_comm: Field64,
    trial_stress: Field64,
    trial_state: Field64,
    tangent64: Field64,
) -> None:
    element = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n0 = triangles[element, 0]
    n1 = triangles[element, 1]
    n2 = triangles[element, 2]
    dx0, dx1, dx2 = grad[0, element], grad[1, element], grad[2, element]
    dy0, dy1, dy2 = grad[3, element], grad[4, element], grad[5, element]
    strain_xx = (
        dx0 * trial_displacement[n0]
        + dx1 * trial_displacement[n1]
        + dx2 * trial_displacement[n2]
    )
    strain_yy = (
        dy0 * trial_displacement[node_count + n0]
        + dy1 * trial_displacement[node_count + n1]
        + dy2 * trial_displacement[node_count + n2]
    )
    shear_strain = (
        dy0 * trial_displacement[n0]
        + dy1 * trial_displacement[n1]
        + dy2 * trial_displacement[n2]
        + dx0 * trial_displacement[node_count + n0]
        + dx1 * trial_displacement[node_count + n1]
        + dx2 * trial_displacement[node_count + n2]
    )
    # Warp cannot lower set membership in device code.
    # ruff: ignore[repeated-equality-comparison]
    if predictor_mode == 1 or predictor_mode == 2:
        previous_xx = dx0 * u_old[n0] + dx1 * u_old[n1] + dx2 * u_old[n2]
        previous_yy = (
            dy0 * u_old[node_count + n0]
            + dy1 * u_old[node_count + n1]
            + dy2 * u_old[node_count + n2]
        )
        previous_xy = (
            dy0 * u_old[n0]
            + dy1 * u_old[n1]
            + dy2 * u_old[n2]
            + dx0 * u_old[node_count + n0]
            + dx1 * u_old[node_count + n1]
            + dx2 * u_old[node_count + n2]
        )
        increment_xx = strain_xx - previous_xx
        increment_yy = strain_yy - previous_yy
        increment_xy = shear_strain - previous_xy
        c11 = Float64(0.0)
        c12 = Float64(0.0)
        c16 = Float64(0.0)
        c22 = Float64(0.0)
        c26 = Float64(0.0)
        c66 = Float64(0.0)
        if predictor_mode == 1:
            lame_lambda = bulk_modulus - Float64(2.0) * shear_modulus / Float64(3.0)
            c11 = lame_lambda + Float64(2.0) * shear_modulus
            c12 = lame_lambda
            c22 = c11
            c66 = shear_modulus
        else:
            c11 = c_comm[0, element]
            c12 = c_comm[1, element]
            c16 = c_comm[2, element]
            c22 = c_comm[3, element]
            c26 = c_comm[4, element]
            c66 = c_comm[5, element]
        trial_stress[0, element] = (
            old_stress[0, element]
            + c11 * increment_xx
            + c12 * increment_yy
            + c16 * increment_xy
        )
        trial_stress[1, element] = (
            old_stress[1, element]
            + c12 * increment_xx
            + c22 * increment_yy
            + c26 * increment_xy
        )
        trial_stress[2, element] = old_stress[2, element]
        trial_stress[3, element] = (
            old_stress[3, element]
            + c16 * increment_xx
            + c26 * increment_yy
            + c66 * increment_xy
        )
        for component in range(5):
            trial_state[component, element] = old_state[component, element]
        tangent64[0, element] = c11
        tangent64[1, element] = c12
        tangent64[2, element] = c16
        tangent64[3, element] = c22
        tangent64[4, element] = c26
        tangent64[5, element] = c66
        return

    (
        equivalent_strain,
        plastic_xx,
        plastic_yy,
        plastic_zz,
        plastic_xy,
        stress_xx,
        stress_yy,
        stress_zz,
        stress_xy,
        c11,
        c12,
        c16,
        c22,
        c26,
        c66,
    ) = epicp_plane_point(
        shear_modulus,
        bulk_modulus,
        yield_stress,
        hardening_modulus,
        strain_xx,
        strain_yy,
        shear_strain,
        old_state[0, element],
        old_state[1, element],
        old_state[2, element],
        old_state[3, element],
        old_state[4, element],
        is_eliso,
    )
    trial_state[0, element] = equivalent_strain
    trial_state[1, element] = plastic_xx
    trial_state[2, element] = plastic_yy
    trial_state[3, element] = plastic_zz
    trial_state[4, element] = plastic_xy
    trial_stress[0, element] = stress_xx
    trial_stress[1, element] = stress_yy
    trial_stress[2, element] = stress_zz
    trial_stress[3, element] = stress_xy
    tangent64[0, element] = c11
    tangent64[1, element] = c12
    tangent64[2, element] = c16
    tangent64[3, element] = c22
    tangent64[4, element] = c26
    tangent64[5, element] = c66


@kernel
def _up_gather_fint_diag(
    node_count: int,
    offset: IndexArray,
    links: IndexArray,
    grad: Field64,
    area: ScalarArray64,
    stress: Field64,
    tangent64: Field64,
    trial_displacement: ScalarArray64,
    ext_force: ScalarArray64,
    mask64: ScalarArray64,
    internal_force: ScalarArray64,
    residual64: ScalarArray64,
    inv_diag: Field64,
    res_buckets: ScalarArray64,
    fint_buckets: ScalarArray64,
    bad: IndexArray,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    force_x = Float64(0.0)
    force_y = Float64(0.0)
    dxx = Float64(0.0)
    dxy = Float64(0.0)
    dyy = Float64(0.0)
    start = offset[i]
    end = offset[i + 1]
    for ptr in range(start, end):
        code = links[ptr]
        element = code // 3
        local_node = code - 3 * element
        dx = grad[local_node, element]
        dy = grad[local_node + 3, element]
        element_area = area[element]
        force_x += element_area * (dx * stress[0, element] + dy * stress[3, element])
        force_y += element_area * (dx * stress[3, element] + dy * stress[1, element])
        c11, c12, c16 = (
            tangent64[0, element],
            tangent64[1, element],
            tangent64[2, element],
        )
        c22, c26, c66 = (
            tangent64[3, element],
            tangent64[4, element],
            tangent64[5, element],
        )
        dxx += element_area * (dx * (c11 * dx + c16 * dy) + dy * (c16 * dx + c66 * dy))
        dxy += element_area * (dx * (c16 * dx + c12 * dy) + dy * (c66 * dx + c26 * dy))
        dyy += element_area * (dx * (c66 * dx + c26 * dy) + dy * (c26 * dx + c22 * dy))

    internal_force[i] = force_x
    internal_force[node_count + i] = force_y
    if not (
        wp.isfinite(trial_displacement[i])
        and wp.isfinite(trial_displacement[node_count + i])
        and wp.isfinite(force_x)
        and wp.isfinite(force_y)
    ):
        wp.atomic_max(bad, 0, 1)
    mask_x = mask64[i]
    mask_y = mask64[node_count + i]
    rx = mask_x * (ext_force[i] - force_x)
    ry = mask_y * (ext_force[node_count + i] - force_y)
    residual64[i] = rx
    residual64[node_count + i] = ry
    b = i & (_BUCKETS - 1)
    wp.atomic_add(res_buckets, b, rx * rx + ry * ry)
    wp.atomic_add(fint_buckets, b, force_x * force_x + force_y * force_y)

    # Invert 2x2 block diagonal respecting mask
    if mask_x == Float64(0.0) and mask_y == Float64(0.0):
        inv_diag[0, i] = Float64(1.0)
        inv_diag[1, i] = Float64(0.0)
        inv_diag[2, i] = Float64(1.0)
    elif mask_x == Float64(0.0):
        inv_diag[0, i] = Float64(1.0)
        inv_diag[1, i] = Float64(0.0)
        inv_diag[2, i] = (Float64(1.0) / dyy) if dyy > Float64(0.0) else Float64(1.0)
    elif mask_y == Float64(0.0):
        inv_diag[0, i] = (Float64(1.0) / dxx) if dxx > Float64(0.0) else Float64(1.0)
        inv_diag[1, i] = Float64(0.0)
        inv_diag[2, i] = Float64(1.0)
    else:
        det = dxx * dyy - dxy * dxy
        if (
            det > Float64(1e-30) * dxx * dyy
            and dxx > Float64(0.0)
            and dyy > Float64(0.0)
        ):
            inv_det = Float64(1.0) / det
            inv_diag[0, i] = dyy * inv_det
            inv_diag[1, i] = -dxy * inv_det
            inv_diag[2, i] = dxx * inv_det
        else:
            inv_diag[0, i] = (
                (Float64(1.0) / dxx) if dxx > Float64(0.0) else Float64(1.0)
            )
            inv_diag[1, i] = Float64(0.0)
            inv_diag[2, i] = (
                (Float64(1.0) / dyy) if dyy > Float64(0.0) else Float64(1.0)
            )


@kernel
def _up_build_diag_only(
    node_count: int,
    offset: IndexArray,
    links: IndexArray,
    grad: Field64,
    area: ScalarArray64,
    tangent64: Field64,
    mask64: ScalarArray64,
    inv_diag: Field64,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    dxx = Float64(0.0)
    dxy = Float64(0.0)
    dyy = Float64(0.0)
    start = offset[i]
    end = offset[i + 1]
    for ptr in range(start, end):
        code = links[ptr]
        element = code // 3
        local_node = code - 3 * element
        dx = grad[local_node, element]
        dy = grad[local_node + 3, element]
        element_area = area[element]
        c11, c12, c16 = (
            tangent64[0, element],
            tangent64[1, element],
            tangent64[2, element],
        )
        c22, c26, c66 = (
            tangent64[3, element],
            tangent64[4, element],
            tangent64[5, element],
        )
        dxx += element_area * (dx * (c11 * dx + c16 * dy) + dy * (c16 * dx + c66 * dy))
        dxy += element_area * (dx * (c16 * dx + c12 * dy) + dy * (c66 * dx + c26 * dy))
        dyy += element_area * (dx * (c66 * dx + c26 * dy) + dy * (c26 * dx + c22 * dy))
    mask_x = mask64[i]
    mask_y = mask64[node_count + i]
    if mask_x == Float64(0.0) and mask_y == Float64(0.0):
        inv_diag[0, i] = Float64(1.0)
        inv_diag[1, i] = Float64(0.0)
        inv_diag[2, i] = Float64(1.0)
    elif mask_x == Float64(0.0):
        inv_diag[0, i] = Float64(1.0)
        inv_diag[1, i] = Float64(0.0)
        inv_diag[2, i] = (Float64(1.0) / dyy) if dyy > Float64(0.0) else Float64(1.0)
    elif mask_y == Float64(0.0):
        inv_diag[0, i] = (Float64(1.0) / dxx) if dxx > Float64(0.0) else Float64(1.0)
        inv_diag[1, i] = Float64(0.0)
        inv_diag[2, i] = Float64(1.0)
    else:
        det = dxx * dyy - dxy * dxy
        if (
            det > Float64(1e-30) * dxx * dyy
            and dxx > Float64(0.0)
            and dyy > Float64(0.0)
        ):
            inv_det = Float64(1.0) / det
            inv_diag[0, i] = dyy * inv_det
            inv_diag[1, i] = -dxy * inv_det
            inv_diag[2, i] = dxx * inv_det
        else:
            inv_diag[0, i] = (
                (Float64(1.0) / dxx) if dxx > Float64(0.0) else Float64(1.0)
            )
            inv_diag[1, i] = Float64(0.0)
            inv_diag[2, i] = (
                (Float64(1.0) / dyy) if dyy > Float64(0.0) else Float64(1.0)
            )


@kernel
def _up_action_dot_tiled_f64(
    node_count: int,
    offset: IndexArray,
    links: IndexArray,
    triangles: IndexField,
    grad: Field64,
    area: ScalarArray64,
    tangent64: Field64,
    mask64: ScalarArray64,
    direction: ScalarArray64,
    matrix_product: ScalarArray64,
    pap_partial: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = Float64(0.0)
    if i < node_count:
        px = direction[i]
        py = direction[node_count + i]
        mask_x = mask64[i]
        mask_y = mask64[node_count + i]
        force_x = Float64(0.0)
        force_y = Float64(0.0)
        if mask_x != Float64(0.0) or mask_y != Float64(0.0):
            start = offset[i]
            end = offset[i + 1]
            for ptr in range(start, end):
                code = links[ptr]
                element = code // 3
                local_node = code - 3 * element
                n0, n1, n2 = (
                    triangles[element, 0],
                    triangles[element, 1],
                    triangles[element, 2],
                )
                u0x, u0y = direction[n0], direction[node_count + n0]
                u1x, u1y = direction[n1], direction[node_count + n1]
                u2x, u2y = direction[n2], direction[node_count + n2]
                dx0, dx1, dx2 = grad[0, element], grad[1, element], grad[2, element]
                dy0, dy1, dy2 = grad[3, element], grad[4, element], grad[5, element]
                strain_xx = dx0 * u0x + dx1 * u1x + dx2 * u2x
                strain_yy = dy0 * u0y + dy1 * u1y + dy2 * u2y
                shear_strain = (
                    dy0 * u0x
                    + dy1 * u1x
                    + dy2 * u2x
                    + dx0 * u0y
                    + dx1 * u1y
                    + dx2 * u2y
                )
                stress_xx = (
                    tangent64[0, element] * strain_xx
                    + tangent64[1, element] * strain_yy
                    + tangent64[2, element] * shear_strain
                )
                stress_yy = (
                    tangent64[1, element] * strain_xx
                    + tangent64[3, element] * strain_yy
                    + tangent64[4, element] * shear_strain
                )
                stress_xy = (
                    tangent64[2, element] * strain_xx
                    + tangent64[4, element] * strain_yy
                    + tangent64[5, element] * shear_strain
                )
                dx = grad[local_node, element]
                dy = grad[local_node + 3, element]
                element_area = area[element]
                force_x += element_area * (dx * stress_xx + dy * stress_xy)
                force_y += element_area * (dx * stress_xy + dy * stress_yy)
        ax_out = force_x if mask_x != Float64(0.0) else px
        ay_out = force_y if mask_y != Float64(0.0) else py
        matrix_product[i] = ax_out
        matrix_product[node_count + i] = ay_out
        dot = px * ax_out + py * ay_out
    s_blk = wp.tile_sum(wp.tile(dot))
    wp.tile_store(pap_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _up_precond_dot_tiled_f64(
    node_count: int,
    residual: ScalarArray64,
    inv_diag: Field64,
    preconditioned: ScalarArray64,
    rho_partial: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = Float64(0.0)
    if i < node_count:
        rx = residual[i]
        ry = residual[node_count + i]
        zx = inv_diag[0, i] * rx + inv_diag[1, i] * ry
        zy = inv_diag[1, i] * rx + inv_diag[2, i] * ry
        preconditioned[i] = zx
        preconditioned[node_count + i] = zy
        dot = rx * zx + ry * zy
    s_blk = wp.tile_sum(wp.tile(dot))
    wp.tile_store(rho_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _up_action_dot_f64(
    node_count: int,
    offset: IndexArray,
    links: IndexArray,
    triangles: IndexField,
    grad: Field64,
    area: ScalarArray64,
    tangent64: Field64,
    mask64: ScalarArray64,
    direction: ScalarArray64,
    matrix_product: ScalarArray64,
    pap_buckets: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    px = direction[i]
    py = direction[node_count + i]
    mask_x = mask64[i]
    mask_y = mask64[node_count + i]
    force_x = Float64(0.0)
    force_y = Float64(0.0)
    start = offset[i]
    end = offset[i + 1]
    for ptr in range(start, end):
        code = links[ptr]
        element = code // 3
        local_node = code - 3 * element
        n0, n1, n2 = triangles[element, 0], triangles[element, 1], triangles[element, 2]
        u0x, u0y = (
            mask64[n0] * direction[n0],
            mask64[node_count + n0] * direction[node_count + n0],
        )
        u1x, u1y = (
            mask64[n1] * direction[n1],
            mask64[node_count + n1] * direction[node_count + n1],
        )
        u2x, u2y = (
            mask64[n2] * direction[n2],
            mask64[node_count + n2] * direction[node_count + n2],
        )
        dx0, dx1, dx2 = grad[0, element], grad[1, element], grad[2, element]
        dy0, dy1, dy2 = grad[3, element], grad[4, element], grad[5, element]
        strain_xx = dx0 * u0x + dx1 * u1x + dx2 * u2x
        strain_yy = dy0 * u0y + dy1 * u1y + dy2 * u2y
        shear_strain = (
            dy0 * u0x + dy1 * u1x + dy2 * u2x + dx0 * u0y + dx1 * u1y + dx2 * u2y
        )
        stress_xx = (
            tangent64[0, element] * strain_xx
            + tangent64[1, element] * strain_yy
            + tangent64[2, element] * shear_strain
        )
        stress_yy = (
            tangent64[1, element] * strain_xx
            + tangent64[3, element] * strain_yy
            + tangent64[4, element] * shear_strain
        )
        stress_xy = (
            tangent64[2, element] * strain_xx
            + tangent64[4, element] * strain_yy
            + tangent64[5, element] * shear_strain
        )
        dx = grad[local_node, element]
        dy = grad[local_node + 3, element]
        element_area = area[element]
        force_x += element_area * (dx * stress_xx + dy * stress_xy)
        force_y += element_area * (dx * stress_xy + dy * stress_yy)
    ax_out = force_x if mask_x != Float64(0.0) else px
    ay_out = force_y if mask_y != Float64(0.0) else py
    matrix_product[i] = ax_out
    matrix_product[node_count + i] = ay_out
    wp.atomic_add(pap_buckets, i & (_BUCKETS - 1), px * ax_out + py * ay_out)


@kernel
def _up_precond_dot_f64(
    node_count: int,
    residual: ScalarArray64,
    inv_diag: Field64,
    preconditioned: ScalarArray64,
    rho_buckets: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    rx = residual[i]
    ry = residual[node_count + i]
    zx = inv_diag[0, i] * rx + inv_diag[1, i] * ry
    zy = inv_diag[1, i] * rx + inv_diag[2, i] * ry
    preconditioned[i] = zx
    preconditioned[node_count + i] = zy
    wp.atomic_add(rho_buckets, i & (_BUCKETS - 1), rx * zx + ry * zy)


@kernel
def _add_f64(u: ScalarArray64, dx: ScalarArray64, mask64: ScalarArray64) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    u[i] = u[i] + mask64[i] * dx[i]


@kernel
def _up_update_work(
    node_count: int,
    hardening_modulus: Float64,
    triangles: IndexField,
    grad: Field64,
    u_old: ScalarArray64,
    trial_displacement: ScalarArray64,
    old_stress: Field64,
    trial_stress: Field64,
    old_state: Field64,
    trial_state: Field64,
    work: Field64,
) -> None:
    element = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n0, n1, n2 = triangles[element, 0], triangles[element, 1], triangles[element, 2]
    dx0, dx1, dx2 = grad[0, element], grad[1, element], grad[2, element]
    dy0, dy1, dy2 = grad[3, element], grad[4, element], grad[5, element]
    increment_xx = (
        dx0 * (trial_displacement[n0] - u_old[n0])
        + dx1 * (trial_displacement[n1] - u_old[n1])
        + dx2 * (trial_displacement[n2] - u_old[n2])
    )
    increment_yy = (
        dy0 * (trial_displacement[node_count + n0] - u_old[node_count + n0])
        + dy1 * (trial_displacement[node_count + n1] - u_old[node_count + n1])
        + dy2 * (trial_displacement[node_count + n2] - u_old[node_count + n2])
    )
    increment_xy = (
        dy0 * (trial_displacement[n0] - u_old[n0])
        + dy1 * (trial_displacement[n1] - u_old[n1])
        + dy2 * (trial_displacement[n2] - u_old[n2])
        + dx0 * (trial_displacement[node_count + n0] - u_old[node_count + n0])
        + dx1 * (trial_displacement[node_count + n1] - u_old[node_count + n1])
        + dx2 * (trial_displacement[node_count + n2] - u_old[node_count + n2])
    )
    average_xx = Float64(0.5) * (old_stress[0, element] + trial_stress[0, element])
    average_yy = Float64(0.5) * (old_stress[1, element] + trial_stress[1, element])
    average_zz = Float64(0.5) * (old_stress[2, element] + trial_stress[2, element])
    average_xy = Float64(0.5) * (old_stress[3, element] + trial_stress[3, element])
    total = (
        average_xx * increment_xx
        + average_yy * increment_yy
        + average_xy * increment_xy
    )
    plastic = (
        average_xx * (trial_state[1, element] - old_state[1, element])
        + average_yy * (trial_state[2, element] - old_state[2, element])
        + average_zz * (trial_state[3, element] - old_state[3, element])
        + average_xy * (trial_state[4, element] - old_state[4, element])
    )
    plastic_increment = trial_state[0, element] - old_state[0, element]
    stored = (
        Float64(0.5)
        * hardening_modulus
        * (trial_state[0, element] + old_state[0, element])
        * plastic_increment
    )
    work[0, element] = work[0, element] + total
    work[1, element] = work[1, element] + total - plastic
    work[2, element] = work[2, element] + stored
    work[3, element] = work[3, element] + plastic - stored


@kernel
def _up_strain6(
    node_count: int,
    triangles: IndexField,
    grad: Field64,
    displacement: ScalarArray64,
    out6: Field64,
) -> None:
    element = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n0, n1, n2 = triangles[element, 0], triangles[element, 1], triangles[element, 2]
    dx0, dx1, dx2 = grad[0, element], grad[1, element], grad[2, element]
    dy0, dy1, dy2 = grad[3, element], grad[4, element], grad[5, element]
    out6[0, element] = (
        dx0 * displacement[n0] + dx1 * displacement[n1] + dx2 * displacement[n2]
    )
    out6[1, element] = (
        dy0 * displacement[node_count + n0]
        + dy1 * displacement[node_count + n1]
        + dy2 * displacement[node_count + n2]
    )
    out6[2, element] = Float64(0.0)
    out6[3, element] = (
        dy0 * displacement[n0]
        + dy1 * displacement[n1]
        + dy2 * displacement[n2]
        + dx0 * displacement[node_count + n0]
        + dx1 * displacement[node_count + n1]
        + dx2 * displacement[node_count + n2]
    )
    out6[4, element] = Float64(0.0)
    out6[5, element] = Float64(0.0)


@kernel
def _up_grad4(
    node_count: int,
    triangles: IndexField,
    grad: Field64,
    displacement: ScalarArray64,
    out4: Field64,
) -> None:
    element = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n0, n1, n2 = triangles[element, 0], triangles[element, 1], triangles[element, 2]
    out4[0, element] = (
        grad[0, element] * displacement[n0]
        + grad[1, element] * displacement[n1]
        + grad[2, element] * displacement[n2]
    )
    out4[1, element] = (
        grad[3, element] * displacement[n0]
        + grad[4, element] * displacement[n1]
        + grad[5, element] * displacement[n2]
    )
    out4[2, element] = (
        grad[0, element] * displacement[node_count + n0]
        + grad[1, element] * displacement[node_count + n1]
        + grad[2, element] * displacement[node_count + n2]
    )
    out4[3, element] = (
        grad[3, element] * displacement[node_count + n0]
        + grad[4, element] * displacement[node_count + n1]
        + grad[5, element] * displacement[node_count + n2]
    )


@kernel
def _up_vec_from_s3(
    node_count: int,
    offset: IndexArray,
    links: IndexArray,
    grad: Field64,
    area: ScalarArray64,
    plane_stress: Field64,
    out: ScalarArray64,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    force_x = Float64(0.0)
    force_y = Float64(0.0)
    for ptr in range(offset[i], offset[i + 1]):
        code = links[ptr]
        element = code // 3
        local_node = code - 3 * element
        dx = grad[local_node, element]
        dy = grad[local_node + 3, element]
        element_area = area[element]
        force_x += element_area * (
            dx * plane_stress[0, element] + dy * plane_stress[2, element]
        )
        force_y += element_area * (
            dx * plane_stress[2, element] + dy * plane_stress[1, element]
        )
    out[i] = force_x
    out[node_count + i] = force_y


@kernel
def _init_tol_f64(
    res_sq: ScalarArray64, tol_sq: ScalarArray64, rtol2: Float64, floor_sq: Float64
) -> None:
    val = res_sq[0] * rtol2
    tol_sq[0] = max(floor_sq, val)


def _tri3_geometry(
    nodes: np.ndarray, elements: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute shape gradients (6, L), area (L,) and CSR node->element adjacency."""
    triangles = np.ascontiguousarray(elements, dtype=np.int32)
    coordinates = np.asarray(nodes, dtype=np.float64)
    n_nodes = len(coordinates)
    n_elem = len(triangles)
    x0, x1, x2 = (
        coordinates[triangles[:, 0]],
        coordinates[triangles[:, 1]],
        coordinates[triangles[:, 2]],
    )
    determinant = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (
        x1[:, 1] - x0[:, 1]
    ) * (x2[:, 0] - x0[:, 0])
    if np.any(determinant == 0.0) or not np.isfinite(determinant).all():
        msg = "degenerate tri3 element"
        raise ValueError(msg)
    area = np.abs(determinant) * 0.5
    gradients = np.empty((6, n_elem), dtype=np.float64)
    gradients[0] = (x1[:, 1] - x2[:, 1]) / determinant
    gradients[1] = (x2[:, 1] - x0[:, 1]) / determinant
    gradients[2] = (x0[:, 1] - x1[:, 1]) / determinant
    gradients[3] = (x2[:, 0] - x1[:, 0]) / determinant
    gradients[4] = (x0[:, 0] - x2[:, 0]) / determinant
    gradients[5] = (x1[:, 0] - x0[:, 0]) / determinant

    flat = triangles.ravel()
    counts = np.bincount(flat, minlength=n_nodes)
    offset = np.empty(n_nodes + 1, dtype=np.int32)
    offset[0] = 0
    np.cumsum(counts, out=offset[1:])
    order = np.argsort(flat, kind="stable")
    links = order.astype(np.int32)
    return gradients, area, offset, links


class UnstructuredWarpPlane(_Plane):
    r"""Solve irregular Tri3 meshes in FP64 with preconditioned CG.

    The element strain is :math:`B_e u_e`. Each triangle has constant
    shape gradients, so :math:`K_e=A_e B_e^\mathsf{T} C_e B_e` for area
    :math:`A_e` and tangent :math:`C_e`. The preconditioner combines block
    Jacobi with an optional auxiliary-grid correction.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        elements: np.ndarray,
        young: float,
        poisson: float,
        yield_stress: float,
        hardening: float,
        fixed_mask: np.ndarray,
        *,
        is_eliso: bool = False,
        device: str = "cuda:0",
    ) -> None:
        super().__init__(
            len(nodes),
            len(elements),
            young,
            poisson,
            yield_stress,
            hardening,
            is_eliso,
            device,
            Float64,
        )
        self.has_committed_tangent = False

        grad, area, offset, links = _tri3_geometry(nodes, elements)
        with wp.ScopedDevice(device):
            self.tri = wp.array(
                np.ascontiguousarray(elements, dtype=np.int32), dtype=Int32
            )
            self.grad = wp.array(grad, dtype=Float64)
            self.area = wp.array(area, dtype=Float64)
            self.offset = wp.array(offset, dtype=Int32)
            self.links = wp.array(links, dtype=Int32)
            self.c64 = wp.zeros((6, self.element_count), dtype=Float64)
            self.c_comm = wp.zeros((6, self.element_count), dtype=Float64)
            self.inv_diag = wp.zeros((3, self.node_count), dtype=Float64)
            self.x64, self.r64, self.p64, self.ap64, self.z64 = self._cg_vectors
            self.cg_graph: Any = None
            degree = int(np.diff(offset).max())
            self.packed = (
                self._use_tiled
                and self.node_count >= _PACKED_MIN_NODES
                and degree <= _PACKED_MAX_DEGREE
            )
            if self.packed:
                shape = (2 * degree + 2, self.node_count)
                self.packed_cols = wp.zeros(shape, dtype=Int32)
                self.packed_blocks = wp.empty(shape, dtype=wp.mat22d)
            self._hybrid_scaled = False
            self.grid = (
                plane_accel.PlaneGrid(nodes, young)
                if self._use_tiled and self.node_count >= _GRID_MIN_NODES
                else None
            )
            self.set_mask(fixed_mask)
            self._build_graph()

    def set_mask(self, fixed_mask: np.ndarray) -> None:
        """Update constrained degrees of freedom for the next solve."""
        free = (~np.asarray(fixed_mask, dtype=bool).ravel()).astype(np.float64)
        self.mask64.assign(free)
        if self.grid is not None:
            self._grid_fixed = np.asarray(fixed_mask, dtype=bool).copy()
            self.grid.set_mask(self._grid_fixed)

    @override
    def _apply_matrix(self) -> None:
        output = [self.mask64, self.p64, self.ap64]
        if self.packed:
            wp.launch_tiled(
                plane_accel.action,
                dim=[self.n_blocks_n],
                inputs=[
                    self.node_count,
                    self.packed_cols,
                    self.packed_blocks,
                    *output,
                    self.pap_partial,
                    self.done,
                ],
                block_dim=_TILE_DIM,
            )
            return
        cells = [
            self.node_count,
            self.offset,
            self.links,
            self.tri,
            self.grad,
            self.area,
            self.c64,
        ]
        if self._use_tiled:
            wp.launch_tiled(
                _up_action_dot_tiled_f64,
                dim=[self.n_blocks_n],
                inputs=[*cells, *output, self.pap_partial, self.done],
                block_dim=_TILE_DIM,
            )
        else:
            self.pap_buckets.zero_()
            wp.launch(
                _up_action_dot_f64,
                self.node_count,
                inputs=[*cells, *output, self.pap_buckets, self.done],
            )

    @override
    def _precondition(self, rho_dst: wp.array[Any]) -> None:
        if self._use_tiled:
            if self.grid is not None:
                self.grid.apply(self)
            else:
                wp.launch_tiled(
                    _up_precond_dot_tiled_f64,
                    dim=[self.n_blocks_n],
                    inputs=[
                        self.node_count,
                        self.r64,
                        self.inv_diag,
                        self.z64,
                        self.rho_partial,
                        self.done,
                    ],
                    block_dim=_TILE_DIM,
                )
            wp.launch_tiled(
                _tile_finish,
                dim=[1],
                inputs=[self.rho_partial, self.n_blocks_n, rho_dst, self.done],
                block_dim=_TILE_DIM,
            )
        else:
            self.rho_buckets.zero_()
            wp.launch(
                _up_precond_dot_f64,
                self.node_count,
                inputs=[
                    self.node_count,
                    self.r64,
                    self.inv_diag,
                    self.z64,
                    self.rho_buckets,
                    self.done,
                ],
            )
            wp.launch(_zero_scalar64, 1, inputs=[rho_dst])
            wp.launch(_finish_sum, _BUCKETS, inputs=[self.rho_buckets, rho_dst])

    def _build_graph(self) -> None:
        if not wp.get_device(self.device).is_cuda:
            return
        with wp.ScopedDevice(self.device):
            self.done.fill_(1)
            self._cg_batch(16)
            wp.synchronize()
            was_gc = gc.isenabled()
            gc.disable()
            try:
                with wp.ScopedCapture(force_module_load=False) as cap:
                    self._cg_batch(16)
                self.cg_graph = cap.graph
            finally:
                if was_gc:
                    gc.enable()
            self.done.zero_()

    def _solve_cg_f64(self, rtol: float, max_cg: int, floor_sq: float = 1e-32) -> int:
        wp.launch(
            _init_tol_f64,
            1,
            inputs=[self.res_sq, self.tol_sq, Float64(rtol * rtol), Float64(floor_sq)],
        )
        if self.packed:
            wp.launch(
                plane_accel.assemble,
                self.node_count,
                inputs=[
                    self.offset,
                    self.links,
                    self.tri,
                    self.grad,
                    self.area,
                    self.c64,
                    self.packed_cols,
                    self.packed_blocks,
                ],
            )
        self.x64.zero_()
        self.done.zero_()
        self.cg_iters.zero_()
        self._precondition(self.rho)
        wp.copy(self.p64, self.z64)
        batches = max(1, (max_cg + 15) // 16)
        for _ in range(batches):
            if self.cg_graph is not None:
                wp.capture_launch(self.cg_graph)
            else:
                self._cg_batch(16)
            if int(self.done.numpy()[0]):
                break
        return int(self.cg_iters.numpy()[0])

    def _dot_res_x64(self) -> float:
        self.res_buckets.zero_()
        wp.launch(
            _dot_res_x64,
            self.dof_count,
            inputs=[
                self.ext_force,
                self.trial_fint,
                self.x64,
                self.mask64,
                self.res_buckets,
            ],
        )
        wp.launch(_zero_scalar64, 1, inputs=[self.res_sq])
        wp.launch(_finish_sum, _BUCKETS, inputs=[self.res_buckets, self.res_sq])
        return float(self.res_sq.numpy()[0])

    def _eval_trial(self, pred_mode: int) -> tuple[bool, float, float]:
        self.bad.zero_()
        if self.point_eval is not None and pred_mode == 0:
            self.point_eval(self._strain6_device(self.trial_u))
        else:
            wp.launch(
                _up_eval_mat,
                self.element_count,
                inputs=[
                    self.node_count,
                    Float64(self.shear_modulus),
                    Float64(self.bulk_modulus),
                    Float64(self.yield_stress),
                    Float64(self.hardening_modulus),
                    self.is_eliso,
                    pred_mode,
                    self.tri,
                    self.grad,
                    self.u,
                    self.trial_u,
                    self.old_stress,
                    self.old_state,
                    self.c_comm,
                    self.trial_stress,
                    self.trial_state,
                    self.c64,
                ],
            )
        self.res_buckets.zero_()
        self.fint_buckets.zero_()
        wp.launch(
            _up_gather_fint_diag,
            self.node_count,
            inputs=[
                self.node_count,
                self.offset,
                self.links,
                self.grad,
                self.area,
                self.trial_stress,
                self.c64,
                self.trial_u,
                self.ext_force,
                self.mask64,
                self.trial_fint,
                self.r64,
                self.inv_diag,
                self.res_buckets,
                self.fint_buckets,
                self.bad,
            ],
        )
        wp.launch(_zero_scalar64, 1, inputs=[self.res_sq])
        wp.launch(_zero_scalar64, 1, inputs=[self.fint_sq])
        wp.launch(_finish_sum, _BUCKETS, inputs=[self.res_buckets, self.res_sq])
        wp.launch(_finish_sum, _BUCKETS, inputs=[self.fint_buckets, self.fint_sq])
        err, force_scale = force_error(
            float(self.res_sq.numpy()[0]),
            float(self.fint_sq.numpy()[0]),
            self.force_scale,
        )
        if int(self.bad.numpy()[0]) or not np.isfinite(err):
            return False, float("inf"), force_scale
        return True, err, force_scale

    def _line_search_step(
        self, last_err: float, tol_nr: float, w0: float
    ) -> tuple[bool, float, float]:
        def evaluate(step: float) -> tuple[bool, float, float]:
            wp.launch(
                _set_trial_f64,
                self.dof_count,
                inputs=[
                    self._u_prev,
                    self.x64,
                    self.mask64,
                    Float64(step),
                    self.trial_u,
                ],
            )
            return self._eval_trial(0)

        return search_direction(evaluate, self._dot_res_x64, last_err, tol_nr, w0)

    def advance(
        self,
        *,
        ext_force: np.ndarray | None,
        u_bc: np.ndarray | None,
        tol_nr: float,
        max_subiter: int,
        cg_rtol: float = 1e-10,
    ) -> tuple[bool, int, int, float]:
        """Run Newton corrections without committing the trial history."""
        with wp.ScopedDevice(self.device):
            if ext_force is not None:
                self.ext_force.assign(np.ascontiguousarray(ext_force, dtype=np.float64))
            else:
                self.ext_force.zero_()
            has_bc = 0
            if u_bc is not None:
                self.u_bc.assign(np.ascontiguousarray(u_bc, dtype=np.float64))
                has_bc = 1
            wp.launch(
                _sp_apply_bc,
                self.dof_count,
                inputs=[self.u, self.trial_u, self.u_bc, self.mask64, has_bc],
            )
            total_cg = 0
            max_cg = max(512, 4 * self.node_count)

            if has_bc != 0 and self.is_eliso == 0:
                pred_mode = 2 if self.has_committed_tangent else 1
            else:
                pred_mode = 0
            ok, last_err, force_scale = self._eval_trial(pred_mode)
            if not ok:
                self.has_trial = False
                return False, 0, total_cg, float("inf")
            if pred_mode == 0 and last_err <= tol_nr:
                self.has_trial = True
                return True, 0, total_cg, last_err

            for iteration in range(max_subiter):
                newton_target = tol_nr * force_scale
                floor_sq = (0.01 * newton_target) ** 2
                total_cg += self._solve_cg_f64(cg_rtol, max_cg, floor_sq=floor_sq)
                if iteration == 0 and pred_mode != 0:
                    wp.launch(
                        _add_f64,
                        self.dof_count,
                        inputs=[self.trial_u, self.x64, self.mask64],
                    )
                    ok, last_err, force_scale = self._eval_trial(0)
                else:
                    w0 = self._dot_res_x64()
                    wp.copy(self._u_prev, self.trial_u)
                    ok, last_err, force_scale = self._line_search_step(
                        last_err, tol_nr, w0
                    )
                if not ok:
                    self.has_trial = False
                    return False, iteration + 1, total_cg, float("inf")
                if last_err <= tol_nr:
                    self.has_trial = True
                    return True, iteration + 1, total_cg, last_err

            self.has_trial = False
            return False, max_subiter, total_cg, last_err

    def commit(self) -> None:
        """Accept the current trial as the starting state for the next increment."""
        if not self.has_trial:
            return
        with wp.ScopedDevice(self.device):
            wp.launch(
                _up_update_work,
                self.element_count,
                inputs=[
                    self.node_count,
                    Float64(self.hardening_modulus),
                    self.tri,
                    self.grad,
                    self.u,
                    self.trial_u,
                    self.old_stress,
                    self.trial_stress,
                    self.old_state,
                    self.trial_state,
                    self.wm,
                ],
            )
            wp.copy(self.u, self.trial_u)
            wp.copy(self.old_stress, self.trial_stress)
            wp.copy(self.old_state, self.trial_state)
            wp.copy(self.fint, self.trial_fint)
            wp.copy(self.c_comm, self.c64)
            self.has_committed_tangent = True
        self.has_trial = False

    @override
    def _strain6_device(self, src: wp.array[Any]) -> wp.array[Any]:
        with wp.ScopedDevice(self.device):
            if self._scratch6 is None:
                self._scratch6 = wp.empty((6, self.element_count), dtype=Float64)
            wp.launch(
                _up_strain6,
                self.element_count,
                inputs=[self.node_count, self.tri, self.grad, src, self._scratch6],
            )
            return self._scratch6

    def hybrid_grad(self, u_host: np.ndarray) -> np.ndarray:
        """Evaluate gradients for a displacement vector supplied by Fedoo."""
        with wp.ScopedDevice(self.device):
            if self._scratch6 is None:
                self._scratch6 = wp.empty((6, self.element_count), dtype=Float64)
            self.x64.assign(np.ascontiguousarray(u_host, dtype=np.float64))
            wp.launch(
                _up_grad4,
                self.element_count,
                inputs=[self.node_count, self.tri, self.grad, self.x64, self._scratch6],
            )
            out4 = self._scratch6[:4].numpy()
            grad = np.zeros((3, 3, self.element_count), dtype=np.float64)
            grad[0, 0] = out4[0]
            grad[0, 1] = out4[1]
            grad[1, 0] = out4[2]
            grad[1, 1] = out4[3]
            return grad

    def hybrid_vector(self, s3_host: np.ndarray) -> np.ndarray:
        """Integrate a host stress field into nodal internal forces."""
        with wp.ScopedDevice(self.device):
            if self._s3 is None:
                self._s3 = wp.empty((3, self.element_count), dtype=Float64)
            self._s3.assign(np.ascontiguousarray(s3_host, dtype=np.float64))
            wp.launch(
                _up_vec_from_s3,
                self.node_count,
                inputs=[
                    self.node_count,
                    self.offset,
                    self.links,
                    self.grad,
                    self.area,
                    self._s3,
                    self.trial_fint,
                ],
            )
            return self.trial_fint.numpy()

    def hybrid_solve(
        self, c6_host: np.ndarray, rhs_host: np.ndarray, rtol: float = 1e-10
    ) -> np.ndarray:
        """Solve a linear correction using the supplied material tangent."""
        rhs_norm = float(np.linalg.norm(rhs_host))
        if not np.isfinite(rhs_norm):
            message = "Nonfinite right-hand side norm in the plane solve"
            raise FloatingPointError(message)
        if rhs_norm == 0.0:
            return np.zeros(self.dof_count, dtype=np.float64)
        with wp.ScopedDevice(self.device):
            # A user-defined law has no known Young modulus at attachment.
            # Scale its coarse correction once from the first axial tangent.
            if self.grid is not None and not self._hybrid_scaled:
                scale = float(np.mean(c6_host[0]))
                if not np.isfinite(scale) or scale <= 0:
                    msg = "PCG requires a positive finite axial stiffness"
                    raise ValueError(msg)
                self.grid.young = scale
                self.grid.set_mask(self._grid_fixed)
                self._hybrid_scaled = True
            self.c64.assign(np.ascontiguousarray(c6_host, dtype=np.float64))
            wp.launch(
                _up_build_diag_only,
                self.node_count,
                inputs=[
                    self.node_count,
                    self.offset,
                    self.links,
                    self.grad,
                    self.area,
                    self.c64,
                    self.mask64,
                    self.inv_diag,
                ],
            )
            self.r64.assign(np.ascontiguousarray(rhs_host, dtype=np.float64))
            self.res_sq.fill_(rhs_norm * rhs_norm)
            self._solve_cg_f64(rtol, max(512, 4 * self.node_count))
            return self.x64.numpy()
