"""Mixed CUDA-graph CG with structured or sparse block matrices."""

from __future__ import annotations

import gc
import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from warp.sparse import bsr_set_from_mapped_values, bsr_set_from_triplets, bsr_zeros

from ._typing import kernel, override

Float32: Any = wp.float32
Float64: Any = wp.float64
Vector3F: Any = wp.vec3f
Vector3D: Any = wp.vec3d
Matrix3F: Any = wp.mat33f
Matrix3D: Any = wp.mat33d
_TILE_DIM = 256
_STENCIL_SLOTS = 27
_DIAG_SLOT = 13
_HEX8_NODES = 8
_HEX8_PAIRS = 36
_CG_BATCH = 10
_CG_CHECK_STRIDE = 5
_WARMED_DEVICES: set[tuple[str, str]] = set()

if TYPE_CHECKING:
    IndexArray = IndexField = ScalarArray32 = ScalarArray64 = ScalarField32 = (
        ScalarField64
    ) = ScalarField3D32 = VectorArray3F = VectorArray3D = VectorField2D3F = (
        VectorField3D
    ) = MatrixArray3F = MatrixArray3D = Any
else:
    IndexArray = wp.array[wp.int32]
    IndexField = wp.array2d[wp.int32]
    ScalarArray32 = wp.array[Float32]
    ScalarArray64 = wp.array[Float64]
    ScalarField32 = wp.array2d[Float32]
    ScalarField64 = wp.array2d[Float64]
    ScalarField3D32 = wp.array3d[Float32]
    VectorArray3F = wp.array[Vector3F]
    VectorArray3D = wp.array[Vector3D]
    VectorField2D3F = wp.array2d[Vector3F]
    VectorField3D = wp.array3d[Vector3D]
    MatrixArray3F = wp.array[Matrix3F]
    MatrixArray3D = wp.array[Matrix3D]


def _upper_pairs(width: int) -> tuple[np.ndarray, np.ndarray]:
    row_idx = []
    col_idx = []
    for a in range(width):
        for b in range(a, width):
            row_idx.append(a)
            col_idx.append(b)
    return np.array(row_idx, dtype=np.int32), np.array(col_idx, dtype=np.int32)


def structured_hex8_colors(side: int, elements: np.ndarray) -> list[np.ndarray] | None:
    """Return eight node-disjoint Hex8 element lists on a regular cube, or None."""
    cells_per_side = side - 1
    if (
        side < 3
        or elements.ndim != 2
        or elements.shape != (cells_per_side**3, _HEX8_NODES)
    ):
        return None
    elem_x = elements % side
    elem_y = (elements // side) % side
    elem_z = elements // (side * side)
    min_x, max_x = elem_x.min(axis=1), elem_x.max(axis=1)
    min_y, max_y = elem_y.min(axis=1), elem_y.max(axis=1)
    min_z, max_z = elem_z.min(axis=1), elem_z.max(axis=1)
    if not (
        np.all(max_x - min_x == 1)
        and np.all(max_y - min_y == 1)
        and np.all(max_z - min_z == 1)
    ):
        return None
    cell_ids = min_x + cells_per_side * (min_y + cells_per_side * min_z)
    if (
        cell_ids.min() < 0
        or cell_ids.max() >= len(elements)
        or not np.all(np.bincount(cell_ids, minlength=len(elements)) == 1)
    ):
        return None
    color = (min_x & 1) | ((min_y & 1) << 1) | ((min_z & 1) << 2)
    return [np.flatnonzero(color == c).astype(np.int32) for c in range(8)]


@wp.func
def _stencil_slot(u: int, v: int, side: int) -> int:
    side2 = side * side
    ux = u % side
    uy = (u // side) % side
    uz = u // side2
    vx = v % side
    vy = (v // side) % side
    vz = v // side2
    return (vx - ux + 1) + 3 * (vy - uy + 1) + 9 * (vz - uz + 1)


@kernel
def _stencil_assemble_sym21(
    side: int,
    element_count: int,
    color_elems: IndexArray,
    pair_a: IndexArray,
    pair_b: IndexArray,
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField64,
    uniform_grad: VectorField2D3F,
    uniform_weight: ScalarArray32,
    use_uniform: int,
    free32: VectorArray3F,
    tang21: ScalarField64,
    k_stencil: ScalarField3D32,
) -> None:
    """Assemble symmetric 6x6 Voigt tangents into a 27-point planar FP32 stencil."""
    idx, pair = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element = color_elems[idx]
    local_a = pair_a[pair]
    local_b = pair_b[pair]
    u = cells[element, local_a]
    v = cells[element, local_b]
    mask_u = free32[u]
    mask_v = free32[v]
    if (
        mask_u[0] == Float32(0.0)
        and mask_u[1] == Float32(0.0)
        and mask_u[2] == Float32(0.0)
    ) or (
        mask_v[0] == Float32(0.0)
        and mask_v[1] == Float32(0.0)
        and mask_v[2] == Float32(0.0)
    ):
        return

    k00 = Float32(0.0)
    k01 = Float32(0.0)
    k02 = Float32(0.0)
    k10 = Float32(0.0)
    k11 = Float32(0.0)
    k12 = Float32(0.0)
    k20 = Float32(0.0)
    k21 = Float32(0.0)
    k22 = Float32(0.0)

    quadrature_count = weight.shape[1]
    for q in range(quadrature_count):
        point = q * element_count + element
        if use_uniform != 0:
            w = uniform_weight[q]
            ga = uniform_grad[q, local_a]
            gb = uniform_grad[q, local_b]
            gx, gy, gz = ga[0], ga[1], ga[2]
            hx, hy, hz = gb[0], gb[1], gb[2]
        else:
            w = Float32(weight[element, q])
            gad = grad[element, q, local_a]
            gbd = grad[element, q, local_b]
            gx, gy, gz = Float32(gad[0]), Float32(gad[1]), Float32(gad[2])
            hx, hy, hz = Float32(gbd[0]), Float32(gbd[1]), Float32(gbd[2])

        c00 = Float32(tang21[point, 0])
        c01 = Float32(tang21[point, 1])
        c02 = Float32(tang21[point, 2])
        c03 = Float32(tang21[point, 3])
        c04 = Float32(tang21[point, 4])
        c05 = Float32(tang21[point, 5])
        c11 = Float32(tang21[point, 6])
        c12 = Float32(tang21[point, 7])
        c13 = Float32(tang21[point, 8])
        c14 = Float32(tang21[point, 9])
        c15 = Float32(tang21[point, 10])
        c22 = Float32(tang21[point, 11])
        c23 = Float32(tang21[point, 12])
        c24 = Float32(tang21[point, 13])
        c25 = Float32(tang21[point, 14])
        c33 = Float32(tang21[point, 15])
        c34 = Float32(tang21[point, 16])
        c35 = Float32(tang21[point, 17])
        c44 = Float32(tang21[point, 18])
        c45 = Float32(tang21[point, 19])
        c55 = Float32(tang21[point, 20])

        # Column 0 of C * B_b: B_b[:, 0] = [hx, 0, 0, hy, hz, 0]
        t0 = c00 * hx + c03 * hy + c04 * hz
        t1 = c01 * hx + c13 * hy + c14 * hz
        t2 = c02 * hx + c23 * hy + c24 * hz
        t3 = c03 * hx + c33 * hy + c34 * hz
        t4 = c04 * hx + c34 * hy + c44 * hz
        t5 = c05 * hx + c35 * hy + c45 * hz
        k00 += w * (gx * t0 + gy * t3 + gz * t4)
        k10 += w * (gy * t1 + gx * t3 + gz * t5)
        k20 += w * (gz * t2 + gx * t4 + gy * t5)

        # Column 1 of C * B_b: B_b[:, 1] = [0, hy, 0, hx, 0, hz]
        t0 = c01 * hy + c03 * hx + c05 * hz
        t1 = c11 * hy + c13 * hx + c15 * hz
        t2 = c12 * hy + c23 * hx + c25 * hz
        t3 = c13 * hy + c33 * hx + c35 * hz
        t4 = c14 * hy + c34 * hx + c45 * hz
        t5 = c15 * hy + c35 * hx + c55 * hz
        k01 += w * (gx * t0 + gy * t3 + gz * t4)
        k11 += w * (gy * t1 + gx * t3 + gz * t5)
        k21 += w * (gz * t2 + gx * t4 + gy * t5)

        # Column 2 of C * B_b: B_b[:, 2] = [0, 0, hz, 0, hx, hy]
        t0 = c02 * hz + c04 * hx + c05 * hy
        t1 = c12 * hz + c14 * hx + c15 * hy
        t2 = c22 * hz + c24 * hx + c25 * hy
        t3 = c23 * hz + c34 * hx + c35 * hy
        t4 = c24 * hz + c44 * hx + c45 * hy
        t5 = c25 * hz + c45 * hx + c55 * hy
        k02 += w * (gx * t0 + gy * t3 + gz * t4)
        k12 += w * (gy * t1 + gx * t3 + gz * t5)
        k22 += w * (gz * t2 + gx * t4 + gy * t5)

    k00 *= mask_u[0] * mask_v[0]
    k01 *= mask_u[0] * mask_v[1]
    k02 *= mask_u[0] * mask_v[2]
    k10 *= mask_u[1] * mask_v[0]
    k11 *= mask_u[1] * mask_v[1]
    k12 *= mask_u[1] * mask_v[2]
    k20 *= mask_u[2] * mask_v[0]
    k21 *= mask_u[2] * mask_v[1]
    k22 *= mask_u[2] * mask_v[2]

    slot_uv = _stencil_slot(u, v, side)
    k_stencil[slot_uv, 0, u] = k_stencil[slot_uv, 0, u] + k00
    k_stencil[slot_uv, 1, u] = k_stencil[slot_uv, 1, u] + k01
    k_stencil[slot_uv, 2, u] = k_stencil[slot_uv, 2, u] + k02
    k_stencil[slot_uv, 3, u] = k_stencil[slot_uv, 3, u] + k10
    k_stencil[slot_uv, 4, u] = k_stencil[slot_uv, 4, u] + k11
    k_stencil[slot_uv, 5, u] = k_stencil[slot_uv, 5, u] + k12
    k_stencil[slot_uv, 6, u] = k_stencil[slot_uv, 6, u] + k20
    k_stencil[slot_uv, 7, u] = k_stencil[slot_uv, 7, u] + k21
    k_stencil[slot_uv, 8, u] = k_stencil[slot_uv, 8, u] + k22

    if local_a < local_b:
        slot_vu = 26 - slot_uv
        k_stencil[slot_vu, 0, v] = k_stencil[slot_vu, 0, v] + k00
        k_stencil[slot_vu, 1, v] = k_stencil[slot_vu, 1, v] + k10
        k_stencil[slot_vu, 2, v] = k_stencil[slot_vu, 2, v] + k20
        k_stencil[slot_vu, 3, v] = k_stencil[slot_vu, 3, v] + k01
        k_stencil[slot_vu, 4, v] = k_stencil[slot_vu, 4, v] + k11
        k_stencil[slot_vu, 5, v] = k_stencil[slot_vu, 5, v] + k21
        k_stencil[slot_vu, 6, v] = k_stencil[slot_vu, 6, v] + k02
        k_stencil[slot_vu, 7, v] = k_stencil[slot_vu, 7, v] + k12
        k_stencil[slot_vu, 8, v] = k_stencil[slot_vu, 8, v] + k22


@kernel
def _stencil_assemble_gen81(
    side: int,
    element_count: int,
    color_elems: IndexArray,
    pair_a: IndexArray,
    pair_b: IndexArray,
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField64,
    free32: VectorArray3F,
    full_tangent: ScalarField64,
    k_stencil: ScalarField3D32,
) -> None:
    """Assemble symmetric 9x9 finite-strain tangents into the 27-point stencil."""
    idx, pair = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element = color_elems[idx]
    local_a = pair_a[pair]
    local_b = pair_b[pair]
    u = cells[element, local_a]
    v = cells[element, local_b]
    mask_u = free32[u]
    mask_v = free32[v]
    if (
        mask_u[0] == Float32(0.0)
        and mask_u[1] == Float32(0.0)
        and mask_u[2] == Float32(0.0)
    ) or (
        mask_v[0] == Float32(0.0)
        and mask_v[1] == Float32(0.0)
        and mask_v[2] == Float32(0.0)
    ):
        return

    block = Matrix3F()
    quadrature_count = weight.shape[1]
    for q in range(quadrature_count):
        point = q * element_count + element
        w = Float32(weight[element, q])
        ga = grad[element, q, local_a]
        gb = grad[element, q, local_b]
        for row in range(3):
            if mask_u[row] == Float32(0.0):
                continue
            for col in range(3):
                if mask_v[col] == Float32(0.0):
                    continue
                entry = Float64(0.0)
                for k in range(3):
                    row9 = 3 * row + k
                    for l_idx in range(3):
                        col9 = 3 * col + l_idx
                        entry += (
                            ga[k] * full_tangent[point, 9 * row9 + col9] * gb[l_idx]
                        )
                block[row, col] = block[row, col] + w * Float32(entry)

    slot_uv = _stencil_slot(u, v, side)
    for row in range(3):
        for col in range(3):
            c = 3 * row + col
            k_stencil[slot_uv, c, u] = k_stencil[slot_uv, c, u] + block[row, col]
    if local_a < local_b:
        slot_vu = 26 - slot_uv
        for row in range(3):
            for col in range(3):
                c = 3 * row + col
                k_stencil[slot_vu, c, v] = k_stencil[slot_vu, c, v] + block[col, row]


@kernel
def _stencil_assemble_iso(
    side: int,
    color_elems: IndexArray,
    pair_a: IndexArray,
    pair_b: IndexArray,
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField64,
    free32: VectorArray3F,
    bulk: Float32,
    shear: Float32,
    k_stencil: ScalarField3D32,
) -> None:
    """Assemble isotropic elastic stiffness into the 27-point planar FP32 stencil."""
    idx, pair = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element = color_elems[idx]
    local_a = pair_a[pair]
    local_b = pair_b[pair]
    u = cells[element, local_a]
    v = cells[element, local_b]
    mask_u = free32[u]
    mask_v = free32[v]
    if (
        mask_u[0] == Float32(0.0)
        and mask_u[1] == Float32(0.0)
        and mask_u[2] == Float32(0.0)
    ) or (
        mask_v[0] == Float32(0.0)
        and mask_v[1] == Float32(0.0)
        and mask_v[2] == Float32(0.0)
    ):
        return

    lame = bulk - Float32(2.0) * shear / Float32(3.0)
    block = Matrix3F()
    quadrature_count = weight.shape[1]
    for q in range(quadrature_count):
        w = Float32(weight[element, q])
        ga = grad[element, q, local_a]
        gb = grad[element, q, local_b]
        gx, gy, gz = Float32(ga[0]), Float32(ga[1]), Float32(ga[2])
        hx, hy, hz = Float32(gb[0]), Float32(gb[1]), Float32(gb[2])
        dot_gh = gx * hx + gy * hy + gz * hz
        g = Vector3F(gx, gy, gz)
        h = Vector3F(hx, hy, hz)
        for row in range(3):
            if mask_u[row] == Float32(0.0):
                continue
            for col in range(3):
                if mask_v[col] == Float32(0.0):
                    continue
                val = lame * g[row] * h[col] + shear * (
                    g[col] * h[row] + (dot_gh if row == col else Float32(0.0))
                )
                block[row, col] = block[row, col] + w * val

    slot_uv = _stencil_slot(u, v, side)
    for row in range(3):
        for col in range(3):
            c = 3 * row + col
            k_stencil[slot_uv, c, u] = k_stencil[slot_uv, c, u] + block[row, col]
    if local_a < local_b:
        slot_vu = 26 - slot_uv
        for row in range(3):
            for col in range(3):
                c = 3 * row + col
                k_stencil[slot_vu, c, v] = k_stencil[slot_vu, c, v] + block[col, row]


@kernel
def _stencil_finalize_diag(
    free32: VectorArray3F,
    k_stencil: ScalarField3D32,
    diag_vec: VectorArray3F,
    inv_diag3: MatrixArray3F,
) -> None:
    """Apply unit diagonal on constrained DOFs and invert each 3x3 diagonal block."""
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fm = free32[i]
    zero = Float32(0.0)
    one = Float32(1.0)
    if fm[0] == zero:
        k_stencil[_DIAG_SLOT, 0, i] = one
    if fm[1] == zero:
        k_stencil[_DIAG_SLOT, 4, i] = one
    if fm[2] == zero:
        k_stencil[_DIAG_SLOT, 8, i] = one
    d00 = k_stencil[_DIAG_SLOT, 0, i]
    d01 = k_stencil[_DIAG_SLOT, 1, i]
    d02 = k_stencil[_DIAG_SLOT, 2, i]
    d10 = k_stencil[_DIAG_SLOT, 3, i]
    d11 = k_stencil[_DIAG_SLOT, 4, i]
    d12 = k_stencil[_DIAG_SLOT, 5, i]
    d20 = k_stencil[_DIAG_SLOT, 6, i]
    d21 = k_stencil[_DIAG_SLOT, 7, i]
    d22 = k_stencil[_DIAG_SLOT, 8, i]
    diag_vec[i] = Vector3F(
        d00 if fm[0] != zero else zero,
        d11 if fm[1] != zero else zero,
        d22 if fm[2] != zero else zero,
    )
    d_mat = Matrix3F(d00, d01, d02, d10, d11, d12, d20, d21, d22)
    det = wp.determinant(d_mat)
    scale = d00 * d11 * d22
    if det > Float32(1e-18) * scale and d00 > zero and d11 > zero and d22 > zero:
        inv_diag3[i] = wp.inverse(d_mat)
    else:
        inv_diag3[i] = Matrix3F(
            (one / d00) if d00 > zero else one,
            zero,
            zero,
            zero,
            (one / d11) if d11 > zero else one,
            zero,
            zero,
            zero,
            (one / d22) if d22 > zero else one,
        )


@kernel
def _restrict_diag_f32(
    coarse_side: int,
    fine_diag: VectorArray3F,
    coarse_mask: VectorArray3F,
    coarse_diag: VectorArray3F,
    coarse_inv: VectorArray3F,
) -> None:
    """Restrict diagonal energy scaling to a coarse grid level."""
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fine_side = 2 * coarse_side - 1
    x = 2 * (i % coarse_side)
    y = 2 * ((i // coarse_side) % coarse_side)
    z = 2 * (i // (coarse_side * coarse_side))
    acc = Vector3F()
    for k in range(27):
        ox = k % 3 - 1
        oy = (k // 3) % 3 - 1
        oz = k // 9 - 1
        if (
            x + ox >= 0
            and x + ox < fine_side
            and y + oy >= 0
            and y + oy < fine_side
            and z + oz >= 0
            and z + oz < fine_side
        ):
            w = (2 - wp.abs(ox)) * (2 - wp.abs(oy)) * (2 - wp.abs(oz))
            acc += fine_diag[x + ox + fine_side * (y + oy + fine_side * (z + oz))] * (
                Float32(w) * Float32(0.03125)
            )
    coarse_diag[i] = acc
    m = coarse_mask[i]
    zero = Float32(0.0)
    one = Float32(1.0)
    coarse_inv[i] = Vector3F(
        (one / acc[0]) if (m[0] != zero and acc[0] > zero) else zero,
        (one / acc[1]) if (m[1] != zero and acc[1] > zero) else zero,
        (one / acc[2]) if (m[2] != zero and acc[2] > zero) else zero,
    )


@kernel
def _tile_finish_f64(
    partial: ScalarArray64, n_blocks: int, out: ScalarArray64, done: IndexArray
) -> None:
    if done[0] != 0:
        return
    _bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    subtotal = Float64(0.0)
    k = tid
    while k < n_blocks:
        subtotal += partial[k]
        k += _TILE_DIM
    tile_sum = wp.tile_sum(wp.tile(subtotal))
    wp.tile_store(out, tile_sum, offset=0)  # ty: ignore[no-matching-overload]


@kernel
def _norm_sq_vec3d_tiled(
    node_count: int,
    vec: VectorArray3D,
    free: VectorArray3D,
    partial: ScalarArray64,
) -> None:
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    val = Float64(0.0)
    if i < node_count:
        v = wp.cw_mul(vec[i], free[i])
        val = wp.dot(v, v)
    wp.tile_store(partial, wp.tile_sum(wp.tile(val)), offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _scale_rhs_to_f32(
    rhs64: VectorArray3D,
    free: VectorArray3D,
    norm_sq: ScalarArray64,
    rhs_scale: ScalarArray64,
    r32: VectorArray3F,
    x32: VectorArray3F,
    done: IndexArray,
    cg_iters: IndexArray,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    sq = norm_sq[0]
    scale = wp.sqrt(sq) if (sq > Float64(0.0) and wp.isfinite(sq)) else Float64(0.0)
    if i == 0:
        rhs_scale[0] = scale if wp.isfinite(sq) else sq
        cg_iters[0] = 0
        done[0] = 0 if scale > Float64(0.0) else 1
    x32[i] = Vector3F()
    if scale > Float64(0.0):
        inv = Float64(1.0) / scale
        v = wp.cw_mul(rhs64[i], free[i]) * inv
        r32[i] = Vector3F(Float32(v[0]), Float32(v[1]), Float32(v[2]))
    else:
        r32[i] = Vector3F()


@kernel
def _init_cg_tol(
    rhs_scale: ScalarArray64,
    rtol: Float64,
    abs_tol: Float64,
    tol_sq: ScalarArray64,
    done: IndexArray,
) -> None:
    scale = rhs_scale[0]
    if not wp.isfinite(scale):
        done[0] = -1
        return
    if scale <= Float64(0.0):
        tol_sq[0] = Float64(0.0)
        done[0] = 1
        return
    rel = max(rtol, abs_tol / scale)
    if rel >= Float64(1.0):
        tol_sq[0] = Float64(1.0)
        done[0] = 1
    else:
        tol_sq[0] = rel * rel


@kernel
def _stencil_action_dot_f32(
    side: int,
    node_count: int,
    k_stencil: ScalarField3D32,
    free32: VectorArray3F,
    direction: VectorArray3F,
    matrix_product: VectorArray3F,
    pap_partial: ScalarArray64,
    done: IndexArray,
) -> None:
    """Apply the 27-point planar FP32 stencil and accumulate p . (K p) in FP64."""
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = Float64(0.0)
    if i < node_count:
        side2 = side * side
        ix = i % side
        iy = (i // side) % side
        iz = i // side2
        p_i = direction[i]
        fm = free32[i]
        ax = Float32(0.0)
        ay = Float32(0.0)
        az = Float32(0.0)
        if fm[0] != Float32(0.0) or fm[1] != Float32(0.0) or fm[2] != Float32(0.0):
            for slot in range(_STENCIL_SLOTS):
                dx = slot % 3 - 1
                dy = (slot // 3) % 3 - 1
                dz = slot // 9 - 1
                nx = ix + dx
                ny = iy + dy
                nz = iz + dz
                if (
                    nx >= 0
                    and nx < side
                    and ny >= 0
                    and ny < side
                    and nz >= 0
                    and nz < side
                ):
                    j = i + dx + side * dy + side2 * dz
                    pj = direction[j]
                    vx, vy, vz = pj[0], pj[1], pj[2]
                    ax += (
                        k_stencil[slot, 0, i] * vx
                        + k_stencil[slot, 1, i] * vy
                        + k_stencil[slot, 2, i] * vz
                    )
                    ay += (
                        k_stencil[slot, 3, i] * vx
                        + k_stencil[slot, 4, i] * vy
                        + k_stencil[slot, 5, i] * vz
                    )
                    az += (
                        k_stencil[slot, 6, i] * vx
                        + k_stencil[slot, 7, i] * vy
                        + k_stencil[slot, 8, i] * vz
                    )
        out_x = ax if fm[0] != Float32(0.0) else p_i[0]
        out_y = ay if fm[1] != Float32(0.0) else p_i[1]
        out_z = az if fm[2] != Float32(0.0) else p_i[2]
        matrix_product[i] = Vector3F(out_x, out_y, out_z)
        dot = (
            Float64(p_i[0]) * Float64(out_x)
            + Float64(p_i[1]) * Float64(out_y)
            + Float64(p_i[2]) * Float64(out_z)
        )
    wp.tile_store(pap_partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _cg_step_tiled_f32(
    node_count: int,
    residual: VectorArray3F,
    matrix_product: VectorArray3F,
    rho: ScalarArray64,
    pap: ScalarArray64,
    err_partial: ScalarArray64,
    inverse: MatrixArray3F,
    preconditioned: VectorArray3F,
    rho_partial: ScalarArray64,
    groups: IndexArray,
    coarse: VectorArray3F,
    compute_err: int,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    val = Float64(0.0)
    dot = Float64(0.0)
    if i < node_count:
        denom = pap[0]
        if denom > Float64(0.0):
            alpha = Float32(rho[0] / denom)
            r_new = residual[i] - alpha * matrix_product[i]
            residual[i] = r_new
        else:
            # A stalled step must report the residual it left behind.
            r_new = residual[i]
        if inverse:
            z = inverse[i] * r_new
            preconditioned[i] = z
            for j in range(3):
                dot += Float64(r_new[j]) * Float64(z[j])
        if groups:
            group = groups[i]
            if group >= 0:
                wp.atomic_add(coarse, group, r_new)
        if compute_err != 0:
            val = (
                Float64(r_new[0]) * Float64(r_new[0])
                + Float64(r_new[1]) * Float64(r_new[1])
                + Float64(r_new[2]) * Float64(r_new[2])
            )
    if inverse:
        wp.tile_store(rho_partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]
    if compute_err != 0:
        wp.tile_store(err_partial, wp.tile_sum(wp.tile(val)), offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _bpx_restrict_f32(
    coarse_side: int,
    fine: VectorArray3F,
    coarse: VectorArray3F,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fine_side = 2 * coarse_side - 1
    x = 2 * (i % coarse_side)
    y = 2 * ((i // coarse_side) % coarse_side)
    z = 2 * (i // (coarse_side * coarse_side))
    acc = Vector3F()
    for k in range(27):
        ox = k % 3 - 1
        oy = (k // 3) % 3 - 1
        oz = k // 9 - 1
        if (
            x + ox >= 0
            and x + ox < fine_side
            and y + oy >= 0
            and y + oy < fine_side
            and z + oz >= 0
            and z + oz < fine_side
        ):
            w = (2 - wp.abs(ox)) * (2 - wp.abs(oy)) * (2 - wp.abs(oz))
            acc += fine[x + ox + fine_side * (y + oy + fine_side * (z + oz))] * (
                Float32(w) * Float32(0.125)
            )
    coarse[i] = acc


@kernel
def _bpx_add_coarse_f32(
    fine_side: int,
    inv_diag: VectorArray3F,
    rhs: VectorArray3F,
    coarse: VectorArray3F,
    dst: VectorArray3F,
    last: int,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    corr = wp.cw_mul(rhs[i], inv_diag[i])
    if last == 0:
        coarse_side = (fine_side + 1) // 2
        x = i % fine_side
        y = (i // fine_side) % fine_side
        z = i // (fine_side * fine_side)
        base = x // 2 + coarse_side * (y // 2 + coarse_side * (z // 2))
        dx = x % 2
        dy = (y % 2) * coarse_side
        dz = (z % 2) * coarse_side * coarse_side
        cs = (
            coarse[base]
            + coarse[base + dx]
            + coarse[base + dy]
            + coarse[base + dx + dy]
        )
        base += dz
        cs += (
            coarse[base]
            + coarse[base + dx]
            + coarse[base + dy]
            + coarse[base + dx + dy]
        )
        corr += Float32(0.125) * cs
    dst[i] = corr


@kernel
def _bpx_finish_dot_tiled_f32(
    fine_side: int,
    node_count: int,
    inv_diag3: MatrixArray3F,
    free32: VectorArray3F,
    rhs: VectorArray3F,
    coarse: VectorArray3F,
    w_coarse: Float32,
    z_out: VectorArray3F,
    rho_partial: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = Float64(0.0)
    if i < node_count:
        coarse_side = (fine_side + 1) // 2
        x = i % fine_side
        y = (i // fine_side) % fine_side
        z = i // (fine_side * fine_side)
        base = x // 2 + coarse_side * (y // 2 + coarse_side * (z // 2))
        dx = x % 2
        dy = (y % 2) * coarse_side
        dz = (z % 2) * coarse_side * coarse_side
        cs = (
            coarse[base]
            + coarse[base + dx]
            + coarse[base + dy]
            + coarse[base + dx + dy]
        )
        base += dz
        cs += (
            coarse[base]
            + coarse[base + dx]
            + coarse[base + dy]
            + coarse[base + dx + dy]
        )
        r_i = rhs[i]
        z_i = wp.cw_mul(
            inv_diag3[i] * r_i + (w_coarse * Float32(0.125)) * cs, free32[i]
        )
        z_out[i] = z_i
        dot = (
            Float64(r_i[0]) * Float64(z_i[0])
            + Float64(r_i[1]) * Float64(z_i[1])
            + Float64(r_i[2]) * Float64(z_i[2])
        )
    wp.tile_store(rho_partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _cg_copy_p_f32(z: VectorArray3F, p: VectorArray3F, done: IndexArray) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    p[i] = z[i]


@kernel
def _cg_dir_x_f32(
    solution: VectorArray3F,
    direction: VectorArray3F,
    preconditioned: VectorArray3F,
    next_rho: ScalarArray64,
    rho: ScalarArray64,
    pap: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    denom = pap[0]
    prev_rho = rho[0]
    if denom <= Float64(0.0):
        return
    p_i = direction[i]
    alpha = Float32(prev_rho / denom)
    solution[i] = solution[i] + alpha * p_i
    beta = Float32(next_rho[0] / prev_rho) if prev_rho > Float64(0.0) else Float32(0.0)
    direction[i] = preconditioned[i] + beta * p_i


@kernel
def _cg_check_f64(
    err_sq: ScalarArray64,
    tol_sq: ScalarArray64,
    pap: ScalarArray64,
    next_rho: ScalarArray64,
    done: IndexArray,
    iters: IndexArray,
    stride: int,
) -> None:
    if done[0] != 0:
        return
    iters[0] = iters[0] + stride
    if err_sq[0] <= tol_sq[0]:
        done[0] = 1
    elif (
        pap[0] <= Float64(0.0)
        or not wp.isfinite(pap[0])
        or next_rho[0] <= Float64(0.0)
        or not wp.isfinite(err_sq[0])
        or not wp.isfinite(next_rho[0])
    ):
        done[0] = -1


@kernel
def _unpack_du_f64(
    x32: VectorArray3F,
    free: VectorArray3D,
    rhs_scale: ScalarArray64,
    du64: VectorArray3D,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    scale = rhs_scale[0]
    xi = x32[i]
    du64[i] = wp.cw_mul(
        Vector3D(
            Float64(xi[0]) * scale,
            Float64(xi[1]) * scale,
            Float64(xi[2]) * scale,
        ),
        free[i],
    )


@kernel
def _next_batch(remaining: IndexArray, done: IndexArray) -> None:
    remaining[0] = remaining[0] - 1 if done[0] == 0 else 0


class _GraphCG(ABC):
    """Share rescaling, FP64 reductions, convergence checks and graph replay."""

    device: str
    n_nodes: int

    @abstractmethod
    def _apply_matrix(self) -> None: ...

    @abstractmethod
    def _precondition(self, rho_dst: ScalarArray64) -> None: ...

    groups: IndexArray = None
    coarse: VectorArray3F = None
    _resident = False
    _fuse = False
    inverse: MatrixArray3F

    def _allocate_cg(self) -> None:
        self.n_blocks_n = (self.n_nodes + _TILE_DIM - 1) // _TILE_DIM
        self.x32 = wp.zeros(self.n_nodes, dtype=Vector3F)
        self.r32 = wp.zeros(self.n_nodes, dtype=Vector3F)
        self.p32 = wp.zeros(self.n_nodes, dtype=Vector3F)
        self.z32 = wp.zeros(self.n_nodes, dtype=Vector3F)
        self.ap32 = wp.zeros(self.n_nodes, dtype=Vector3F)

        self.pap_partial = wp.zeros(self.n_blocks_n, dtype=Float64)
        self.rho_partial = wp.zeros(self.n_blocks_n, dtype=Float64)
        self.err_partial = wp.zeros(self.n_blocks_n, dtype=Float64)
        self.norm_partial = wp.zeros(self.n_blocks_n, dtype=Float64)

        self.rho = wp.zeros(1, dtype=Float64)
        self.next_rho = wp.zeros(1, dtype=Float64)
        self.pap = wp.zeros(1, dtype=Float64)
        self.err_sq = wp.zeros(1, dtype=Float64)
        self.tol_sq = wp.zeros(1, dtype=Float64)
        self.norm_sq = wp.zeros(1, dtype=Float64)
        self.rhs_scale = wp.zeros(1, dtype=Float64)
        self.done = wp.zeros(1, dtype=wp.int32)
        self.cg_iters = wp.zeros(1, dtype=wp.int32)
        self.zero_done = wp.zeros(1, dtype=wp.int32)

        self._init_graph: Any = None
        self._batch_graph: Any = None
        self._loop_graph: Any = None
        self._remaining = wp.zeros(1, dtype=wp.int32)
        self._build_graphs()

    def _run_init_unpacked(self) -> None:
        self._precondition(self.rho)
        wp.launch(_cg_copy_p_f32, self.n_nodes, inputs=[self.z32, self.p32, self.done])

    def _run_batch_unpacked(self, batch: int) -> None:
        rho_a, rho_b = self.rho, self.next_rho
        for step in range(1, batch + 1):
            do_check = 1 if (step % _CG_CHECK_STRIDE == 0) else 0
            if self.groups is not None:
                self.coarse.zero_()
            self._apply_matrix()
            wp.launch_tiled(
                _tile_finish_f64,
                dim=[1],
                inputs=[self.pap_partial, self.n_blocks_n, self.pap, self.done],
                block_dim=_TILE_DIM,
            )
            wp.launch_tiled(
                _cg_step_tiled_f32,
                dim=[self.n_blocks_n],
                inputs=[
                    self.n_nodes,
                    self.r32,
                    self.ap32,
                    rho_a,
                    self.pap,
                    self.err_partial,
                    self.inverse if self._fuse else None,
                    self.z32,
                    self.rho_partial,
                    self.groups,
                    self.coarse,
                    do_check,
                    self.done,
                ],
                block_dim=_TILE_DIM,
            )
            if do_check:
                wp.launch_tiled(
                    _tile_finish_f64,
                    dim=[1],
                    inputs=[self.err_partial, self.n_blocks_n, self.err_sq, self.done],
                    block_dim=_TILE_DIM,
                )
            if self._fuse:
                self._finish_rho(rho_b)
            else:
                self._precondition(rho_b)
            wp.launch(
                _cg_dir_x_f32,
                self.n_nodes,
                inputs=[
                    self.x32,
                    self.p32,
                    self.z32,
                    rho_b,
                    rho_a,
                    self.pap,
                    self.done,
                ],
            )
            if do_check:
                wp.launch(
                    _cg_check_f64,
                    1,
                    inputs=[
                        self.err_sq,
                        self.tol_sq,
                        self.pap,
                        rho_b,
                        self.done,
                        self.cg_iters,
                        _CG_CHECK_STRIDE,
                    ],
                )
            rho_a, rho_b = rho_b, rho_a

    def _finish_rho(self, rho_dst: ScalarArray64) -> None:
        wp.launch_tiled(
            _tile_finish_f64,
            dim=[1],
            inputs=[self.rho_partial, self.n_blocks_n, rho_dst, self.done],
            block_dim=_TILE_DIM,
        )

    def _loop_body(self) -> None:
        self._run_batch_unpacked(_CG_BATCH)
        wp.launch(_next_batch, 1, inputs=[self._remaining, self.done])

    def _build_graphs(self) -> None:
        if not wp.get_device(self.device).is_cuda:
            return
        with wp.ScopedDevice(self.device):
            key = (self.device, type(self).__name__)
            if key not in _WARMED_DEVICES:
                self.done.fill_(1)
                self._run_init_unpacked()
                self._run_batch_unpacked(_CG_BATCH)
                wp.synchronize()
                self.done.zero_()
                _WARMED_DEVICES.add(key)
            was_gc = gc.isenabled()
            gc.disable()
            try:
                wp.synchronize()
                with wp.ScopedCapture(force_module_load=False) as cap_init:
                    self._run_init_unpacked()
                self._init_graph = cap_init.graph
                if self._resident and (wp.get_cuda_driver_version() or (0, 0)) >= (
                    12,
                    4,
                ):
                    with wp.ScopedCapture(force_module_load=False) as loop:
                        wp.capture_while(self._remaining, self._loop_body)
                    self._loop_graph = loop.graph
                    return
                with wp.ScopedCapture(force_module_load=False) as cap_batch:
                    self._run_batch_unpacked(_CG_BATCH)
                self._batch_graph = cap_batch.graph
            finally:
                if was_gc:
                    gc.enable()

    def solve(
        self,
        rhs64: VectorArray3D,
        free64: VectorArray3D,
        du64: VectorArray3D,
        *,
        rtol: float = 1e-4,
        abs_tol: float = 0.0,
        maxiter: int = 1000,
    ) -> tuple[int, float]:
        """Solve K du = rhs64 using rescaled FP32 PCG and return (iters, rel_err)."""
        wp.launch_tiled(
            _norm_sq_vec3d_tiled,
            dim=[self.n_blocks_n],
            inputs=[self.n_nodes, rhs64, free64, self.norm_partial],
            block_dim=_TILE_DIM,
        )
        wp.launch_tiled(
            _tile_finish_f64,
            dim=[1],
            inputs=[self.norm_partial, self.n_blocks_n, self.norm_sq, self.zero_done],
            block_dim=_TILE_DIM,
        )
        wp.launch(
            _scale_rhs_to_f32,
            self.n_nodes,
            inputs=[
                rhs64,
                free64,
                self.norm_sq,
                self.rhs_scale,
                self.r32,
                self.x32,
                self.done,
                self.cg_iters,
            ],
        )
        wp.launch(
            _init_cg_tol,
            1,
            inputs=[
                self.rhs_scale,
                Float64(rtol),
                Float64(abs_tol),
                self.tol_sq,
                self.done,
            ],
        )
        status = 0
        batches = max(1, (maxiter + _CG_BATCH - 1) // _CG_BATCH)
        if self._loop_graph is not None:
            self._remaining.fill_(batches)
            wp.capture_launch(self._init_graph)
            wp.capture_launch(self._loop_graph)
            status = int(self.done.numpy()[0])
        elif self._init_graph is not None and self._batch_graph is not None:
            wp.capture_launch(self._init_graph)
            for _ in range(batches):
                wp.capture_launch(self._batch_graph)
                if status := int(self.done.numpy()[0]):
                    break
        else:
            self._run_init_unpacked()
            for _ in range(batches):
                self._run_batch_unpacked(_CG_BATCH)
                if status := int(self.done.numpy()[0]):
                    break
        if status != 1:
            msg = (
                "Mixed CG broke down" if status else "Mixed CG iteration limit reached"
            )
            raise RuntimeError(msg)
        wp.launch(
            _unpack_du_f64,
            self.n_nodes,
            inputs=[self.x32, free64, self.rhs_scale, du64],
        )
        iters = int(self.cg_iters.numpy()[0])
        err_sq = float(self.err_sq.numpy()[0]) if iters > 0 else 0.0
        rel_err = math.sqrt(err_sq) if (0.0 <= err_sq < math.inf) else float("inf")
        return iters, rel_err


class StructuredSolidCG(_GraphCG):
    """Zero-atomic 27-point FP32 stencil assembly and CUDA-graph CG on regular Hex8."""

    def __init__(
        self,
        side: int,
        colors: list[np.ndarray],
        *,
        device: str = "cuda:0",
        w_coarse: float = 0.5,
    ) -> None:
        self.side = side
        self.n_nodes = side**3
        self.device = device
        self.w_coarse = Float32(w_coarse)

        with wp.ScopedDevice(device):
            self.color_elems = [wp.array(c, dtype=wp.int32) for c in colors]
            pair_a, pair_b = _upper_pairs(_HEX8_NODES)
            self.pair_a = wp.array(pair_a, dtype=wp.int32)
            self.pair_b = wp.array(pair_b, dtype=wp.int32)

            self.k_stencil = wp.zeros((_STENCIL_SLOTS, 9, self.n_nodes), dtype=Float32)
            self.inv_diag3 = wp.empty(self.n_nodes, dtype=Matrix3F)
            self.free32 = wp.ones(self.n_nodes, dtype=Vector3F)
            self.uniform_grad = wp.zeros((_HEX8_NODES, _HEX8_NODES), dtype=Vector3F)
            self.uniform_weight = wp.zeros(_HEX8_NODES, dtype=Float32)
            self.use_uniform = 0

            self.levels: list[
                tuple[int, VectorArray3F, VectorArray3F, VectorArray3F, VectorArray3F]
            ] = []
            level_side = side
            while True:
                count = level_side**3
                self.levels.append((
                    level_side,
                    wp.zeros(count, dtype=Vector3F),  # vec
                    wp.zeros(count, dtype=Vector3F),  # diag
                    wp.zeros(count, dtype=Vector3F),  # inv_diag
                    wp.ones(count, dtype=Vector3F),  # mask
                ))
                if level_side <= 3 or level_side % 2 == 0:
                    break
                level_side = (level_side + 1) // 2

            self._allocate_cg()

    @override
    def _apply_matrix(self) -> None:
        wp.launch_tiled(
            _stencil_action_dot_f32,
            dim=[self.n_blocks_n],
            inputs=[
                self.side,
                self.n_nodes,
                self.k_stencil,
                self.free32,
                self.p32,
                self.ap32,
                self.pap_partial,
                self.done,
            ],
            block_dim=_TILE_DIM,
        )

    def set_uniform_geometry(self, grad0: np.ndarray, weight0: np.ndarray) -> None:
        """Cache shared FP32 Hex8 gradients and weights for uniform Cartesian grids."""
        with wp.ScopedDevice(self.device):
            self.uniform_grad.assign(np.ascontiguousarray(grad0, dtype=np.float32))
            self.uniform_weight.assign(np.ascontiguousarray(weight0, dtype=np.float32))
            self.use_uniform = 1

    def set_free_mask(self, free_host: np.ndarray) -> None:
        """Upload fine and coarse boundary masks for the current Dirichlet set."""
        with wp.ScopedDevice(self.device):
            free32_host = np.ascontiguousarray(free_host, dtype=np.float32)
            self.free32.assign(free32_host)
            grid = free32_host.reshape(self.side, self.side, self.side, 3)
            for level_side, _, _, _, mask_arr in self.levels:
                stride = (self.side - 1) // (level_side - 1)
                mask_arr.assign(
                    np.ascontiguousarray(
                        grid[::stride, ::stride, ::stride].reshape(-1, 3)
                    )
                )

    def _finalize_diag_and_levels(self) -> None:
        wp.launch(
            _stencil_finalize_diag,
            self.n_nodes,
            inputs=[self.free32, self.k_stencil, self.levels[0][2], self.inv_diag3],
        )
        for idx in range(1, len(self.levels)):
            level_side, _, diag_c, inv_c, mask_c = self.levels[idx]
            wp.launch(
                _restrict_diag_f32,
                level_side**3,
                inputs=[level_side, self.levels[idx - 1][2], mask_c, diag_c, inv_c],
            )

    def assemble_sym21(
        self,
        cells: IndexField,
        grad: VectorField3D,
        weight: ScalarField64,
        tang21: ScalarField64,
    ) -> None:
        """Assemble the symmetric 21-entry small-strain tangent into the stencil."""
        element_count = cells.shape[0]
        self.k_stencil.zero_()
        for color in self.color_elems:
            if len(color):
                wp.launch(
                    _stencil_assemble_sym21,
                    (len(color), _HEX8_PAIRS),
                    inputs=[
                        self.side,
                        element_count,
                        color,
                        self.pair_a,
                        self.pair_b,
                        cells,
                        grad,
                        weight,
                        self.uniform_grad,
                        self.uniform_weight,
                        self.use_uniform,
                        self.free32,
                        tang21,
                        self.k_stencil,
                    ],
                )
        self._finalize_diag_and_levels()

    def assemble_gen81(
        self,
        cells: IndexField,
        grad: VectorField3D,
        weight: ScalarField64,
        full_tangent: ScalarField64,
    ) -> None:
        """Assemble a symmetric 9x9 finite-strain tangent into the stencil."""
        element_count = cells.shape[0]
        self.k_stencil.zero_()
        for color in self.color_elems:
            if len(color):
                wp.launch(
                    _stencil_assemble_gen81,
                    (len(color), _HEX8_PAIRS),
                    inputs=[
                        self.side,
                        element_count,
                        color,
                        self.pair_a,
                        self.pair_b,
                        cells,
                        grad,
                        weight,
                        self.free32,
                        full_tangent,
                        self.k_stencil,
                    ],
                )
        self._finalize_diag_and_levels()

    def assemble_isotropic(
        self,
        cells: IndexField,
        grad: VectorField3D,
        weight: ScalarField64,
        bulk: float,
        shear: float,
    ) -> None:
        """Assemble an isotropic elastic operator into the stencil."""
        self.k_stencil.zero_()
        for color in self.color_elems:
            if len(color):
                wp.launch(
                    _stencil_assemble_iso,
                    (len(color), _HEX8_PAIRS),
                    inputs=[
                        self.side,
                        color,
                        self.pair_a,
                        self.pair_b,
                        cells,
                        grad,
                        weight,
                        self.free32,
                        Float32(bulk),
                        Float32(shear),
                        self.k_stencil,
                    ],
                )
        self._finalize_diag_and_levels()

    @override
    def _precondition(self, rho_dst: ScalarArray64) -> None:
        fine = self.r32
        for level_side, vec_c, _, _, _ in self.levels[1:]:
            wp.launch(
                _bpx_restrict_f32,
                level_side**3,
                inputs=[level_side, fine, vec_c, self.done],
            )
            fine = vec_c
        for idx in range(len(self.levels) - 1, 0, -1):
            level_side, vec_c, _, inv_c, _ = self.levels[idx]
            wp.launch(
                _bpx_add_coarse_f32,
                level_side**3,
                inputs=[
                    level_side,
                    inv_c,
                    vec_c,
                    fine,
                    vec_c,
                    int(idx == len(self.levels) - 1),
                    self.done,
                ],
            )
            fine = vec_c
        wp.launch_tiled(
            _bpx_finish_dot_tiled_f32,
            dim=[self.n_blocks_n],
            inputs=[
                self.side,
                self.n_nodes,
                self.inv_diag3,
                self.free32,
                self.r32,
                fine,
                self.w_coarse,
                self.z32,
                self.rho_partial,
                self.done,
            ],
            block_dim=_TILE_DIM,
        )
        wp.launch_tiled(
            _tile_finish_f64,
            dim=[1],
            inputs=[self.rho_partial, self.n_blocks_n, rho_dst, self.done],
            block_dim=_TILE_DIM,
        )


_SLICE = 32


@kernel
def _pack_sparse(
    offsets: IndexArray,
    columns: IndexArray,
    blocks: MatrixArray3D,
    slices: IndexArray,
    neighbors: IndexArray,
    coefficients: ScalarField32,
    inverse: MatrixArray3F,
) -> None:
    """Transpose each group of 32 block rows for contiguous warp reads."""
    row = int(wp.tid())  # ty: ignore[invalid-argument-type]
    index = slices[row // _SLICE] + row % _SLICE
    for pos in range(offsets[row], offsets[row + 1]):
        block = blocks[pos]
        neighbors[index] = columns[pos]
        for j in range(3):
            for k in range(3):
                coefficients[3 * j + k, index] = Float32(block[j, k])
        if columns[pos] == row:
            inv = wp.inverse(block)
            diagonal = Matrix3F()
            for j in range(3):
                for k in range(3):
                    diagonal[j, k] = Float32(inv[j, k])  # ty: ignore[not-subscriptable]  # Warp matrix overload.
            inverse[row] = diagonal
        index += _SLICE


@kernel
def _sparse_action_dot(
    node_count: int,
    offsets: IndexArray,
    slices: IndexArray,
    neighbors: IndexArray,
    coefficients: ScalarField32,
    direction: VectorArray3F,
    product: VectorArray3F,
    partial: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    row = bid * _TILE_DIM + tid
    dot = Float64(0.0)
    if row < node_count:
        index = slices[row // _SLICE] + row % _SLICE
        value = Vector3F()
        for slot in range(offsets[row + 1] - offsets[row]):
            pos = index + slot * _SLICE
            vec = direction[neighbors[pos]]
            for j in range(3):
                value[j] = (
                    value[j]
                    + coefficients[3 * j, pos] * vec[0]
                    + coefficients[3 * j + 1, pos] * vec[1]
                    + coefficients[3 * j + 2, pos] * vec[2]
                )
        product[row] = value
        for j in range(3):
            dot += Float64(direction[row][j]) * Float64(value[j])
    wp.tile_store(partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def _block_jacobi_dot(
    node_count: int,
    inverse: MatrixArray3F,
    residual: VectorArray3F,
    preconditioned: VectorArray3F,
    partial: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    row = bid * _TILE_DIM + tid
    dot = Float64(0.0)
    if row < node_count:
        rhs = residual[row]
        value = inverse[row] * rhs
        preconditioned[row] = value
        for j in range(3):
            dot += Float64(rhs[j]) * Float64(value[j])
    wp.tile_store(partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]


class SparseSolidCG(_GraphCG):
    """Reuse the element-to-block map for a fixed mesh, including masked entries."""

    _resident = True
    _fuse = True

    def __init__(self, nodes: int, device: str) -> None:
        self.n_nodes = nodes
        self.device = device
        self.matrix: Any = bsr_zeros(nodes, nodes, Matrix3D, device=device)
        self.mapping = None

    def assemble(
        self, rows: IndexArray, columns: IndexArray, blocks: MatrixArray3D
    ) -> None:
        """Sum in FP64 before rounding each assembled block once for PCG."""
        if self.mapping is None:
            self.mapping = bsr_set_from_triplets(
                self.matrix,
                rows,
                columns,
                blocks,
                prune_numerical_zeros=False,
                build_mapping=True,
            )
            self.matrix.nnz_sync()
            widths = np.diff(self.matrix.offsets.numpy())
            if np.any(widths == 0):
                msg = "Mixed CG requires a connected element at every node"
                raise ValueError(msg)
            maxima = np.maximum.reduceat(widths, np.arange(0, self.n_nodes, _SLICE))
            ends = np.cumsum(maxima, dtype=np.int64) * _SLICE
            capacity = int(ends[-1])
            self.slices = wp.array(np.r_[0, ends[:-1]].astype(np.int32), dtype=wp.int32)
            self.neighbors = wp.empty(capacity, dtype=wp.int32)
            self.coefficients = wp.empty((9, capacity), dtype=Float32)
            self.inverse = wp.zeros(self.n_nodes, dtype=Matrix3F)
            self._allocate_cg()
        else:
            bsr_set_from_mapped_values(self.matrix, self.mapping, blocks)
        wp.launch(
            _pack_sparse,
            self.n_nodes,
            inputs=[
                self.matrix.offsets,
                self.matrix.columns,
                self.matrix.values,
                self.slices,
                self.neighbors,
                self.coefficients,
                self.inverse,
            ],
        )

    @override
    def _apply_matrix(self) -> None:
        wp.launch_tiled(
            _sparse_action_dot,
            dim=[self.n_blocks_n],
            inputs=[
                self.n_nodes,
                self.matrix.offsets,
                self.slices,
                self.neighbors,
                self.coefficients,
                self.p32,
                self.ap32,
                self.pap_partial,
                self.done,
            ],
            block_dim=_TILE_DIM,
        )

    @override
    def _precondition(self, rho_dst: ScalarArray64) -> None:
        wp.launch_tiled(
            _block_jacobi_dot,
            dim=[self.n_blocks_n],
            inputs=[
                self.n_nodes,
                self.inverse,
                self.r32,
                self.z32,
                self.rho_partial,
                self.done,
            ],
            block_dim=_TILE_DIM,
        )
        self._finish_rho(rho_dst)
