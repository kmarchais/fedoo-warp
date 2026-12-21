"""Pure-Warp FP64 3D solid engine (hex8, hex20, tet4, tet10) for Fedoo + Simcoon."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp
from simcoon_warp.chaboche import (
    _epcha_primal,
    epcha_consistent_tangent,
    epcha_work_increments,
    vec6d,
)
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

from .solid_grid import grid_side, solid_bpx

D: Any = wp.float64
V: Any = wp.vec3d
M: Any = wp.mat33d
I3: Any = wp.constant(
    M(D(1.0), D(0.0), D(0.0), D(0.0), D(1.0), D(0.0), D(0.0), D(0.0), D(1.0))
)
_BUCKETS = 256

if TYPE_CHECKING:
    ArrI = Arr2DI = ArrD = Arr2DD = Arr3DD = ArrV = ArrM = Arr2DM = Arr3DV = Any
else:
    ArrI = wp.array[wp.int32]
    Arr2DI = wp.array2d[wp.int32]
    ArrD = wp.array[D]
    Arr2DD = wp.array2d[D]
    Arr3DD = wp.array3d[D]
    ArrV = wp.array[V]
    ArrM = wp.array[M]
    Arr2DM = wp.array2d[M]
    Arr3DV = wp.array3d[V]


@wp.func
def _voigt_idx(i: int, j: int) -> int:
    return i if i == j else i + j + 2


@wp.kernel
def _solid_geom(
    cells: Arr2DI,
    xyz: ArrV,
    ref_d: Arr3DD,
    ref_w: ArrD,
    grad: Arr3DV,
    weight: Arr2DD,
    bad: ArrI,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    j = M()
    for a in range(width):
        p = xyz[cells[e, a]]
        d0 = ref_d[q, 0, a]
        d1 = ref_d[q, 1, a]
        d2 = ref_d[q, 2, a]
        j[0, 0] = j[0, 0] + d0 * p[0]
        j[0, 1] = j[0, 1] + d0 * p[1]
        j[0, 2] = j[0, 2] + d0 * p[2]
        j[1, 0] = j[1, 0] + d1 * p[0]
        j[1, 1] = j[1, 1] + d1 * p[1]
        j[1, 2] = j[1, 2] + d1 * p[2]
        j[2, 0] = j[2, 0] + d2 * p[0]
        j[2, 1] = j[2, 1] + d2 * p[1]
        j[2, 2] = j[2, 2] + d2 * p[2]
    det = wp.determinant(j)
    if not (det > D(0.0)):
        wp.atomic_max(bad, 0, 1)
        return
    inv_j = wp.inverse(j)
    weight[e, q] = ref_w[q] * det
    for a in range(width):
        d0 = ref_d[q, 0, a]
        d1 = ref_d[q, 1, a]
        d2 = ref_d[q, 2, a]
        g0 = inv_j[0, 0] * d0 + inv_j[0, 1] * d1 + inv_j[0, 2] * d2  # ty: ignore[not-subscriptable]
        g1 = inv_j[1, 0] * d0 + inv_j[1, 1] * d1 + inv_j[1, 2] * d2  # ty: ignore[not-subscriptable]
        g2 = inv_j[2, 0] * d0 + inv_j[2, 1] * d1 + inv_j[2, 2] * d2  # ty: ignore[not-subscriptable]
        grad[e, q, a] = V(g0, g1, g2)


@wp.kernel
def _solid_assemble_general(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    free: ArrV,
    tang81: Arr2DD,
    rows: ArrI,
    cols: ArrI,
    blocks: ArrM,
):
    """Assemble BSR 3x3 blocks from 81-entry 4th-order GP tangents (q*ne + e)."""
    e, a, b = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    nq = weight.shape[1]
    i = cells[e, a]
    j = cells[e, b]
    idx = (e * width + a) * width + b
    rows[idx] = i
    cols[idx] = j
    fi = free[i]
    fj = free[j]
    blk = M()
    for q in range(nq):
        t = q * ne + e
        wq = weight[e, q]
        gx = grad[e, q, a]
        gy = grad[e, q, b]
        for r in range(3):
            if fi[r] == D(0.0):
                continue
            for s in range(3):
                if fj[s] == D(0.0):
                    continue
                acc = D(0.0)
                for k in range(3):
                    row9 = 3 * r + k
                    for l in range(3):
                        col9 = 3 * s + l
                        acc += gx[k] * tang81[t, 9 * row9 + col9] * gy[l]
                blk[r, s] = blk[r, s] + wq * acc
    if i == j and a == b:
        for r in range(3):
            if fi[r] == D(0.0):
                blk[r, r] = D(1.0)
    blocks[idx] = blk


@wp.kernel
def _solid_assemble_isotropic(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    free: ArrV,
    bulk: D,
    shear: D,
    rows: ArrI,
    cols: ArrI,
    blocks: ArrM,
):
    e, a, b = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    nq = weight.shape[1]
    i = cells[e, a]
    j = cells[e, b]
    idx = (e * width + a) * width + b
    rows[idx] = i
    cols[idx] = j
    fi = free[i]
    fj = free[j]
    lam = bulk - D(2.0) * shear / D(3.0)
    blk = M()
    for q in range(nq):
        wq = weight[e, q]
        gx = grad[e, q, a]
        gy = grad[e, q, b]
        dot_xy = wp.dot(gx, gy)
        for r in range(3):
            if fi[r] == D(0.0):
                continue
            for s in range(3):
                if fj[s] == D(0.0):
                    continue
                val = lam * gx[r] * gy[s] + shear * (
                    gx[s] * gy[r] + (dot_xy if r == s else D(0.0))
                )
                blk[r, s] = blk[r, s] + wq * val
    if i == j and a == b:
        for r in range(3):
            if fi[r] == D(0.0):
                blk[r, r] = D(1.0)
    blocks[idx] = blk


@wp.kernel
def _solid_bc_rhs(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    free: ArrV,
    tang81: Arr2DD,
    du_bc: ArrV,
    rhs: ArrV,
):
    """Subtract K_fc * du_bc from rhs on free DOFs for clean initial prediction."""
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    wq = weight[e, q]
    # Compute dF = sum_b du_bc[b] outer grad[b]
    df = M()
    any_nz = wp.int32(0)  # Mutable loop flag in Warp codegen.
    for b in range(width):
        ub = du_bc[cells[e, b]]
        if ub[0] != D(0.0) or ub[1] != D(0.0) or ub[2] != D(0.0):
            any_nz = 1
            gb = grad[e, q, b]
            for s in range(3):
                for l in range(3):
                    df[s, l] = df[s, l] + ub[s] * gb[l]
    if any_nz == 0:
        return
    # dP_{r,k} = sum_{s,l} tang81[t, 9*(3r+k) + 3s+l] * df[s,l]
    dp = M()
    for r in range(3):
        for k in range(3):
            row9 = 3 * r + k
            acc = D(0.0)
            for s in range(3):
                for l in range(3):
                    acc += tang81[t, 9 * row9 + 3 * s + l] * df[s, l]
            dp[r, k] = acc
    for a in range(width):
        i = cells[e, a]
        fi = free[i]
        ga = grad[e, q, a]
        f_loc = dp * ga
        out = V(
            -wq * fi[0] * f_loc[0],
            -wq * fi[1] * f_loc[1],
            -wq * fi[2] * f_loc[2],
        )
        wp.atomic_add(rhs, i, out)


@wp.kernel
def _solid_bc_rhs_iso(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    free: ArrV,
    bulk: D,
    shear: D,
    du_bc: ArrV,
    rhs: ArrV,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    wq = weight[e, q]
    du = M()
    any_nz = wp.int32(0)  # Mutable loop flag in Warp codegen.
    for b in range(width):
        ub = du_bc[cells[e, b]]
        if ub[0] != D(0.0) or ub[1] != D(0.0) or ub[2] != D(0.0):
            any_nz = 1
            du += wp.outer(ub, grad[e, q, b])
    if any_nz == 0:
        return
    strain = (du + wp.transpose(du)) * D(0.5)
    dsigma = isotropic_3d(strain, bulk, shear)
    for a in range(width):
        i = cells[e, a]
        fi = free[i]
        f_loc = dsigma * grad[e, q, a]
        out = V(
            -wq * fi[0] * f_loc[0],
            -wq * fi[1] * f_loc[1],
            -wq * fi[2] * f_loc[2],
        )
        wp.atomic_add(rhs, i, out)


@wp.kernel
def _solid_eval_neohc(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    u: ArrV,
    mu0: D,
    kappa: D,
    old_f: ArrM,
    old_strain: Arr2DD,
    old_work: Arr2DD,
    trial_f: ArrM,
    trial_strain: Arr2DD,
    trial_stress: Arr2DD,
    trial_work: Arr2DD,
    tang81: Arr2DD,
    fint: ArrV,
    bad: ArrI,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    F = I3
    for a in range(width):
        F += wp.outer(u[cells[e, a]], grad[e, q, a])
    ok, cauchy, pk1, invT, J, mu, v, tr = neohc_cauchy_and_pk1(mu0, kappa, F)
    if ok == 0:
        wp.atomic_max(bad, 0, 1)
        return
    e_new = hencky_log_strain(F)
    de = vec6d(
        e_new[0] - old_strain[0, t],
        e_new[1] - old_strain[1, t],
        e_new[2] - old_strain[2, t],
        e_new[3] - old_strain[3, t],
        e_new[4] - old_strain[4, t],
        e_new[5] - old_strain[5, t],
    )
    dw = neohc_work_increment(mu0, kappa, F, old_f[t], de)
    trial_f[t] = F
    for k in range(6):
        trial_strain[k, t] = e_new[k]
        trial_stress[k, t] = cauchy[k]
    trial_work[0, t] = old_work[0, t] + dw
    trial_work[1, t] = old_work[1, t] + dw
    trial_work[2, t] = old_work[2, t]
    trial_work[3, t] = old_work[3, t]

    c_bulk = v + kappa * J + D(2.0) * mu * tr / D(9.0)
    c_iso = v - mu * tr / D(3.0)
    for i in range(3):
        for j in range(3):
            x = invT[i, j]
            row9 = 3 * i + j
            for k in range(3):
                for l in range(3):
                    y = invT[k, l]
                    col9 = 3 * k + l
                    val = (
                        (mu if (i == k and j == l) else D(0.0))
                        - (D(2.0) * mu / D(3.0)) * (x * F[k, l] + y * F[i, j])
                        + c_bulk * x * y
                        - c_iso * invT[i, l] * invT[k, j]
                    )
                    tang81[t, 9 * row9 + col9] = val

    wq = weight[e, q]
    for a in range(width):
        wp.atomic_add(fint, cells[e, a], (pk1 * grad[e, q, a]) * wq)


@wp.kernel
def _solid_eval_epcha(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    u: ArrV,
    props: ArrD,
    old_strain: Arr2DD,
    old_stress: Arr2DD,
    old_state: Arr2DD,
    old_work: Arr2DD,
    trial_strain: Arr2DD,
    trial_stress: Arr2DD,
    trial_state: Arr2DD,
    trial_work: Arr2DD,
    tang81: Arr2DD,
    fint: ArrV,
    bad: ArrI,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    du = M()
    for a in range(width):
        du += wp.outer(u[cells[e, a]], grad[e, q, a])
    en = vec6d(
        du[0, 0],
        du[1, 1],
        du[2, 2],
        du[0, 1] + du[1, 0],
        du[0, 2] + du[2, 0],
        du[1, 2] + du[2, 1],
    )
    eo = vec6d(
        old_strain[0, t],
        old_strain[1, t],
        old_strain[2, t],
        old_strain[3, t],
        old_strain[4, t],
        old_strain[5, t],
    )
    de = en - eo
    so = vec6d(
        old_stress[0, t],
        old_stress[1, t],
        old_stress[2, t],
        old_stress[3, t],
        old_stress[4, t],
        old_stress[5, t],
    )
    ep0 = vec6d(
        old_state[2, t],
        old_state[3, t],
        old_state[4, t],
        old_state[5, t],
        old_state[6, t],
        old_state[7, t],
    )
    a10 = vec6d(
        old_state[8, t],
        old_state[9, t],
        old_state[10, t],
        old_state[11, t],
        old_state[12, t],
        old_state[13, t],
    )
    a20 = vec6d(
        old_state[14, t],
        old_state[15, t],
        old_state[16, t],
        old_state[17, t],
        old_state[18, t],
        old_state[19, t],
    )
    p0_v = old_state[1, t]
    ok, p_new, ep_new, a1_new, a2_new, s_out, dp, _den, _nv = _epcha_primal(
        props[0],
        props[1],
        props[3],
        props[4],
        props[5],
        props[6],
        props[7],
        props[8],
        props[9],
        eo,
        de,
        p0_v,
        ep0,
        a10,
        a20,
    )
    if ok == 0:
        wp.atomic_max(bad, 0, 1)
        return
    ok_t, c = epcha_consistent_tangent(
        props[0],
        props[1],
        props[3],
        props[4],
        props[5],
        props[6],
        props[7],
        props[8],
        props[9],
        eo,
        de,
        p0_v,
        ep0,
        a10,
        a20,
        dp,
        1,
    )
    if ok_t == 0:
        wp.atomic_max(bad, 0, 1)
        return
    dw0, dw1, dw2, dw3 = epcha_work_increments(
        props[4],
        props[5],
        props[6],
        props[8],
        de,
        so,
        s_out,
        p0_v,
        p_new,
        ep0,
        ep_new,
        a10,
        a1_new,
        a20,
        a2_new,
    )
    trial_state[0, t] = old_state[0, t]
    trial_state[1, t] = p_new
    for k in range(6):
        trial_strain[k, t] = en[k]
        trial_stress[k, t] = s_out[k]
        trial_state[2 + k, t] = ep_new[k]
        trial_state[8 + k, t] = a1_new[k]
        trial_state[14 + k, t] = a2_new[k]
    for k in range(20, 33):
        trial_state[k, t] = old_state[k, t]
    trial_work[0, t] = old_work[0, t] + dw0
    trial_work[1, t] = old_work[1, t] + dw1
    trial_work[2, t] = old_work[2, t] + dw2
    trial_work[3, t] = old_work[3, t] + dw3

    for i in range(9):
        ri = _voigt_idx(i // 3, i % 3)
        for j in range(9):
            rj = _voigt_idx(j // 3, j % 3)
            tang81[t, 9 * i + j] = c[ri, rj]

    sig = M(
        s_out[0],
        s_out[3],
        s_out[4],
        s_out[3],
        s_out[1],
        s_out[5],
        s_out[4],
        s_out[5],
        s_out[2],
    )
    wq = weight[e, q]
    for a in range(width):
        wp.atomic_add(fint, cells[e, a], (sig * grad[e, q, a]) * wq)


@wp.kernel
def _solid_eval_epicp(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    u: ArrV,
    bulk: D,
    shear: D,
    sy: D,
    h: D,
    root: bool,
    old_strain: Arr2DD,
    old_stress: Arr2DD,
    old_state: Arr2DD,
    old_work: Arr2DD,
    trial_strain: Arr2DD,
    trial_stress: Arr2DD,
    trial_state: Arr2DD,
    trial_work: Arr2DD,
    tang81: Arr2DD,
    fint: ArrV,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    du = M()
    for a in range(width):
        du += wp.outer(u[cells[e, a]], grad[e, q, a])
    en = vec6d(
        du[0, 0],
        du[1, 1],
        du[2, 2],
        du[0, 1] + du[1, 0],
        du[0, 2] + du[2, 0],
        du[1, 2] + du[2, 1],
    )
    eo = vec6d(
        old_strain[0, t],
        old_strain[1, t],
        old_strain[2, t],
        old_strain[3, t],
        old_strain[4, t],
        old_strain[5, t],
    )
    so = vec6d(
        old_stress[0, t],
        old_stress[1, t],
        old_stress[2, t],
        old_stress[3, t],
        old_stress[4, t],
        old_stress[5, t],
    )
    ep0 = vec6d(
        old_state[2, t],
        old_state[3, t],
        old_state[4, t],
        old_state[5, t],
        old_state[6, t],
        old_state[7, t],
    )
    s_out, p_new, ep_new, c, dw0, dw1, dw2, dw3 = epicp_3d_point(
        en, eo, so, old_state[1, t], ep0, bulk, shear, sy, h, root
    )
    trial_state[0, t] = old_state[0, t]
    trial_state[1, t] = p_new
    for k in range(6):
        trial_strain[k, t] = en[k]
        trial_stress[k, t] = s_out[k]
        trial_state[2 + k, t] = ep_new[k]
    trial_work[0, t] = old_work[0, t] + dw0
    trial_work[1, t] = old_work[1, t] + dw1
    trial_work[2, t] = old_work[2, t] + dw2
    trial_work[3, t] = old_work[3, t] + dw3
    for i in range(9):
        ri = _voigt_idx(i // 3, i % 3)
        for j in range(9):
            rj = _voigt_idx(j // 3, j % 3)
            tang81[t, 9 * i + j] = c[ri, rj]
    sig = M(
        s_out[0],
        s_out[3],
        s_out[4],
        s_out[3],
        s_out[1],
        s_out[5],
        s_out[4],
        s_out[5],
        s_out[2],
    )
    wq = weight[e, q]
    for a in range(width):
        wp.atomic_add(fint, cells[e, a], (sig * grad[e, q, a]) * wq)


@wp.kernel
def _solid_eval_eliso(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    u: ArrV,
    bulk: D,
    shear: D,
    old_strain: Arr2DD,
    old_stress: Arr2DD,
    old_work: Arr2DD,
    trial_strain: Arr2DD,
    trial_stress: Arr2DD,
    trial_work: Arr2DD,
    fint: ArrV,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    du = M()
    for a in range(width):
        du += wp.outer(u[cells[e, a]], grad[e, q, a])
    strain = (du + wp.transpose(du)) * D(0.5)
    sig = isotropic_3d(strain, bulk, shear)
    en = vec6d(
        strain[0, 0],
        strain[1, 1],
        strain[2, 2],
        D(2.0) * strain[0, 1],
        D(2.0) * strain[0, 2],
        D(2.0) * strain[1, 2],
    )
    sn = vec6d(sig[0, 0], sig[1, 1], sig[2, 2], sig[0, 1], sig[0, 2], sig[1, 2])
    dw = D(0.0)
    for k in range(6):
        trial_strain[k, t] = en[k]
        trial_stress[k, t] = sn[k]
        dw += D(0.5) * (old_stress[k, t] + sn[k]) * (en[k] - old_strain[k, t])
    trial_work[0, t] = old_work[0, t] + dw
    trial_work[1, t] = old_work[1, t] + dw
    trial_work[2, t] = old_work[2, t]
    trial_work[3, t] = old_work[3, t]
    wq = weight[e, q]
    for a in range(width):
        wp.atomic_add(fint, cells[e, a], (sig * grad[e, q, a]) * wq)


@wp.kernel
def _solid_eval_visco(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    u: ArrV,
    mat: Arr2DD,
    zener: int,
    dt: D,
    ev_old: Arr2DM,
    ev_new: Arr2DM,
    acc_old: Arr2DD,
    acc_new: Arr2DD,
    prev_strain_m: ArrM,
    prev_stress_m: ArrM,
    trial_strain_m: ArrM,
    trial_stress_m: ArrM,
    work_old: Arr2DD,
    work_new: Arr2DD,
    fint: ArrV,
    write_trial: int,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    du = M()
    for a in range(width):
        du += wp.outer(u[cells[e, a]], grad[e, q, a])
    strain = (du + wp.transpose(du)) * D(0.5)
    sig = visco_point_update(
        t,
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
        trial_strain_m[t] = strain
        trial_stress_m[t] = sig
    wq = weight[e, q]
    for a in range(width):
        wp.atomic_add(fint, cells[e, a], (sig * grad[e, q, a]) * wq)


@wp.kernel
def _solid_residual(
    ext_force: ArrV,
    fint: ArrV,
    free: ArrV,
    u_trial: ArrV,
    rhs: ArrV,
    res_buckets: ArrD,
    fint_buckets: ArrD,
    bad: ArrI,
):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    ui = u_trial[i]
    fi = fint[i]
    if not (
        wp.isfinite(ui[0])
        and wp.isfinite(ui[1])
        and wp.isfinite(ui[2])
        and wp.isfinite(fi[0])
        and wp.isfinite(fi[1])
        and wp.isfinite(fi[2])
    ):
        wp.atomic_max(bad, 0, 1)
    m = free[i]
    ext = ext_force[i]
    rx = m[0] * (ext[0] - fi[0])
    ry = m[1] * (ext[1] - fi[1])
    rz = m[2] * (ext[2] - fi[2])
    rhs[i] = V(rx, ry, rz)
    b = i & (_BUCKETS - 1)
    wp.atomic_add(res_buckets, b, rx * rx + ry * ry + rz * rz)
    wp.atomic_add(fint_buckets, b, fi[0] * fi[0] + fi[1] * fi[1] + fi[2] * fi[2])


@wp.kernel
def _solid_add_du(u: ArrV, du: ArrV, free: ArrV):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    m = free[i]
    d = du[i]
    cur = u[i]
    u[i] = V(cur[0] + m[0] * d[0], cur[1] + m[1] * d[1], cur[2] + m[2] * d[2])


@wp.kernel
def _solid_apply_bc_delta(
    u_old: ArrV, u_bc: ArrV, free: ArrV, u_trial: ArrV, du_bc: ArrV
):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    m = free[i]
    uo = u_old[i]
    ub = u_bc[i]
    ut0 = uo[0] if m[0] != D(0.0) else ub[0]
    ut1 = uo[1] if m[1] != D(0.0) else ub[1]
    ut2 = uo[2] if m[2] != D(0.0) else ub[2]
    u_trial[i] = V(ut0, ut1, ut2)
    du_bc[i] = V(ut0 - uo[0], ut1 - uo[1], ut2 - uo[2])


@wp.kernel
def _solid_finish_sum(buckets: ArrD, out: ArrD):
    total = D(0.0)
    for k in range(_BUCKETS):
        total += buckets[k]
    out[0] = total


@wp.kernel
def _solid_grad_hybrid(cells: Arr2DI, grad: Arr3DV, u: ArrV, out_grad: Arr3DD):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    du = M()
    for a in range(width):
        du += wp.outer(u[cells[e, a]], grad[e, q, a])
    for i in range(3):
        for j in range(3):
            out_grad[i, j, t] = du[i, j]


@wp.kernel
def _solid_vec_hybrid(
    cells: Arr2DI, grad: Arr3DV, weight: Arr2DD, stress6: Arr2DD, fint: ArrV
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    sig = M(
        stress6[0, t],
        stress6[3, t],
        stress6[4, t],
        stress6[3, t],
        stress6[1, t],
        stress6[5, t],
        stress6[4, t],
        stress6[5, t],
        stress6[2, t],
    )
    wq = weight[e, q]
    for a in range(width):
        wp.atomic_add(fint, cells[e, a], (sig * grad[e, q, a]) * wq)


@wp.kernel
def _solid_tang6_to_81(tang6: Arr3DD, tang81: Arr2DD):
    t = int(wp.tid())  # ty: ignore[invalid-argument-type]
    for i in range(9):
        ri = _voigt_idx(i // 3, i % 3)
        for j in range(9):
            rj = _voigt_idx(j // 3, j % 3)
            tang81[t, 9 * i + j] = tang6[ri, rj, t]


def _reference_rule(elm_type: str) -> tuple[np.ndarray, np.ndarray]:
    from fedoo.lib_elements.hexahedron import Hex8, Hex20
    from fedoo.lib_elements.tetrahedron import Tet4, Tet10

    rule = {"hex8": Hex8, "hex20": Hex20, "tet4": Tet4, "tet10": Tet10}[elm_type]()
    return (
        np.ascontiguousarray(rule.shape_function_derivative_gp, dtype=np.float64),
        np.ascontiguousarray(rule.w_pg, dtype=np.float64),
    )


def _mat3_to_voigt(a: np.ndarray, *, strain: bool = False) -> np.ndarray:
    out = a[..., [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].T.copy()
    if strain:
        out[3:] *= 2.0
    return out


class WarpSolidEngine:
    """Pure-Warp 3D solid engine supporting ELISO, EPICP, EPCHA, NEOHC, ZENER, PRONK & Hybrid."""

    def __init__(
        self,
        nodes: np.ndarray,
        elements: np.ndarray,
        elm_type: str,
        law_name: str,
        props: np.ndarray | None,
        *,
        device: str = "cuda:0",
    ):
        self.device = device
        self.force_scale = lambda norm: max(norm, 1.0)
        self.elm_type = elm_type
        self.law_name = law_name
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
            None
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
            self.xyz = wp.array(np.ascontiguousarray(nodes, dtype=np.float64), dtype=V)
            self.grad = wp.empty((self.n_elem, self.nq, self.width), dtype=V)
            self.weight = wp.empty((self.n_elem, self.nq), dtype=D)
            self.bad = wp.zeros(1, dtype=wp.int32)
            wp.launch(
                _solid_geom,
                (self.n_elem, self.nq),
                inputs=[
                    self.cells,
                    self.xyz,
                    wp.array(ref_d, dtype=D),
                    wp.array(ref_w, dtype=D),
                    self.grad,
                    self.weight,
                    self.bad,
                ],
            )
            if int(self.bad.numpy()[0]):
                raise ValueError("invalid 3D element orientation (detJ <= 0)")

            self.u = wp.zeros(self.n_nodes, dtype=V)
            self.trial_u = wp.zeros(self.n_nodes, dtype=V)
            self.u_bc = wp.zeros(self.n_nodes, dtype=V)
            self.du_bc = wp.zeros(self.n_nodes, dtype=V)
            self.free = wp.ones(self.n_nodes, dtype=V)
            self.ext_force = wp.zeros(self.n_nodes, dtype=V)
            self.fint = wp.zeros(self.n_nodes, dtype=V)
            self.trial_fint = wp.zeros(self.n_nodes, dtype=V)
            self.rhs = wp.zeros(self.n_nodes, dtype=V)
            self.du = wp.zeros(self.n_nodes, dtype=V)
            self.res_buckets = wp.zeros(_BUCKETS, dtype=D)
            self.fint_buckets = wp.zeros(_BUCKETS, dtype=D)
            self.res_sq = wp.zeros(1, dtype=D)
            self.fint_sq = wp.zeros(1, dtype=D)

            size = self.n_elem * self.width * self.width
            self.rows = wp.empty(size, dtype=wp.int32)
            self.cols = wp.empty(size, dtype=wp.int32)
            self.blocks = wp.empty(size, dtype=M)

            self.old_strain = wp.zeros((6, self.n_gp), dtype=D)
            self.trial_strain = wp.zeros((6, self.n_gp), dtype=D)
            self.old_stress = wp.zeros((6, self.n_gp), dtype=D)
            self.trial_stress = wp.zeros((6, self.n_gp), dtype=D)
            self.old_work = wp.zeros((4, self.n_gp), dtype=D)
            self.trial_work = wp.zeros((4, self.n_gp), dtype=D)

            self.tang81: Any = None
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
                assert self.props is not None
                eye = np.broadcast_to(
                    np.eye(3, dtype=np.float64), (self.n_gp, 3, 3)
                ).copy()
                self.old_f = wp.array(eye, dtype=M)
                self.trial_f = wp.array(eye, dtype=M)
                self.tang81 = wp.empty((self.n_gp, 81), dtype=D)
            elif law_name == "EPCHA":
                assert self.props is not None
                self.d_props = wp.array(self.props, dtype=D)
                self.old_state = wp.zeros((33, self.n_gp), dtype=D)
                self.trial_state = wp.zeros((33, self.n_gp), dtype=D)
                self.tang81 = wp.empty((self.n_gp, 81), dtype=D)
            elif law_name == "EPICP":
                assert self.props is not None
                self.old_state = wp.zeros((8, self.n_gp), dtype=D)
                self.trial_state = wp.zeros((8, self.n_gp), dtype=D)
                self.tang81 = wp.empty((self.n_gp, 81), dtype=D)
            elif law_name in ("ZENER_closed", "PRONK_closed"):
                assert self.props is not None
                mat, _ = visco_coefficients(law_name, 1.0, self.props)
                self._visco_mat_host = mat
                self._nb = len(mat) - 1
                self.visco_mat_dev = wp.array(mat, dtype=D)
                self.ev_old = wp.zeros((self.n_gp, self._nb), dtype=M)
                self.ev_new = wp.zeros((self.n_gp, self._nb), dtype=M)
                self.acc_old = wp.zeros((self.n_gp, self._nb), dtype=D)
                self.acc_new = wp.zeros((self.n_gp, self._nb), dtype=D)
                self.prev_strain_m = wp.zeros(self.n_gp, dtype=M)
                self.prev_stress_m = wp.zeros(self.n_gp, dtype=M)
                self.trial_strain_m = wp.zeros(self.n_gp, dtype=M)
                self.trial_stress_m = wp.zeros(self.n_gp, dtype=M)
            elif law_name == "HYBRID":
                self.tang81 = wp.empty((self.n_gp, 81), dtype=D)
                self._hybrid_grad_out = wp.empty((3, 3, self.n_gp), dtype=D)
                self._hybrid_s6 = wp.empty((6, self.n_gp), dtype=D)
                self._hybrid_t6 = wp.empty((6, 6, self.n_gp), dtype=D)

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

    def _linear_solve(self, a, pre, rhs, *, tol: float = 1e-11) -> None:
        self.du.zero_()
        res = cg(
            a,
            rhs,
            self.du,
            M=pre,
            tol=tol,
            maxiter=max(1000, 4 * self.n_nodes),
            check_every=10,
        )
        if not isinstance(res, tuple):
            raise TypeError("expected synchronous Warp CG result")
        it, err, target = cast(tuple[int, float, float], res)
        if not np.isfinite(err) or err > max(target, 1e-8):
            raise RuntimeError(f"3D Warp CG failed after {it} iters: {err} > {target}")

    def _eval_nonlinear(self, u_arr) -> bool:
        self.trial_fint.zero_()
        self.bad.zero_()
        if self.law_name == "NEOHC":
            assert self.props is not None
            wp.launch(
                _solid_eval_neohc,
                (self.n_elem, self.nq),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    u_arr,
                    D(self.props[0]),
                    D(self.props[1]),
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
            assert self.props is not None
            bulk = self.props[0] / (3.0 * (1.0 - 2.0 * self.props[1]))
            shear = self.props[0] / (2.0 * (1.0 + self.props[1]))
            wp.launch(
                _solid_eval_epicp,
                (self.n_elem, self.nq),
                inputs=[
                    self.cells,
                    self.grad,
                    self.weight,
                    u_arr,
                    D(bulk),
                    D(shear),
                    D(self.props[3]),
                    D(self.props[4]),
                    bool(self.props[5] == 0.5),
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
        res_n = float(np.sqrt(max(0.0, float(self.res_sq.numpy()[0]))))
        fint_n = float(np.sqrt(max(0.0, float(self.fint_sq.numpy()[0]))))
        if not np.isfinite(res_n):
            return False, float("inf")
        return True, res_n / self.force_scale(fint_n)

    def _get_iso_bsr(self, mask_key: bytes, bulk: float, shear: float):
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
                    D(bulk),
                    D(shear),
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
            if self.law_name in ("ELISO", "ZENER_closed", "PRONK_closed"):
                assert self.props is not None
                if self.law_name == "ELISO":
                    bulk = self.props[0] / (3.0 * (1.0 - 2.0 * self.props[1]))
                    shear = self.props[0] / (2.0 * (1.0 + self.props[1]))
                else:
                    _, (bulk, shear) = visco_coefficients(self.law_name, dt, self.props)
                a, pre = self._get_iso_bsr(mask_key, float(bulk), float(shear))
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
                            D(bulk),
                            D(shear),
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
                            D(dt),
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
                ok, err = self._compute_residual()
                if not ok:
                    return False, 0, float("inf")
                n_iter = 0
                if err > tol_nr:
                    self._linear_solve(a, pre, self.rhs, tol=1e-11)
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
                            D(bulk),
                            D(shear),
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
                            D(dt),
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
                ok, err = self._compute_residual()
                self.has_trial = ok and err <= tol_nr
                return self.has_trial, n_iter, err

            # Nonlinear 3D Newton (NEOHC, EPCHA, EPICP) with tangent BC predictor
            wp.launch(
                _solid_apply_bc_delta,
                self.n_nodes,
                inputs=[self.u, self.u_bc, self.free, self.trial_u, self.du_bc],
            )
            # Fedoo can request the elastic predictor, notably at reversal.
            # The subsequent Newton iterations still use the plastic tangent.
            if elastic_initial_guess and self.law_name in ("EPICP", "EPCHA"):
                assert self.props is not None
                young, nu = self.props[:2]
                bulk = float(young / (3.0 * (1.0 - 2.0 * nu)))
                shear = float(young / (2.0 * (1.0 + nu)))
                a, pre = self._get_iso_bsr(mask_key, bulk, shear)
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
                        D(bulk),
                        D(shear),
                        self.du_bc,
                        self.rhs,
                    ],
                )
            else:
                # Linear predictor using committed tangent at u_old so interior nodes move with BCs
                if not self._eval_nonlinear(self.u):
                    return False, 0, float("inf")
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
                a = bsr_from_triplets(
                    self.n_nodes, self.n_nodes, self.rows, self.cols, self.blocks
                )
                pre = self.grid_pre or preconditioner(a, "diag")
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
                        self.tang81,
                        self.du_bc,
                        self.rhs,
                    ],
                )
            self._linear_solve(a, pre, self.rhs, tol=1e-11)
            wp.launch(
                _solid_add_du, self.n_nodes, inputs=[self.trial_u, self.du, self.free]
            )

            last_err = float("inf")
            for it in range(1, max_subiter + 1):
                if not self._eval_nonlinear(self.trial_u):
                    self.has_trial = False
                    return False, it, float("inf")
                ok, last_err = self._compute_residual()
                if not ok:
                    self.has_trial = False
                    return False, it, float("inf")
                if last_err <= tol_nr:
                    self.has_trial = True
                    return True, it, last_err
                if it == max_subiter:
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
                a = bsr_from_triplets(
                    self.n_nodes, self.n_nodes, self.rows, self.cols, self.blocks
                )
                pre = self.grid_pre or preconditioner(a, "diag")
                self._linear_solve(a, pre, self.rhs, tol=1e-11)
                wp.launch(
                    _solid_add_du,
                    self.n_nodes,
                    inputs=[self.trial_u, self.du, self.free],
                )
            self.has_trial = False
            return False, max_subiter, last_err

    def commit(self) -> None:
        if not self.has_trial:
            return
        with wp.ScopedDevice(self.device):
            wp.copy(self.u, self.trial_u)
            wp.copy(self.fint, self.trial_fint)
            wp.copy(self.old_work, self.trial_work)
            if self.law_name in ("ZENER_closed", "PRONK_closed"):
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
        self.has_trial = False

    def download_u_flat(self) -> np.ndarray:
        src = self.trial_u if self.has_trial else self.u
        return np.ascontiguousarray(src.numpy().T.ravel())

    def download_fint_flat(self) -> np.ndarray:
        src = self.trial_fint if self.has_trial else self.fint
        return np.ascontiguousarray(src.numpy().T.ravel())

    def download_stress(self) -> np.ndarray:
        if self.law_name in ("ZENER_closed", "PRONK_closed"):
            src = self.trial_stress_m if self.has_trial else self.prev_stress_m
            return _mat3_to_voigt(src.numpy(), strain=False)
        return (self.trial_stress if self.has_trial else self.old_stress).numpy()

    def download_strain(self) -> np.ndarray:
        if self.law_name in ("ZENER_closed", "PRONK_closed"):
            src = self.trial_strain_m if self.has_trial else self.prev_strain_m
            return _mat3_to_voigt(src.numpy(), strain=True)
        return (self.trial_strain if self.has_trial else self.old_strain).numpy()

    def download_wm(self) -> np.ndarray:
        src = self.trial_work if self.has_trial else self.old_work
        return src.numpy()

    def download_statev(self) -> np.ndarray:
        if self.law_name == "NEOHC":
            return np.zeros((1, self.n_gp), dtype=np.float64)
        if self.law_name == "ELISO":
            return np.zeros((1, self.n_gp), dtype=np.float64)
        if self.law_name in ("ZENER_closed", "PRONK_closed"):
            assert self._visco_mat_host is not None
            z = self.law_name == "ZENER_closed"
            ev = (self.ev_new if self.has_trial else self.ev_old).numpy()
            acc = (self.acc_new if self.has_trial else self.acc_old).numpy()
            state = np.zeros(
                (8 if z else 7 + 7 * self._nb, self.n_gp), dtype=np.float64
            )
            for b in range(self._nb):
                start = 1 if z else 7 + 7 * b
                state[start] = acc[:, b]
                state[start + 1 : start + 7] = _mat3_to_voigt(ev[:, b], strain=True)
                if not z:
                    ratio = (
                        self._visco_mat_host[b + 1, :2] / self._visco_mat_host[0, :2]
                    )
                    vol = (
                        np.trace(ev[:, b], axis1=1, axis2=2)[:, None, None]
                        * np.eye(3)
                        / 3.0
                    )
                    state[1:7] += _mat3_to_voigt(
                        ev[:, b] * ratio[1] + vol * (ratio[0] - ratio[1]), strain=True
                    )
            return state
        return (self.trial_state if self.has_trial else self.old_state).numpy()

    def download_F(self) -> np.ndarray:
        assert self.old_f is not None
        src = self.trial_f if self.has_trial else self.old_f
        return np.ascontiguousarray(np.transpose(src.numpy(), (1, 2, 0)))

    # 3D Hybrid prototyping helpers (any custom Python 3D law)
    def hybrid_grad(self, u_flat: np.ndarray) -> np.ndarray:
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
        with wp.ScopedDevice(self.device):
            self._set_free_mask(fixed_dof)
            t6 = np.asarray(tang6, dtype=np.float64)
            if t6.shape == (6, 6):
                t6 = np.broadcast_to(t6[:, :, None], (6, 6, self.n_gp)).copy()
            elif t6.strides[2] == 0:
                t6 = np.broadcast_to(t6[:, :, :1], (6, 6, self.n_gp)).copy()
            self._hybrid_t6.assign(np.ascontiguousarray(t6))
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
            a = bsr_from_triplets(
                self.n_nodes, self.n_nodes, self.rows, self.cols, self.blocks
            )
            pre = self.grid_pre or preconditioner(a, "diag")
            self.rhs.assign(
                np.ascontiguousarray(
                    rhs_flat.reshape(3, self.n_nodes).T, dtype=np.float64
                )
            )
            self._linear_solve(a, pre, self.rhs, tol=rtol)
            return np.ascontiguousarray(self.du.numpy().T.ravel())
