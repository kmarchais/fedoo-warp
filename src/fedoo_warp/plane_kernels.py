"""Warp plane-strain Tri3 engines for regular and irregular meshes."""

from __future__ import annotations

import gc
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from simcoon_warp.plasticity import epicp_plane_point

from . import plane_accel

D64 = wp.float64
F32 = wp.float32
I32 = wp.int32
U8 = wp.uint8
_BUCKETS = 256
_WARMED_STRUCTURED: set[str] = set()

if TYPE_CHECKING:
    Arr64 = Arr32 = ArrI = ArrU8 = Arr2D64 = Arr2D32 = Arr2DI = Any
else:
    Arr64 = wp.array[D64]
    Arr32 = wp.array[F32]
    ArrI = wp.array[I32]
    ArrU8 = wp.array[U8]
    Arr2D64 = wp.array2d[D64]
    Arr2D32 = wp.array2d[F32]
    Arr2DI = wp.array2d[I32]


# ---------------------------------------------------------------------------
# Structured 2D tri3 kernels (zero-atomic 6-triangle node gather + BPX-CG)
# ---------------------------------------------------------------------------


@wp.kernel
def _sp_apply_bc(u: Arr64, trial_u: Arr64, u_bc: Arr64, mask64: Arr64, has_bc: int):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    if has_bc != 0 and mask64[i] == D64(0.0):
        trial_u[i] = u_bc[i]
    else:
        trial_u[i] = u[i]


@wp.kernel
def _sp_eval_mat(
    n: int,
    s: int,
    N: int,
    ix: D64,
    iy: D64,
    g: D64,
    k: D64,
    sy: D64,
    h: D64,
    is_eliso: int,
    pred_mode: int,
    u_old: Arr64,
    u_trial: Arr64,
    old_stress: Arr2D64,
    old_state: Arr2D64,
    trial_stress: Arr2D64,
    trial_state: Arr2D64,
    c32: Arr2D32,
    el_flag: ArrU8,
):
    e = int(wp.tid())  # ty: ignore[invalid-argument-type]
    row_pair = e // s
    c = e - row_pair * s
    r = row_pair >> 1
    upper = row_pair & 1
    if upper == 0:
        v0 = r * n + c
        v1 = v0 + 1
        v2 = v0 + n
        ex = ix * (u_trial[v1] - u_trial[v0])
        ey = iy * (u_trial[N + v2] - u_trial[N + v0])
        gam = iy * (u_trial[v2] - u_trial[v0]) + ix * (
            u_trial[N + v1] - u_trial[N + v0]
        )
    else:
        v0 = r * n + c + 1
        v1 = v0 + n
        v2 = v1 - 1
        ex = ix * (u_trial[v1] - u_trial[v2])
        ey = iy * (u_trial[N + v1] - u_trial[N + v0])
        gam = iy * (u_trial[v1] - u_trial[v0]) + ix * (
            u_trial[N + v1] - u_trial[N + v2]
        )

    if pred_mode == 1:
        if upper == 0:
            ex0 = ix * (u_old[v1] - u_old[v0])
            ey0 = iy * (u_old[N + v2] - u_old[N + v0])
            gam0 = iy * (u_old[v2] - u_old[v0]) + ix * (u_old[N + v1] - u_old[N + v0])
        else:
            ex0 = ix * (u_old[v1] - u_old[v2])
            ey0 = iy * (u_old[N + v1] - u_old[N + v0])
            gam0 = iy * (u_old[v1] - u_old[v0]) + ix * (u_old[N + v1] - u_old[N + v2])
        dex = ex - ex0
        dey = ey - ey0
        dgam = gam - gam0
        lam = k - D64(2.0) * g / D64(3.0)
        c11 = lam + D64(2.0) * g
        trial_stress[0, e] = old_stress[0, e] + c11 * dex + lam * dey
        trial_stress[1, e] = old_stress[1, e] + lam * dex + c11 * dey
        trial_stress[2, e] = old_stress[2, e] + lam * (dex + dey)
        trial_stress[3, e] = old_stress[3, e] + g * dgam
        for m in range(5):
            trial_state[m, e] = old_state[m, e]
        el_flag[e] = U8(1)
        return

    p0 = old_state[0, e]
    (
        p1,
        ep_xx,
        ep_yy,
        ep_zz,
        ep_xy,
        sxx,
        syy,
        szz,
        sxy,
        c11,
        c12,
        c16,
        c22,
        c26,
        c66,
    ) = epicp_plane_point(
        g,
        k,
        sy,
        h,
        ex,
        ey,
        gam,
        p0,
        old_state[1, e],
        old_state[2, e],
        old_state[3, e],
        old_state[4, e],
        is_eliso,
    )
    trial_state[0, e] = p1
    trial_state[1, e] = ep_xx
    trial_state[2, e] = ep_yy
    trial_state[3, e] = ep_zz
    trial_state[4, e] = ep_xy
    trial_stress[0, e] = sxx
    trial_stress[1, e] = syy
    trial_stress[2, e] = szz
    trial_stress[3, e] = sxy
    if is_eliso != 0 or p1 == p0:
        el_flag[e] = U8(1)
    else:
        el_flag[e] = U8(0)
        c32[0, e] = F32(c11)
        c32[1, e] = F32(c12)
        c32[2, e] = F32(c16)
        c32[3, e] = F32(c22)
        c32[4, e] = F32(c26)
        c32[5, e] = F32(c66)


@wp.kernel
def _sp_gather_fint(
    n: int,
    s: int,
    N: int,
    ax: D64,
    ay: D64,
    stress: Arr2D64,
    u_trial: Arr64,
    ext_force: Arr64,
    mask64: Arr64,
    fint: Arr64,
    r32: Arr32,
    res_buckets: Arr64,
    fint_buckets: Arr64,
    bad: ArrI,
):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    r = i // n
    c = i - r * n
    fx = D64(0.0)
    fy = D64(0.0)
    if r < s and c < s:
        e = (2 * r) * s + c
        fx -= ax * stress[0, e] + ay * stress[3, e]
        fy -= ax * stress[3, e] + ay * stress[1, e]
    if r < s and c > 0:
        e = (2 * r) * s + (c - 1)
        fx += ax * stress[0, e]
        fy += ax * stress[3, e]
        e2 = (2 * r + 1) * s + (c - 1)
        fx -= ay * stress[3, e2]
        fy -= ay * stress[1, e2]
    if r > 0 and c < s:
        e = (2 * (r - 1)) * s + c
        fx += ay * stress[3, e]
        fy += ay * stress[1, e]
        e2 = (2 * (r - 1) + 1) * s + c
        fx -= ax * stress[0, e2]
        fy -= ax * stress[3, e2]
    if r > 0 and c > 0:
        e = (2 * (r - 1) + 1) * s + (c - 1)
        fx += ax * stress[0, e] + ay * stress[3, e]
        fy += ax * stress[3, e] + ay * stress[1, e]

    fint[i] = fx
    fint[N + i] = fy
    if not (
        wp.isfinite(u_trial[i])
        and wp.isfinite(u_trial[N + i])
        and wp.isfinite(fx)
        and wp.isfinite(fy)
    ):
        wp.atomic_max(bad, 0, 1)
    rx = mask64[i] * (ext_force[i] - fx)
    ry = mask64[N + i] * (ext_force[N + i] - fy)
    r32[i] = F32(rx)
    r32[N + i] = F32(ry)
    b = i & (_BUCKETS - 1)
    wp.atomic_add(res_buckets, b, rx * rx + ry * ry)
    wp.atomic_add(fint_buckets, b, fx * fx + fy * fy)


@wp.kernel
def _finish_sum64(buckets: Arr64, out: Arr64):
    k = int(wp.tid())  # ty: ignore[invalid-argument-type]
    v = buckets[k]
    buckets[k] = D64(0.0)
    wp.atomic_add(out, 0, v)


@wp.kernel
def _finish_sum32(buckets: Arr32, out: Arr32):
    k = int(wp.tid())  # ty: ignore[invalid-argument-type]
    v = buckets[k]
    buckets[k] = F32(0.0)
    wp.atomic_add(out, 0, v)


@wp.kernel
def _zero_scalar32(out: Arr32, done: ArrI):
    if done[0] != 0:
        return
    out[0] = F32(0.0)


@wp.kernel
def _zero_scalar64(out: Arr64):
    out[0] = D64(0.0)


_TILE_DIM = 256


@wp.kernel
def _tile_finish_f32(partial: Arr32, n_blocks: int, out: Arr32, done: ArrI):
    if done[0] != 0:
        return
    _bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    acc = F32(0.0)
    k = tid
    while k < n_blocks:
        acc += partial[k]
        k += _TILE_DIM
    s = wp.tile_sum(wp.tile(acc))
    wp.tile_store(out, s, offset=0)  # ty: ignore[no-matching-overload]


@wp.kernel
def _sp_action_dot_tiled_f32(
    n: int,
    s: int,
    N: int,
    ix: F32,
    iy: F32,
    ax: F32,
    ay: F32,
    f_diag: F32,
    f_lam: F32,
    f_g: F32,
    c32: Arr2D32,
    el_flag: ArrU8,
    mask32: Arr32,
    p: Arr32,
    ap: Arr32,
    pap_partial: Arr32,
    done: ArrI,
):
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = F32(0.0)
    if i < N:
        r = i // n
        c = i - r * n
        cx = p[i]
        cy = p[N + i]
        mx = mask32[i]
        my = mask32[N + i]
        # Preload at most 6 unique neighbors into registers (p is already 0 on fixed DOFs)
        ex_p = p[i + 1] if c < s else F32(0.0)
        ey_p = p[N + i + 1] if c < s else F32(0.0)
        wx_p = p[i - 1] if c > 0 else F32(0.0)
        wy_p = p[N + i - 1] if c > 0 else F32(0.0)
        nx_p = p[i + n] if r < s else F32(0.0)
        ny_p = p[N + i + n] if r < s else F32(0.0)
        sx_p = p[i - n] if r > 0 else F32(0.0)
        sy_p = p[N + i - n] if r > 0 else F32(0.0)
        nwx_p = p[i + n - 1] if (r < s and c > 0) else F32(0.0)
        nwy_p = p[N + i + n - 1] if (r < s and c > 0) else F32(0.0)
        sex_p = p[i - n + 1] if (r > 0 and c < s) else F32(0.0)
        sey_p = p[N + i - n + 1] if (r > 0 and c < s) else F32(0.0)

        fx = F32(0.0)
        fy = F32(0.0)
        if r < s and c < s:
            e = (2 * r) * s + c
            ex = ix * (ex_p - cx)
            ey = iy * (ny_p - cy)
            gam = iy * (nx_p - cx) + ix * (ey_p - cy)
            sx = F32(0.0)
            sy = F32(0.0)
            sxy = F32(0.0)
            if el_flag[e] != U8(0):
                sx = f_diag * ex + f_lam * ey
                sy = f_lam * ex + f_diag * ey
                sxy = f_g * gam
            else:
                sx = c32[0, e] * ex + c32[1, e] * ey + c32[2, e] * gam
                sy = c32[1, e] * ex + c32[3, e] * ey + c32[4, e] * gam
                sxy = c32[2, e] * ex + c32[4, e] * ey + c32[5, e] * gam
            fx -= ax * sx + ay * sxy
            fy -= ax * sxy + ay * sy
        if r < s and c > 0:
            e = (2 * r) * s + (c - 1)
            ex = ix * (cx - wx_p)
            ey = iy * (nwy_p - wy_p)
            gam = iy * (nwx_p - wx_p) + ix * (cy - wy_p)
            sx = F32(0.0)
            sxy = F32(0.0)
            if el_flag[e] != U8(0):
                sx = f_diag * ex + f_lam * ey
                sxy = f_g * gam
            else:
                sx = c32[0, e] * ex + c32[1, e] * ey + c32[2, e] * gam
                sxy = c32[2, e] * ex + c32[4, e] * ey + c32[5, e] * gam
            fx += ax * sx
            fy += ax * sxy
            e2 = (2 * r + 1) * s + (c - 1)
            ex2 = ix * (nx_p - nwx_p)
            ey2 = iy * (ny_p - cy)
            gam2 = iy * (nx_p - cx) + ix * (ny_p - nwy_p)
            sy2 = F32(0.0)
            sxy2 = F32(0.0)
            if el_flag[e2] != U8(0):
                sy2 = f_lam * ex2 + f_diag * ey2
                sxy2 = f_g * gam2
            else:
                sy2 = c32[1, e2] * ex2 + c32[3, e2] * ey2 + c32[4, e2] * gam2
                sxy2 = c32[2, e2] * ex2 + c32[4, e2] * ey2 + c32[5, e2] * gam2
            fx -= ay * sxy2
            fy -= ay * sy2
        if r > 0 and c < s:
            e = (2 * (r - 1)) * s + c
            ex = ix * (sex_p - sx_p)
            ey = iy * (cy - sy_p)
            gam = iy * (cx - sx_p) + ix * (sey_p - sy_p)
            sy = F32(0.0)
            sxy = F32(0.0)
            if el_flag[e] != U8(0):
                sy = f_lam * ex + f_diag * ey
                sxy = f_g * gam
            else:
                sy = c32[1, e] * ex + c32[3, e] * ey + c32[4, e] * gam
                sxy = c32[2, e] * ex + c32[4, e] * ey + c32[5, e] * gam
            fx += ay * sxy
            fy += ay * sy
            e2 = (2 * (r - 1) + 1) * s + c
            ex2 = ix * (ex_p - cx)
            ey2 = iy * (ey_p - sey_p)
            gam2 = iy * (ex_p - sex_p) + ix * (ey_p - cy)
            sx2 = F32(0.0)
            sxy2 = F32(0.0)
            if el_flag[e2] != U8(0):
                sx2 = f_diag * ex2 + f_lam * ey2
                sxy2 = f_g * gam2
            else:
                sx2 = c32[0, e2] * ex2 + c32[1, e2] * ey2 + c32[2, e2] * gam2
                sxy2 = c32[2, e2] * ex2 + c32[4, e2] * ey2 + c32[5, e2] * gam2
            fx -= ax * sx2
            fy -= ax * sxy2
        if r > 0 and c > 0:
            e = (2 * (r - 1) + 1) * s + (c - 1)
            ex = ix * (cx - wx_p)
            ey = iy * (cy - sy_p)
            gam = iy * (cx - sx_p) + ix * (cy - wy_p)
            sx = F32(0.0)
            sy = F32(0.0)
            sxy = F32(0.0)
            if el_flag[e] != U8(0):
                sx = f_diag * ex + f_lam * ey
                sy = f_lam * ex + f_diag * ey
                sxy = f_g * gam
            else:
                sx = c32[0, e] * ex + c32[1, e] * ey + c32[2, e] * gam
                sy = c32[1, e] * ex + c32[3, e] * ey + c32[4, e] * gam
                sxy = c32[2, e] * ex + c32[4, e] * ey + c32[5, e] * gam
            fx += ax * sx + ay * sxy
            fy += ax * sxy + ay * sy

        ax_out = fx if mx != F32(0.0) else cx
        ay_out = fy if my != F32(0.0) else cy
        ap[i] = ax_out
        ap[N + i] = ay_out
        dot = cx * ax_out + cy * ay_out

    s_blk = wp.tile_sum(wp.tile(dot))
    wp.tile_store(pap_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@wp.kernel
def _bpx_prolong_dot_tiled_f32(
    D: int,
    coarse: Arr32,
    r_vec: Arr32,
    z_vec: Arr32,
    mask: Arr32,
    n: int,
    rho_partial: Arr32,
    done: ArrI,
):
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = F32(0.0)
    if i < D:
        m = (n + 1) // 2
        n2 = n * n
        comp = i // n2
        rem = i - comp * n2
        row = rem // n
        col = rem - row * n
        base = comp * m * m + (row >> 1) * m + (col >> 1)
        right = base + (col & 1)
        down = (row & 1) * m
        v = coarse[base] + coarse[right] + coarse[base + down] + coarse[right + down]
        ew = (F32(1.5) if (row == 0 or row == n - 1) else F32(1.0)) * (
            F32(1.5) if (col == 0 or col == n - 1) else F32(1.0)
        )
        ri = r_vec[i]
        zi = ew * ri + F32(0.25) * mask[i] * v
        z_vec[i] = zi
        dot = ri * zi
    s_blk = wp.tile_sum(wp.tile(dot))
    wp.tile_store(rho_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@wp.kernel
def _cg_step_tiled_f32(
    D: int,
    r: Arr32,
    ap: Arr32,
    rho: Arr32,
    pap: Arr32,
    err_partial: Arr32,
    compute_err: int,
    done: ArrI,
):
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    val = F32(0.0)
    if i < D:
        denom = pap[0]
        if denom > F32(0.0):
            alpha = rho[0] / denom
            ri = r[i] - alpha * ap[i]
            r[i] = ri
            if compute_err != 0:
                val = ri * ri
    if compute_err != 0:
        s_blk = wp.tile_sum(wp.tile(val))
        wp.tile_store(err_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@wp.kernel
def _cg_dir_x_f32(
    x: Arr32, p: Arr32, z: Arr32, next_rho: Arr32, rho: Arr32, pap: Arr32, done: ArrI
):
    """Fused x += alpha * p and p = z + beta * p (loads p once)."""
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    denom = pap[0]
    r0 = rho[0]
    if denom <= F32(0.0):
        return
    pi = p[i]
    x[i] = x[i] + (r0 / denom) * pi
    beta = (next_rho[0] / r0) if r0 > F32(0.0) else F32(0.0)
    p[i] = z[i] + beta * pi


@wp.kernel
def _sp_action_dot_f32(
    n: int,
    s: int,
    N: int,
    ix: F32,
    iy: F32,
    ax: F32,
    ay: F32,
    c32: Arr2D32,
    mask32: Arr32,
    p: Arr32,
    ap: Arr32,
    pap_buckets: Arr32,
    done: ArrI,
):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    r = i // n
    c = i - r * n
    px = p[i]
    py = p[N + i]
    mx = mask32[i]
    my = mask32[N + i]
    fx = F32(0.0)
    fy = F32(0.0)

    if r < s and c < s:
        e = (2 * r) * s + c
        v0 = i
        v1 = i + 1
        v2 = i + n
        u0x = mask32[v0] * p[v0]
        u0y = mask32[N + v0] * p[N + v0]
        u1x = mask32[v1] * p[v1]
        u1y = mask32[N + v1] * p[N + v1]
        u2x = mask32[v2] * p[v2]
        u2y = mask32[N + v2] * p[N + v2]
        ex = ix * (u1x - u0x)
        ey = iy * (u2y - u0y)
        gam = iy * (u2x - u0x) + ix * (u1y - u0y)
        sx = c32[0, e] * ex + c32[1, e] * ey + c32[2, e] * gam
        sy = c32[1, e] * ex + c32[3, e] * ey + c32[4, e] * gam
        sxy = c32[2, e] * ex + c32[4, e] * ey + c32[5, e] * gam
        fx -= ax * sx + ay * sxy
        fy -= ax * sxy + ay * sy

    if r < s and c > 0:
        e = (2 * r) * s + (c - 1)
        v0 = i - 1
        v1 = i
        v2 = i - 1 + n
        u0x = mask32[v0] * p[v0]
        u0y = mask32[N + v0] * p[N + v0]
        u1x = mask32[v1] * p[v1]
        u1y = mask32[N + v1] * p[N + v1]
        u2x = mask32[v2] * p[v2]
        u2y = mask32[N + v2] * p[N + v2]
        ex = ix * (u1x - u0x)
        ey = iy * (u2y - u0y)
        gam = iy * (u2x - u0x) + ix * (u1y - u0y)
        sx = c32[0, e] * ex + c32[1, e] * ey + c32[2, e] * gam
        sxy = c32[2, e] * ex + c32[4, e] * ey + c32[5, e] * gam
        fx += ax * sx
        fy += ax * sxy

        e2 = (2 * r + 1) * s + (c - 1)
        u0x2 = u1x
        u0y2 = u1y
        v1u = i + n
        u1x2 = mask32[v1u] * p[v1u]
        u1y2 = mask32[N + v1u] * p[N + v1u]
        u2x2 = u2x
        u2y2 = u2y
        ex2 = ix * (u1x2 - u2x2)
        ey2 = iy * (u1y2 - u0y2)
        gam2 = iy * (u1x2 - u0x2) + ix * (u1y2 - u2y2)
        sy2 = c32[1, e2] * ex2 + c32[3, e2] * ey2 + c32[4, e2] * gam2
        sxy2 = c32[2, e2] * ex2 + c32[4, e2] * ey2 + c32[5, e2] * gam2
        fx -= ay * sxy2
        fy -= ay * sy2

    if r > 0 and c < s:
        e = (2 * (r - 1)) * s + c
        v0 = i - n
        v1 = v0 + 1
        v2 = i
        u0x = mask32[v0] * p[v0]
        u0y = mask32[N + v0] * p[N + v0]
        u1x = mask32[v1] * p[v1]
        u1y = mask32[N + v1] * p[N + v1]
        u2x = mask32[v2] * p[v2]
        u2y = mask32[N + v2] * p[N + v2]
        ex = ix * (u1x - u0x)
        ey = iy * (u2y - u0y)
        gam = iy * (u2x - u0x) + ix * (u1y - u0y)
        sy = c32[1, e] * ex + c32[3, e] * ey + c32[4, e] * gam
        sxy = c32[2, e] * ex + c32[4, e] * ey + c32[5, e] * gam
        fx += ay * sxy
        fy += ay * sy

        e2 = (2 * (r - 1) + 1) * s + c
        v1u = i + 1
        u1x2 = mask32[v1u] * p[v1u]
        u1y2 = mask32[N + v1u] * p[N + v1u]
        ex2 = ix * (u1x2 - u2x)
        ey2 = iy * (u1y2 - u1y)
        gam2 = iy * (u1x2 - u1x) + ix * (u1y2 - u2y)
        sx2 = c32[0, e2] * ex2 + c32[1, e2] * ey2 + c32[2, e2] * gam2
        sxy2 = c32[2, e2] * ex2 + c32[4, e2] * ey2 + c32[5, e2] * gam2
        fx -= ax * sx2
        fy -= ax * sxy2

    if r > 0 and c > 0:
        e = (2 * (r - 1) + 1) * s + (c - 1)
        v0 = i - n
        v1 = i
        v2 = i - 1
        u0x = mask32[v0] * p[v0]
        u0y = mask32[N + v0] * p[N + v0]
        u1x = mask32[v1] * p[v1]
        u1y = mask32[N + v1] * p[N + v1]
        u2x = mask32[v2] * p[v2]
        u2y = mask32[N + v2] * p[N + v2]
        ex = ix * (u1x - u2x)
        ey = iy * (u1y - u0y)
        gam = iy * (u1x - u0x) + ix * (u1y - u2y)
        sx = c32[0, e] * ex + c32[1, e] * ey + c32[2, e] * gam
        sy = c32[1, e] * ex + c32[3, e] * ey + c32[4, e] * gam
        sxy = c32[2, e] * ex + c32[4, e] * ey + c32[5, e] * gam
        fx += ax * sx + ay * sxy
        fy += ax * sxy + ay * sy

    ax_out = fx if mx != F32(0.0) else px
    ay_out = fy if my != F32(0.0) else py
    ap[i] = ax_out
    ap[N + i] = ay_out
    wp.atomic_add(pap_buckets, i & (_BUCKETS - 1), px * ax_out + py * ay_out)


@wp.kernel
def _bpx_restrict_f32(fine: Arr32, coarse: Arr32, mask: Arr32, m: int, done: ArrI):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n = 2 * m - 1
    m2 = m * m
    comp = i // m2
    rem = i - comp * m2
    row = rem // m
    col = rem - row * m
    start = comp * n * n
    total = F32(0.0)
    for j in range(3):
        y = 2 * row + j - 1
        if y >= 0 and y < n:
            wy = F32(2 - wp.abs(j - 1))
            row_off = start + y * n
            for k in range(3):
                u = 2 * col + k - 1
                if u >= 0 and u < n:
                    w = wy * F32(2 - wp.abs(k - 1)) * F32(0.25)
                    total += w * fine[row_off + u]
    scale = F32(4.5) if m == 2 else F32(1.0)
    coarse[i] = total * mask[i] * scale


@wp.kernel
def _bpx_prolong_f32(
    coarse: Arr32, src: Arr32, dst: Arr32, mask: Arr32, n: int, done: ArrI
):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    m = (n + 1) // 2
    n2 = n * n
    comp = i // n2
    rem = i - comp * n2
    row = rem // n
    col = rem - row * n
    base = comp * m * m + (row >> 1) * m + (col >> 1)
    right = base + (col & 1)
    down = (row & 1) * m
    v = coarse[base] + coarse[right] + coarse[base + down] + coarse[right + down]
    ew = (F32(1.5) if (row == 0 or row == n - 1) else F32(1.0)) * (
        F32(1.5) if (col == 0 or col == n - 1) else F32(1.0)
    )
    dst[i] = ew * src[i] + F32(0.25) * mask[i] * v


@wp.kernel
def _bpx_prolong_dot_f32(
    coarse: Arr32,
    r_vec: Arr32,
    z_vec: Arr32,
    mask: Arr32,
    n: int,
    rho_buckets: Arr32,
    done: ArrI,
):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    m = (n + 1) // 2
    n2 = n * n
    comp = i // n2
    rem = i - comp * n2
    row = rem // n
    col = rem - row * n
    base = comp * m * m + (row >> 1) * m + (col >> 1)
    right = base + (col & 1)
    down = (row & 1) * m
    v = coarse[base] + coarse[right] + coarse[base + down] + coarse[right + down]
    ew = (F32(1.5) if (row == 0 or row == n - 1) else F32(1.0)) * (
        F32(1.5) if (col == 0 or col == n - 1) else F32(1.0)
    )
    ri = r_vec[i]
    zi = ew * ri + F32(0.25) * mask[i] * v
    z_vec[i] = zi
    wp.atomic_add(rho_buckets, i & (_BUCKETS - 1), ri * zi)


@wp.kernel
def _cg_step_f32(
    x: Arr32,
    r: Arr32,
    p: Arr32,
    ap: Arr32,
    rho: Arr32,
    pap: Arr32,
    err_buckets: Arr32,
    compute_err: int,
    done: ArrI,
):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    denom = pap[0]
    if denom <= F32(0.0):
        return
    alpha = rho[0] / denom
    x[i] = x[i] + alpha * p[i]
    ri = r[i] - alpha * ap[i]
    r[i] = ri
    if compute_err != 0:
        wp.atomic_add(err_buckets, i & (_BUCKETS - 1), ri * ri)


@wp.kernel
def _cg_dir_f32(p: Arr32, z: Arr32, next_rho: Arr32, rho: Arr32, done: ArrI):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    r0 = rho[0]
    beta = (next_rho[0] / r0) if r0 > F32(0.0) else F32(0.0)
    p[i] = z[i] + beta * p[i]


@wp.kernel
def _cg_check_f32(
    err_sq: Arr32, tol_sq: Arr32, pap: Arr32, done: ArrI, iters: ArrI, stride: int
):
    if done[0] != 0:
        return
    iters[0] = iters[0] + stride
    if err_sq[0] <= tol_sq[0] or pap[0] <= F32(0.0) or not wp.isfinite(err_sq[0]):
        done[0] = 1


@wp.kernel
def _add_f32_to_f64(u: Arr64, dx: Arr32, mask64: Arr64):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    u[i] = u[i] + mask64[i] * D64(dx[i])


@wp.kernel
def _add_scaled_f32_to_f64(u: Arr64, pred: Arr32, scale: D64, mask64: Arr64):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    u[i] = u[i] + mask64[i] * (D64(pred[i]) * scale)


@wp.kernel
def _save_predictor_from_x32(x32: Arr32, inv_scale: F32, pred: Arr32):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    pred[i] = x32[i] * inv_scale


@wp.kernel
def _sp_update_work(
    n: int,
    s: int,
    N: int,
    ix: D64,
    iy: D64,
    h: D64,
    u_old: Arr64,
    u_trial: Arr64,
    old_stress: Arr2D64,
    trial_stress: Arr2D64,
    old_state: Arr2D64,
    trial_state: Arr2D64,
    wm: Arr2D64,
):
    e = int(wp.tid())  # ty: ignore[invalid-argument-type]
    row_pair = e // s
    c = e - row_pair * s
    r = row_pair >> 1
    upper = row_pair & 1
    if upper == 0:
        v0 = r * n + c
        v1 = v0 + 1
        v2 = v0 + n
        dex = ix * ((u_trial[v1] - u_old[v1]) - (u_trial[v0] - u_old[v0]))
        dey = iy * (
            (u_trial[N + v2] - u_old[N + v2]) - (u_trial[N + v0] - u_old[N + v0])
        )
        dgam = iy * ((u_trial[v2] - u_old[v2]) - (u_trial[v0] - u_old[v0])) + ix * (
            (u_trial[N + v1] - u_old[N + v1]) - (u_trial[N + v0] - u_old[N + v0])
        )
    else:
        v0 = r * n + c + 1
        v1 = v0 + n
        v2 = v1 - 1
        dex = ix * ((u_trial[v1] - u_old[v1]) - (u_trial[v2] - u_old[v2]))
        dey = iy * (
            (u_trial[N + v1] - u_old[N + v1]) - (u_trial[N + v0] - u_old[N + v0])
        )
        dgam = iy * ((u_trial[v1] - u_old[v1]) - (u_trial[v0] - u_old[v0])) + ix * (
            (u_trial[N + v1] - u_old[N + v1]) - (u_trial[N + v2] - u_old[N + v2])
        )
    s0 = D64(0.5) * (old_stress[0, e] + trial_stress[0, e])
    s1 = D64(0.5) * (old_stress[1, e] + trial_stress[1, e])
    s2 = D64(0.5) * (old_stress[2, e] + trial_stress[2, e])
    s3 = D64(0.5) * (old_stress[3, e] + trial_stress[3, e])
    total = s0 * dex + s1 * dey + s3 * dgam
    plastic = (
        s0 * (trial_state[1, e] - old_state[1, e])
        + s1 * (trial_state[2, e] - old_state[2, e])
        + s2 * (trial_state[3, e] - old_state[3, e])
        + s3 * (trial_state[4, e] - old_state[4, e])
    )
    dp = trial_state[0, e] - old_state[0, e]
    stored = D64(0.5) * h * (trial_state[0, e] + old_state[0, e]) * dp
    wm[0, e] = wm[0, e] + total
    wm[1, e] = wm[1, e] + total - plastic
    wm[2, e] = wm[2, e] + stored
    wm[3, e] = wm[3, e] + plastic - stored


@wp.kernel
def _sp_strain6(n: int, s: int, N: int, ix: D64, iy: D64, u: Arr64, strain6: Arr2D64):
    e = int(wp.tid())  # ty: ignore[invalid-argument-type]
    row_pair = e // s
    c = e - row_pair * s
    r = row_pair >> 1
    upper = row_pair & 1
    if upper == 0:
        v0 = r * n + c
        v1 = v0 + 1
        v2 = v0 + n
        ex = ix * (u[v1] - u[v0])
        ey = iy * (u[N + v2] - u[N + v0])
        gam = iy * (u[v2] - u[v0]) + ix * (u[N + v1] - u[N + v0])
    else:
        v0 = r * n + c + 1
        v1 = v0 + n
        v2 = v1 - 1
        ex = ix * (u[v1] - u[v2])
        ey = iy * (u[N + v1] - u[N + v0])
        gam = iy * (u[v1] - u[v0]) + ix * (u[N + v1] - u[N + v2])
    strain6[0, e] = ex
    strain6[1, e] = ey
    strain6[2, e] = D64(0.0)
    strain6[3, e] = gam
    strain6[4, e] = D64(0.0)
    strain6[5, e] = D64(0.0)


@wp.kernel
def _sp_grad4(n: int, s: int, N: int, ix: D64, iy: D64, u: Arr64, out4: Arr2D64):
    e = int(wp.tid())  # ty: ignore[invalid-argument-type]
    row_pair = e // s
    c = e - row_pair * s
    r = row_pair >> 1
    upper = row_pair & 1
    if upper == 0:
        v0 = r * n + c
        v1 = v0 + 1
        v2 = v0 + n
        out4[0, e] = ix * (u[v1] - u[v0])
        out4[1, e] = iy * (u[v2] - u[v0])
        out4[2, e] = ix * (u[N + v1] - u[N + v0])
        out4[3, e] = iy * (u[N + v2] - u[N + v0])
    else:
        v0 = r * n + c + 1
        v1 = v0 + n
        v2 = v1 - 1
        out4[0, e] = ix * (u[v1] - u[v2])
        out4[1, e] = iy * (u[v1] - u[v0])
        out4[2, e] = ix * (u[N + v1] - u[N + v2])
        out4[3, e] = iy * (u[N + v1] - u[N + v0])


@wp.kernel
def _sp_vec_from_s3(n: int, s: int, N: int, ax: D64, ay: D64, s3: Arr2D64, out: Arr64):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    r = i // n
    c = i - r * n
    fx = D64(0.0)
    fy = D64(0.0)
    if r < s and c < s:
        e = (2 * r) * s + c
        fx -= ax * s3[0, e] + ay * s3[2, e]
        fy -= ax * s3[2, e] + ay * s3[1, e]
    if r < s and c > 0:
        e = (2 * r) * s + (c - 1)
        fx += ax * s3[0, e]
        fy += ax * s3[2, e]
        e2 = (2 * r + 1) * s + (c - 1)
        fx -= ay * s3[2, e2]
        fy -= ay * s3[1, e2]
    if r > 0 and c < s:
        e = (2 * (r - 1)) * s + c
        fx += ay * s3[2, e]
        fy += ay * s3[1, e]
        e2 = (2 * (r - 1) + 1) * s + c
        fx -= ax * s3[0, e2]
        fy -= ax * s3[2, e2]
    if r > 0 and c > 0:
        e = (2 * (r - 1) + 1) * s + (c - 1)
        fx += ax * s3[0, e] + ay * s3[2, e]
        fy += ax * s3[2, e] + ay * s3[1, e]
    out[i] = fx
    out[N + i] = fy


@wp.kernel
def _sp_action_f64(
    n: int,
    s: int,
    N: int,
    ix: D64,
    iy: D64,
    ax: D64,
    ay: D64,
    c64: Arr2D64,
    mask64: Arr64,
    x: Arr64,
    rhs: Arr64,
    r32: Arr32,
    res_buckets: Arr64,
):
    """Compute FP64 residual r = rhs - K_free * x for iterative refinement."""
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    r = i // n
    c = i - r * n
    mx = mask64[i]
    my = mask64[N + i]
    fx = D64(0.0)
    fy = D64(0.0)
    if r < s and c < s:
        e = (2 * r) * s + c
        v0, v1, v2 = i, i + 1, i + n
        u0x, u0y = mask64[v0] * x[v0], mask64[N + v0] * x[N + v0]
        u1x, u1y = mask64[v1] * x[v1], mask64[N + v1] * x[N + v1]
        u2x, u2y = mask64[v2] * x[v2], mask64[N + v2] * x[N + v2]
        ex = ix * (u1x - u0x)
        ey = iy * (u2y - u0y)
        gam = iy * (u2x - u0x) + ix * (u1y - u0y)
        sx = c64[0, e] * ex + c64[1, e] * ey + c64[2, e] * gam
        sy = c64[1, e] * ex + c64[3, e] * ey + c64[4, e] * gam
        sxy = c64[2, e] * ex + c64[4, e] * ey + c64[5, e] * gam
        fx -= ax * sx + ay * sxy
        fy -= ax * sxy + ay * sy
    if r < s and c > 0:
        e = (2 * r) * s + (c - 1)
        v0, v1, v2 = i - 1, i, i - 1 + n
        u0x, u0y = mask64[v0] * x[v0], mask64[N + v0] * x[N + v0]
        u1x, u1y = mask64[v1] * x[v1], mask64[N + v1] * x[N + v1]
        u2x, u2y = mask64[v2] * x[v2], mask64[N + v2] * x[N + v2]
        ex = ix * (u1x - u0x)
        ey = iy * (u2y - u0y)
        gam = iy * (u2x - u0x) + ix * (u1y - u0y)
        sx = c64[0, e] * ex + c64[1, e] * ey + c64[2, e] * gam
        sxy = c64[2, e] * ex + c64[4, e] * ey + c64[5, e] * gam
        fx += ax * sx
        fy += ax * sxy
        e2 = (2 * r + 1) * s + (c - 1)
        v1u = i + n
        u1x2, u1y2 = mask64[v1u] * x[v1u], mask64[N + v1u] * x[N + v1u]
        ex2 = ix * (u1x2 - u2x)
        ey2 = iy * (u1y2 - u1y)
        gam2 = iy * (u1x2 - u1x) + ix * (u1y2 - u2y)
        sy2 = c64[1, e2] * ex2 + c64[3, e2] * ey2 + c64[4, e2] * gam2
        sxy2 = c64[2, e2] * ex2 + c64[4, e2] * ey2 + c64[5, e2] * gam2
        fx -= ay * sxy2
        fy -= ay * sy2
    if r > 0 and c < s:
        e = (2 * (r - 1)) * s + c
        v0, v1, v2 = i - n, i - n + 1, i
        u0x, u0y = mask64[v0] * x[v0], mask64[N + v0] * x[N + v0]
        u1x, u1y = mask64[v1] * x[v1], mask64[N + v1] * x[N + v1]
        u2x, u2y = mask64[v2] * x[v2], mask64[N + v2] * x[N + v2]
        ex = ix * (u1x - u0x)
        ey = iy * (u2y - u0y)
        gam = iy * (u2x - u0x) + ix * (u1y - u0y)
        sy = c64[1, e] * ex + c64[3, e] * ey + c64[4, e] * gam
        sxy = c64[2, e] * ex + c64[4, e] * ey + c64[5, e] * gam
        fx += ay * sxy
        fy += ay * sy
        e2 = (2 * (r - 1) + 1) * s + c
        v1u = i + 1
        u1x2, u1y2 = mask64[v1u] * x[v1u], mask64[N + v1u] * x[N + v1u]
        ex2 = ix * (u1x2 - u2x)
        ey2 = iy * (u1y2 - u1y)
        gam2 = iy * (u1x2 - u1x) + ix * (u1y2 - u2y)
        sx2 = c64[0, e2] * ex2 + c64[1, e2] * ey2 + c64[2, e2] * gam2
        sxy2 = c64[2, e2] * ex2 + c64[4, e2] * ey2 + c64[5, e2] * gam2
        fx -= ax * sx2
        fy -= ax * sxy2
    if r > 0 and c > 0:
        e = (2 * (r - 1) + 1) * s + (c - 1)
        v0, v1, v2 = i - n, i, i - 1
        u0x, u0y = mask64[v0] * x[v0], mask64[N + v0] * x[N + v0]
        u1x, u1y = mask64[v1] * x[v1], mask64[N + v1] * x[N + v1]
        u2x, u2y = mask64[v2] * x[v2], mask64[N + v2] * x[N + v2]
        ex = ix * (u1x - u2x)
        ey = iy * (u1y - u0y)
        gam = iy * (u1x - u0x) + ix * (u1y - u2y)
        sx = c64[0, e] * ex + c64[1, e] * ey + c64[2, e] * gam
        sy = c64[1, e] * ex + c64[3, e] * ey + c64[4, e] * gam
        sxy = c64[2, e] * ex + c64[4, e] * ey + c64[5, e] * gam
        fx += ax * sx + ay * sxy
        fy += ax * sxy + ay * sy
    rx = mx * (rhs[i] - fx)
    ry = my * (rhs[N + i] - fy)
    r32[i] = F32(rx)
    r32[N + i] = F32(ry)
    wp.atomic_add(res_buckets, i & (_BUCKETS - 1), rx * rx + ry * ry)


@wp.kernel
def _convert_c64_to_c32(c64: Arr2D64, c32: Arr2D32):
    r, e = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    c32[r, e] = F32(c64[r, e])


@wp.kernel
def _scale_vec64(src: Arr64, dst: Arr64, scale: D64):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    dst[i] = src[i] * scale


@wp.kernel
def _init_tol_f32(res_sq: Arr64, tol_sq: Arr32, rtol2: F32, floor_sq: F32):
    val = F32(res_sq[0]) * rtol2
    tol_sq[0] = max(floor_sq, val)


class StructuredWarpPlane:
    """Pure-Warp structured 2D tri3 engine with zero-atomic node gather and graph BPX-CG."""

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
    ):
        self.device = device
        self.force_scale = lambda norm: max(norm, 1.0)
        self.n = int(side)
        self.s = self.n - 1
        self.N = self.n * self.n
        self.D = 2 * self.N
        self.L = 2 * self.s * self.s
        self.hx = float(lx) / self.s
        self.hy = float(ly) / self.s
        self.ix = 1.0 / self.hx
        self.iy = 1.0 / self.hy
        self.ax = 0.5 * self.hy
        self.ay = 0.5 * self.hx
        self.g = young / (2.0 * (1.0 + poisson))
        self.k = young / (3.0 * (1.0 - 2.0 * poisson))
        self.sy = float(yield_stress)
        self.h = float(hardening)
        self.is_eliso = int(is_eliso)
        self.has_trial = False

        with wp.ScopedDevice(device):
            self.u = wp.zeros(self.D, dtype=D64)
            self.trial_u = wp.zeros(self.D, dtype=D64)
            self.u_bc = wp.zeros(self.D, dtype=D64)
            self.old_state = wp.zeros((5, self.L), dtype=D64)
            self.trial_state = wp.zeros((5, self.L), dtype=D64)
            self.old_stress = wp.zeros((4, self.L), dtype=D64)
            self.trial_stress = wp.zeros((4, self.L), dtype=D64)
            self.wm = wp.zeros((4, self.L), dtype=D64)
            self.fint = wp.zeros(self.D, dtype=D64)
            self.trial_fint = wp.zeros(self.D, dtype=D64)
            self.base_force = wp.zeros(self.D, dtype=D64)
            self.ext_force = wp.zeros(self.D, dtype=D64)
            self.c32 = wp.zeros((6, self.L), dtype=F32)
            self.el_flag = wp.ones(self.L, dtype=U8)
            self.f_lam = float(self.k - 2.0 * self.g / 3.0)
            self.f_diag = float(self.f_lam + 2.0 * self.g)
            self.f_g = float(self.g)
            self.r32 = wp.zeros(self.D, dtype=F32)
            self.x32 = wp.zeros(self.D, dtype=F32)
            self.predictor32 = wp.zeros(self.D, dtype=F32)
            self.p32 = wp.zeros(self.D, dtype=F32)
            self.has_predictor = False
            self.accepted_scale = 0.0
            self.pending_scale: float | None = None
            self.ap32 = wp.zeros(self.D, dtype=F32)
            self.z32 = wp.zeros(self.D, dtype=F32)
            self.res_buckets = wp.zeros(_BUCKETS, dtype=D64)
            self.fint_buckets = wp.zeros(_BUCKETS, dtype=D64)
            self.res_sq = wp.zeros(1, dtype=D64)
            self.fint_sq = wp.zeros(1, dtype=D64)
            self.pap_buckets = wp.zeros(_BUCKETS, dtype=F32)
            self.rho_buckets = wp.zeros(_BUCKETS, dtype=F32)
            self.err_buckets = wp.zeros(_BUCKETS, dtype=F32)
            self.n_blocks_n = (self.N + _TILE_DIM - 1) // _TILE_DIM
            self.n_blocks_d = (self.D + _TILE_DIM - 1) // _TILE_DIM
            self.pap_partial = wp.zeros(self.n_blocks_n, dtype=F32)
            self.rho_partial = wp.zeros(self.n_blocks_d, dtype=F32)
            self.err_partial = wp.zeros(self.n_blocks_d, dtype=F32)
            self._use_tiled = wp.get_device(device).is_cuda
            self.rho = wp.zeros(1, dtype=F32)
            self.next_rho = wp.zeros(1, dtype=F32)
            self.pap = wp.zeros(1, dtype=F32)
            self.err_sq = wp.zeros(1, dtype=F32)
            self.tol_sq = wp.zeros(1, dtype=F32)
            self.done = wp.zeros(1, dtype=I32)
            self.cg_iters = wp.zeros(1, dtype=I32)
            self.bad = wp.zeros(1, dtype=I32)
            self.mask64 = wp.zeros(self.D, dtype=D64)
            self.mask32 = wp.zeros(self.D, dtype=F32)

            # Lazy hybrid buffers
            self._c64: Any = None
            self._rhs64: Any = None
            self._x64: Any = None
            self._s3: Any = None
            self.point_eval: Any = None
            self._scratch6: Any = None

            # Full BPX hierarchy down to coarsest 2x2 grid
            self.bpx_sides: list[int] = []
            self.bpx_bufs: list[Any] = []
            self.bpx_masks: list[Any] = []
            m = self.n
            self.bpx_sides.append(m)
            self.bpx_bufs.append(None)
            self.bpx_masks.append(self.mask32)
            while m > 2:
                m = (m + 1) // 2
                self.bpx_sides.append(m)
                self.bpx_bufs.append(wp.zeros(2 * m * m, dtype=F32))
                self.bpx_masks.append(wp.zeros(2 * m * m, dtype=F32))

            self.cg_graph: Any = None
            self.bpx_init_graph: Any = None
            self.set_mask(fixed_mask)
            self._build_graphs()

    def set_mask(self, fixed_mask: np.ndarray) -> None:
        free = (~np.asarray(fixed_mask, dtype=bool).ravel()).astype(np.float64)
        self.mask64.assign(free)
        f32 = free.astype(np.float32)
        self.mask32.assign(f32)
        cur = f32.reshape(2, self.n, self.n)
        for lvl in range(1, len(self.bpx_sides)):
            cur = cur[:, ::2, ::2]
            self.bpx_masks[lvl].assign(np.ascontiguousarray(cur.ravel()))
        self.has_predictor = False
        self.accepted_scale = 0.0

    def set_base_force(self, force: np.ndarray) -> None:
        self.base_force.assign(np.ascontiguousarray(force, dtype=np.float64))
        self.has_predictor = False
        self.accepted_scale = 0.0

    def _launch_bpx_body(self) -> None:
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
        self.rho_buckets.zero_()
        wp.launch(
            _bpx_prolong_dot_f32,
            self.D,
            inputs=[
                fine,
                self.r32,
                self.z32,
                self.mask32,
                self.n,
                self.rho_buckets,
                self.done,
            ],
        )
        wp.launch(_finish_sum32, 1, inputs=[self.rho_buckets, self.next_rho])

    def _build_graphs(self) -> None:
        use_graph = wp.get_device(self.device).is_cuda
        if not use_graph:
            return
        with wp.ScopedDevice(self.device):
            if self.device not in _WARMED_STRUCTURED:
                self._run_cg_init_unpacked()
                self._run_cg_batch_unpacked(20)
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
                    self._run_cg_batch_unpacked(10)
                self.cg_graph = cap_batch.graph
            finally:
                if was_gc:
                    gc.enable()

    def _run_bpx_levels(self, rho_dst) -> None:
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
                    self.D,
                    fine,
                    self.r32,
                    self.z32,
                    self.mask32,
                    self.n,
                    self.rho_partial,
                    self.done,
                ],
                block_dim=_TILE_DIM,
            )
            wp.launch_tiled(
                _tile_finish_f32,
                dim=[1],
                inputs=[self.rho_partial, self.n_blocks_d, rho_dst, self.done],
                block_dim=_TILE_DIM,
            )
        else:
            wp.launch(
                _bpx_prolong_dot_f32,
                self.D,
                inputs=[
                    fine,
                    self.r32,
                    self.z32,
                    self.mask32,
                    self.n,
                    self.rho_buckets,
                    self.done,
                ],
            )
            wp.launch(_zero_scalar32, 1, inputs=[rho_dst, self.done])
            wp.launch(_finish_sum32, _BUCKETS, inputs=[self.rho_buckets, rho_dst])

    def _run_cg_init_unpacked(self) -> None:
        self.x32.zero_()
        self.done.zero_()
        self.cg_iters.zero_()
        self._run_bpx_levels(self.rho)
        wp.copy(self.p32, self.z32)

    def _run_cg_batch_unpacked(self, batch: int) -> None:
        ix32 = F32(self.ix)
        iy32 = F32(self.iy)
        ax32 = F32(self.ax)
        ay32 = F32(self.ay)
        rho_a, rho_b = self.rho, self.next_rho
        for k in range(1, batch + 1):
            do_check = 1 if (k % 5 == 0) else 0
            if self._use_tiled:
                wp.launch_tiled(
                    _sp_action_dot_tiled_f32,
                    dim=[self.n_blocks_n],
                    inputs=[
                        self.n,
                        self.s,
                        self.N,
                        ix32,
                        iy32,
                        ax32,
                        ay32,
                        F32(self.f_diag),
                        F32(self.f_lam),
                        F32(self.f_g),
                        self.c32,
                        self.el_flag,
                        self.mask32,
                        self.p32,
                        self.ap32,
                        self.pap_partial,
                        self.done,
                    ],
                    block_dim=_TILE_DIM,
                )
                wp.launch_tiled(
                    _tile_finish_f32,
                    dim=[1],
                    inputs=[self.pap_partial, self.n_blocks_n, self.pap, self.done],
                    block_dim=_TILE_DIM,
                )
                wp.launch_tiled(
                    _cg_step_tiled_f32,
                    dim=[self.n_blocks_d],
                    inputs=[
                        self.D,
                        self.r32,
                        self.ap32,
                        rho_a,
                        self.pap,
                        self.err_partial,
                        do_check,
                        self.done,
                    ],
                    block_dim=_TILE_DIM,
                )
                if do_check:
                    wp.launch_tiled(
                        _tile_finish_f32,
                        dim=[1],
                        inputs=[
                            self.err_partial,
                            self.n_blocks_d,
                            self.err_sq,
                            self.done,
                        ],
                        block_dim=_TILE_DIM,
                    )
                self._run_bpx_levels(rho_b)
                wp.launch(
                    _cg_dir_x_f32,
                    self.D,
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
                        _cg_check_f32,
                        1,
                        inputs=[
                            self.err_sq,
                            self.tol_sq,
                            self.pap,
                            self.done,
                            self.cg_iters,
                            5,
                        ],
                    )
            else:
                wp.launch(
                    _sp_action_dot_f32,
                    self.N,
                    inputs=[
                        self.n,
                        self.s,
                        self.N,
                        ix32,
                        iy32,
                        ax32,
                        ay32,
                        self.c32,
                        self.mask32,
                        self.p32,
                        self.ap32,
                        self.pap_buckets,
                        self.done,
                    ],
                )
                wp.launch(_zero_scalar32, 1, inputs=[self.pap, self.done])
                wp.launch(_finish_sum32, _BUCKETS, inputs=[self.pap_buckets, self.pap])
                wp.launch(
                    _cg_step_f32,
                    self.D,
                    inputs=[
                        self.x32,
                        self.r32,
                        self.p32,
                        self.ap32,
                        rho_a,
                        self.pap,
                        self.err_buckets,
                        do_check,
                        self.done,
                    ],
                )
                if do_check:
                    wp.launch(_zero_scalar32, 1, inputs=[self.err_sq, self.done])
                    wp.launch(
                        _finish_sum32, _BUCKETS, inputs=[self.err_buckets, self.err_sq]
                    )
                    wp.launch(
                        _cg_check_f32,
                        1,
                        inputs=[
                            self.err_sq,
                            self.tol_sq,
                            self.pap,
                            self.done,
                            self.cg_iters,
                            5,
                        ],
                    )
                self._run_bpx_levels(rho_b)
                wp.launch(
                    _cg_dir_f32,
                    self.D,
                    inputs=[self.p32, self.z32, rho_b, rho_a, self.done],
                )
            rho_a, rho_b = rho_b, rho_a

    def _solve_cg_f32(self, rtol: float, max_cg: int, floor_sq: float = 1e-28) -> int:
        wp.launch(
            _init_tol_f32,
            1,
            inputs=[self.res_sq, self.tol_sq, F32(rtol * rtol), F32(floor_sq)],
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
                self._run_cg_batch_unpacked(20)
                if int(self.done.numpy()[0]):
                    break
        return int(self.cg_iters.numpy()[0])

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
        with wp.ScopedDevice(self.device):
            if scale is not None:
                wp.launch(
                    _scale_vec64,
                    self.D,
                    inputs=[self.base_force, self.ext_force, D64(scale)],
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
                self.D,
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
                    self.D,
                    inputs=[
                        self.trial_u,
                        self.predictor32,
                        D64(scale - self.accepted_scale),
                        self.mask64,
                    ],
                )
                used_predictor = True
            self.pending_scale = scale if has_bc == 0 else None
            self.bad.zero_()
            total_cg = 0
            last_err = float("inf")
            max_cg = max(64, 4 * self.n)

            for it in range(max_subiter + 1):
                # Start from elastic tangent on it==0 when no predictor moved u_trial,
                # so unloading or nonzero Dirichlet increments stay well-posed.
                pred_mode = (
                    1 if (it == 0 and self.is_eliso == 0 and not used_predictor) else 0
                )
                if self.point_eval is not None:
                    self.point_eval(self._strain6_device(self.trial_u))
                else:
                    wp.launch(
                        _sp_eval_mat,
                        self.L,
                        inputs=[
                            self.n,
                            self.s,
                            self.N,
                            D64(self.ix),
                            D64(self.iy),
                            D64(self.g),
                            D64(self.k),
                            D64(self.sy),
                            D64(self.h),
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
                    self.N,
                    inputs=[
                        self.n,
                        self.s,
                        self.N,
                        D64(self.ax),
                        D64(self.ay),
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
                wp.launch(
                    _finish_sum64, _BUCKETS, inputs=[self.res_buckets, self.res_sq]
                )
                wp.launch(
                    _finish_sum64, _BUCKETS, inputs=[self.fint_buckets, self.fint_sq]
                )
                res_norm = float(np.sqrt(max(0.0, float(self.res_sq.numpy()[0]))))
                fint_norm = float(np.sqrt(max(0.0, float(self.fint_sq.numpy()[0]))))
                if int(self.bad.numpy()[0]) or not np.isfinite(res_norm):
                    self.has_trial = False
                    return False, it, total_cg, float("inf")
                force_scale = self.force_scale(fint_norm)
                last_err = res_norm / force_scale
                if (pred_mode == 0 or has_bc == 0) and last_err <= tol_nr:
                    self.has_trial = True
                    return True, it, total_cg, last_err
                if it == max_subiter:
                    break
                newton_target = tol_nr * force_scale
                floor_sq = (0.01 * newton_target) ** 2
                total_cg += self._solve_cg_f32(cg_rtol, max_cg, floor_sq=floor_sq)
                if (
                    it == 0
                    and not self.has_predictor
                    and has_bc == 0
                    and scale is not None
                    and scale != self.accepted_scale
                ):
                    wp.launch(
                        _save_predictor_from_x32,
                        self.D,
                        inputs=[
                            self.x32,
                            F32(1.0 / (scale - self.accepted_scale)),
                            self.predictor32,
                        ],
                    )
                    self.has_predictor = True
                wp.launch(
                    _add_f32_to_f64,
                    self.D,
                    inputs=[self.trial_u, self.x32, self.mask64],
                )

            self.has_trial = False
            return False, max_subiter, total_cg, last_err

    def commit(self) -> None:
        if not self.has_trial:
            return
        with wp.ScopedDevice(self.device):
            if self.pending_scale is not None:
                self.accepted_scale = self.pending_scale
            wp.launch(
                _sp_update_work,
                self.L,
                inputs=[
                    self.n,
                    self.s,
                    self.N,
                    D64(self.ix),
                    D64(self.iy),
                    D64(self.h),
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

    def rollback(self) -> None:
        self.has_trial = False

    def download_u(self) -> np.ndarray:
        return (self.trial_u if self.has_trial else self.u).numpy()

    def download_stress4(self) -> np.ndarray:
        return (self.trial_stress if self.has_trial else self.old_stress).numpy()

    def download_stress6_into(self, dst: np.ndarray) -> np.ndarray:
        src = self.trial_stress if self.has_trial else self.old_stress
        wp.copy(wp.array(dst[:4], copy=False, device="cpu"), src)
        dst[4:] = 0.0
        wp.synchronize()
        return dst

    def download_p(self) -> np.ndarray:
        src = self.trial_state if self.has_trial else self.old_state
        return src[0].numpy()

    def download_state5(self) -> np.ndarray:
        return (self.trial_state if self.has_trial else self.old_state).numpy()

    def download_wm(self) -> np.ndarray:
        return self.wm.numpy()

    def download_fint(self) -> np.ndarray:
        return (self.trial_fint if self.has_trial else self.fint).numpy()

    def download_strain6(self) -> np.ndarray:
        return self._strain6_device(self.trial_u if self.has_trial else self.u).numpy()

    def _strain6_device(self, src):
        with wp.ScopedDevice(self.device):
            if self._scratch6 is None:
                self._scratch6 = wp.empty((6, self.L), dtype=D64)
            wp.launch(
                _sp_strain6,
                self.L,
                inputs=[
                    self.n,
                    self.s,
                    self.N,
                    D64(self.ix),
                    D64(self.iy),
                    src,
                    self._scratch6,
                ],
            )
            return self._scratch6

    # Hybrid prototyping helpers (Fedoo Newton + Warp kinematics/forces/solve)
    def hybrid_grad(self, u_host: np.ndarray) -> np.ndarray:
        with wp.ScopedDevice(self.device):
            if self._x64 is None:
                self._x64 = wp.empty(self.D, dtype=D64)
            if self._scratch6 is None:
                self._scratch6 = wp.empty((6, self.L), dtype=D64)
            self._x64.assign(np.ascontiguousarray(u_host, dtype=np.float64))
            wp.launch(
                _sp_grad4,
                self.L,
                inputs=[
                    self.n,
                    self.s,
                    self.N,
                    D64(self.ix),
                    D64(self.iy),
                    self._x64,
                    self._scratch6,
                ],
            )
            out4 = self._scratch6[:4].numpy()
            grad = np.zeros((3, 3, self.L), dtype=np.float64)
            grad[0, 0] = out4[0]
            grad[0, 1] = out4[1]
            grad[1, 0] = out4[2]
            grad[1, 1] = out4[3]
            return grad

    def hybrid_vector(self, s3_host: np.ndarray) -> np.ndarray:
        with wp.ScopedDevice(self.device):
            if self._s3 is None:
                self._s3 = wp.empty((3, self.L), dtype=D64)
            self._s3.assign(np.ascontiguousarray(s3_host, dtype=np.float64))
            wp.launch(
                _sp_vec_from_s3,
                self.N,
                inputs=[
                    self.n,
                    self.s,
                    self.N,
                    D64(self.ax),
                    D64(self.ay),
                    self._s3,
                    self.trial_fint,
                ],
            )
            return self.trial_fint.numpy()

    def hybrid_solve(
        self, c6_host: np.ndarray, rhs_host: np.ndarray, rtol: float = 1e-10
    ) -> np.ndarray:
        with wp.ScopedDevice(self.device):
            if self._c64 is None:
                self._c64 = wp.empty((6, self.L), dtype=D64)
                self._rhs64 = wp.empty(self.D, dtype=D64)
                self._x64 = wp.empty(self.D, dtype=D64)
            self._c64.assign(np.ascontiguousarray(c6_host, dtype=np.float64))
            self.el_flag.zero_()
            wp.launch(_convert_c64_to_c32, (6, self.L), inputs=[self._c64, self.c32])
            self._rhs64.assign(np.ascontiguousarray(rhs_host, dtype=np.float64))
            self._x64.zero_()
            rhs_norm = float(np.linalg.norm(rhs_host))
            if rhs_norm == 0.0:
                return np.zeros(self.D, dtype=np.float64)
            target = rtol * rhs_norm
            max_cg = max(64, 4 * self.n)
            for _ in range(6):
                self.res_buckets.zero_()
                wp.launch(
                    _sp_action_f64,
                    self.N,
                    inputs=[
                        self.n,
                        self.s,
                        self.N,
                        D64(self.ix),
                        D64(self.iy),
                        D64(self.ax),
                        D64(self.ay),
                        self._c64,
                        self.mask64,
                        self._x64,
                        self._rhs64,
                        self.r32,
                        self.res_buckets,
                    ],
                )
                wp.launch(_zero_scalar64, 1, inputs=[self.res_sq])
                wp.launch(
                    _finish_sum64, _BUCKETS, inputs=[self.res_buckets, self.res_sq]
                )
                err = float(np.sqrt(max(0.0, float(self.res_sq.numpy()[0]))))
                if err <= target:
                    break
                self._solve_cg_f32(1e-4, max_cg)
                wp.launch(
                    _add_f32_to_f64,
                    self.D,
                    inputs=[self._x64, self.x32, self.mask64],
                )
            return self._x64.numpy()


# ---------------------------------------------------------------------------
# Unstructured 2D tri3 kernels (zero-atomic CSR node gather + FP64 Block-Jacobi PCG)
# ---------------------------------------------------------------------------


@wp.kernel
def _up_eval_mat(
    N: int,
    g: D64,
    k: D64,
    sy: D64,
    h: D64,
    is_eliso: int,
    pred_mode: int,
    tri: Arr2DI,
    grad: Arr2D64,
    u_old: Arr64,
    u_trial: Arr64,
    old_stress: Arr2D64,
    old_state: Arr2D64,
    c_comm: Arr2D64,
    trial_stress: Arr2D64,
    trial_state: Arr2D64,
    c64: Arr2D64,
):
    e = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n0 = tri[e, 0]
    n1 = tri[e, 1]
    n2 = tri[e, 2]
    dx0, dx1, dx2 = grad[0, e], grad[1, e], grad[2, e]
    dy0, dy1, dy2 = grad[3, e], grad[4, e], grad[5, e]
    ex = dx0 * u_trial[n0] + dx1 * u_trial[n1] + dx2 * u_trial[n2]
    ey = dy0 * u_trial[N + n0] + dy1 * u_trial[N + n1] + dy2 * u_trial[N + n2]
    gam = (
        dy0 * u_trial[n0]
        + dy1 * u_trial[n1]
        + dy2 * u_trial[n2]
        + dx0 * u_trial[N + n0]
        + dx1 * u_trial[N + n1]
        + dx2 * u_trial[N + n2]
    )
    if pred_mode == 1 or pred_mode == 2:
        ex0 = dx0 * u_old[n0] + dx1 * u_old[n1] + dx2 * u_old[n2]
        ey0 = dy0 * u_old[N + n0] + dy1 * u_old[N + n1] + dy2 * u_old[N + n2]
        gam0 = (
            dy0 * u_old[n0]
            + dy1 * u_old[n1]
            + dy2 * u_old[n2]
            + dx0 * u_old[N + n0]
            + dx1 * u_old[N + n1]
            + dx2 * u_old[N + n2]
        )
        dex = ex - ex0
        dey = ey - ey0
        dgam = gam - gam0
        c11 = D64(0.0)
        c12 = D64(0.0)
        c16 = D64(0.0)
        c22 = D64(0.0)
        c26 = D64(0.0)
        c66 = D64(0.0)
        if pred_mode == 1:
            lam = k - D64(2.0) * g / D64(3.0)
            c11 = lam + D64(2.0) * g
            c12 = lam
            c22 = c11
            c66 = g
        else:
            c11 = c_comm[0, e]
            c12 = c_comm[1, e]
            c16 = c_comm[2, e]
            c22 = c_comm[3, e]
            c26 = c_comm[4, e]
            c66 = c_comm[5, e]
        trial_stress[0, e] = old_stress[0, e] + c11 * dex + c12 * dey + c16 * dgam
        trial_stress[1, e] = old_stress[1, e] + c12 * dex + c22 * dey + c26 * dgam
        trial_stress[2, e] = old_stress[2, e]
        trial_stress[3, e] = old_stress[3, e] + c16 * dex + c26 * dey + c66 * dgam
        for m in range(5):
            trial_state[m, e] = old_state[m, e]
        c64[0, e] = c11
        c64[1, e] = c12
        c64[2, e] = c16
        c64[3, e] = c22
        c64[4, e] = c26
        c64[5, e] = c66
        return

    (
        p1,
        ep_xx,
        ep_yy,
        ep_zz,
        ep_xy,
        sxx,
        syy,
        szz,
        sxy,
        c11,
        c12,
        c16,
        c22,
        c26,
        c66,
    ) = epicp_plane_point(
        g,
        k,
        sy,
        h,
        ex,
        ey,
        gam,
        old_state[0, e],
        old_state[1, e],
        old_state[2, e],
        old_state[3, e],
        old_state[4, e],
        is_eliso,
    )
    trial_state[0, e] = p1
    trial_state[1, e] = ep_xx
    trial_state[2, e] = ep_yy
    trial_state[3, e] = ep_zz
    trial_state[4, e] = ep_xy
    trial_stress[0, e] = sxx
    trial_stress[1, e] = syy
    trial_stress[2, e] = szz
    trial_stress[3, e] = sxy
    c64[0, e] = c11
    c64[1, e] = c12
    c64[2, e] = c16
    c64[3, e] = c22
    c64[4, e] = c26
    c64[5, e] = c66


@wp.kernel
def _up_gather_fint_diag(
    N: int,
    offset: ArrI,
    links: ArrI,
    grad: Arr2D64,
    area: Arr64,
    stress: Arr2D64,
    c64: Arr2D64,
    u_trial: Arr64,
    ext_force: Arr64,
    mask64: Arr64,
    fint: Arr64,
    r64: Arr64,
    inv_diag: Arr2D64,
    res_buckets: Arr64,
    fint_buckets: Arr64,
    bad: ArrI,
):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fx = D64(0.0)
    fy = D64(0.0)
    dxx = D64(0.0)
    dxy = D64(0.0)
    dyy = D64(0.0)
    start = offset[i]
    end = offset[i + 1]
    for ptr in range(start, end):
        code = links[ptr]
        e = code // 3
        lv = code - 3 * e
        dx = grad[lv, e]
        dy = grad[lv + 3, e]
        ar = area[e]
        fx += ar * (dx * stress[0, e] + dy * stress[3, e])
        fy += ar * (dx * stress[3, e] + dy * stress[1, e])
        c11, c12, c16 = c64[0, e], c64[1, e], c64[2, e]
        c22, c26, c66 = c64[3, e], c64[4, e], c64[5, e]
        dxx += ar * (dx * (c11 * dx + c16 * dy) + dy * (c16 * dx + c66 * dy))
        dxy += ar * (dx * (c16 * dx + c12 * dy) + dy * (c66 * dx + c26 * dy))
        dyy += ar * (dx * (c66 * dx + c26 * dy) + dy * (c26 * dx + c22 * dy))

    fint[i] = fx
    fint[N + i] = fy
    if not (
        wp.isfinite(u_trial[i])
        and wp.isfinite(u_trial[N + i])
        and wp.isfinite(fx)
        and wp.isfinite(fy)
    ):
        wp.atomic_max(bad, 0, 1)
    mx = mask64[i]
    my = mask64[N + i]
    rx = mx * (ext_force[i] - fx)
    ry = my * (ext_force[N + i] - fy)
    r64[i] = rx
    r64[N + i] = ry
    b = i & (_BUCKETS - 1)
    wp.atomic_add(res_buckets, b, rx * rx + ry * ry)
    wp.atomic_add(fint_buckets, b, fx * fx + fy * fy)

    # Invert 2x2 block diagonal respecting mask
    if mx == D64(0.0) and my == D64(0.0):
        inv_diag[0, i] = D64(1.0)
        inv_diag[1, i] = D64(0.0)
        inv_diag[2, i] = D64(1.0)
    elif mx == D64(0.0):
        inv_diag[0, i] = D64(1.0)
        inv_diag[1, i] = D64(0.0)
        inv_diag[2, i] = (D64(1.0) / dyy) if dyy > D64(0.0) else D64(1.0)
    elif my == D64(0.0):
        inv_diag[0, i] = (D64(1.0) / dxx) if dxx > D64(0.0) else D64(1.0)
        inv_diag[1, i] = D64(0.0)
        inv_diag[2, i] = D64(1.0)
    else:
        det = dxx * dyy - dxy * dxy
        if det > D64(1e-30) * dxx * dyy and dxx > D64(0.0) and dyy > D64(0.0):
            inv_det = D64(1.0) / det
            inv_diag[0, i] = dyy * inv_det
            inv_diag[1, i] = -dxy * inv_det
            inv_diag[2, i] = dxx * inv_det
        else:
            inv_diag[0, i] = (D64(1.0) / dxx) if dxx > D64(0.0) else D64(1.0)
            inv_diag[1, i] = D64(0.0)
            inv_diag[2, i] = (D64(1.0) / dyy) if dyy > D64(0.0) else D64(1.0)


@wp.kernel
def _up_build_diag_only(
    N: int,
    offset: ArrI,
    links: ArrI,
    grad: Arr2D64,
    area: Arr64,
    c64: Arr2D64,
    mask64: Arr64,
    inv_diag: Arr2D64,
):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    dxx = D64(0.0)
    dxy = D64(0.0)
    dyy = D64(0.0)
    start = offset[i]
    end = offset[i + 1]
    for ptr in range(start, end):
        code = links[ptr]
        e = code // 3
        lv = code - 3 * e
        dx = grad[lv, e]
        dy = grad[lv + 3, e]
        ar = area[e]
        c11, c12, c16 = c64[0, e], c64[1, e], c64[2, e]
        c22, c26, c66 = c64[3, e], c64[4, e], c64[5, e]
        dxx += ar * (dx * (c11 * dx + c16 * dy) + dy * (c16 * dx + c66 * dy))
        dxy += ar * (dx * (c16 * dx + c12 * dy) + dy * (c66 * dx + c26 * dy))
        dyy += ar * (dx * (c66 * dx + c26 * dy) + dy * (c26 * dx + c22 * dy))
    mx = mask64[i]
    my = mask64[N + i]
    if mx == D64(0.0) and my == D64(0.0):
        inv_diag[0, i] = D64(1.0)
        inv_diag[1, i] = D64(0.0)
        inv_diag[2, i] = D64(1.0)
    elif mx == D64(0.0):
        inv_diag[0, i] = D64(1.0)
        inv_diag[1, i] = D64(0.0)
        inv_diag[2, i] = (D64(1.0) / dyy) if dyy > D64(0.0) else D64(1.0)
    elif my == D64(0.0):
        inv_diag[0, i] = (D64(1.0) / dxx) if dxx > D64(0.0) else D64(1.0)
        inv_diag[1, i] = D64(0.0)
        inv_diag[2, i] = D64(1.0)
    else:
        det = dxx * dyy - dxy * dxy
        if det > D64(1e-30) * dxx * dyy and dxx > D64(0.0) and dyy > D64(0.0):
            inv_det = D64(1.0) / det
            inv_diag[0, i] = dyy * inv_det
            inv_diag[1, i] = -dxy * inv_det
            inv_diag[2, i] = dxx * inv_det
        else:
            inv_diag[0, i] = (D64(1.0) / dxx) if dxx > D64(0.0) else D64(1.0)
            inv_diag[1, i] = D64(0.0)
            inv_diag[2, i] = (D64(1.0) / dyy) if dyy > D64(0.0) else D64(1.0)


@wp.kernel
def _tile_finish_f64(partial: Arr64, n_blocks: int, out: Arr64, done: ArrI):
    if done[0] != 0:
        return
    _bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    acc = D64(0.0)
    k = tid
    while k < n_blocks:
        acc += partial[k]
        k += _TILE_DIM
    s = wp.tile_sum(wp.tile(acc))
    wp.tile_store(out, s, offset=0)  # ty: ignore[no-matching-overload]


@wp.kernel
def _up_action_dot_tiled_f64(
    N: int,
    offset: ArrI,
    links: ArrI,
    tri: Arr2DI,
    grad: Arr2D64,
    area: Arr64,
    c64: Arr2D64,
    mask64: Arr64,
    p: Arr64,
    ap: Arr64,
    pap_partial: Arr64,
    done: ArrI,
):
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = D64(0.0)
    if i < N:
        px = p[i]
        py = p[N + i]
        mx = mask64[i]
        my = mask64[N + i]
        fx = D64(0.0)
        fy = D64(0.0)
        if mx != D64(0.0) or my != D64(0.0):
            start = offset[i]
            end = offset[i + 1]
            for ptr in range(start, end):
                code = links[ptr]
                e = code // 3
                lv = code - 3 * e
                n0, n1, n2 = tri[e, 0], tri[e, 1], tri[e, 2]
                u0x, u0y = p[n0], p[N + n0]
                u1x, u1y = p[n1], p[N + n1]
                u2x, u2y = p[n2], p[N + n2]
                dx0, dx1, dx2 = grad[0, e], grad[1, e], grad[2, e]
                dy0, dy1, dy2 = grad[3, e], grad[4, e], grad[5, e]
                ex = dx0 * u0x + dx1 * u1x + dx2 * u2x
                ey = dy0 * u0y + dy1 * u1y + dy2 * u2y
                gam = (
                    dy0 * u0x
                    + dy1 * u1x
                    + dy2 * u2x
                    + dx0 * u0y
                    + dx1 * u1y
                    + dx2 * u2y
                )
                sx = c64[0, e] * ex + c64[1, e] * ey + c64[2, e] * gam
                sy = c64[1, e] * ex + c64[3, e] * ey + c64[4, e] * gam
                sxy = c64[2, e] * ex + c64[4, e] * ey + c64[5, e] * gam
                dx = grad[lv, e]
                dy = grad[lv + 3, e]
                ar = area[e]
                fx += ar * (dx * sx + dy * sxy)
                fy += ar * (dx * sxy + dy * sy)
        ax_out = fx if mx != D64(0.0) else px
        ay_out = fy if my != D64(0.0) else py
        ap[i] = ax_out
        ap[N + i] = ay_out
        dot = px * ax_out + py * ay_out
    s_blk = wp.tile_sum(wp.tile(dot))
    wp.tile_store(pap_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@wp.kernel
def _up_precond_dot_tiled_f64(
    N: int,
    r: Arr64,
    inv_diag: Arr2D64,
    z: Arr64,
    rho_partial: Arr64,
    done: ArrI,
):
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    dot = D64(0.0)
    if i < N:
        rx = r[i]
        ry = r[N + i]
        zx = inv_diag[0, i] * rx + inv_diag[1, i] * ry
        zy = inv_diag[1, i] * rx + inv_diag[2, i] * ry
        z[i] = zx
        z[N + i] = zy
        dot = rx * zx + ry * zy
    s_blk = wp.tile_sum(wp.tile(dot))
    wp.tile_store(rho_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@wp.kernel
def _cg_step_tiled_f64(
    D: int,
    r: Arr64,
    ap: Arr64,
    rho: Arr64,
    pap: Arr64,
    err_partial: Arr64,
    compute_err: int,
    done: ArrI,
):
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    i = bid * _TILE_DIM + tid
    val = D64(0.0)
    if i < D:
        denom = pap[0]
        if denom > D64(0.0):
            alpha = rho[0] / denom
            ri = r[i] - alpha * ap[i]
            r[i] = ri
            if compute_err != 0:
                val = ri * ri
    if compute_err != 0:
        s_blk = wp.tile_sum(wp.tile(val))
        wp.tile_store(err_partial, s_blk, offset=bid)  # ty: ignore[no-matching-overload]


@wp.kernel
def _cg_dir_x_f64(
    x: Arr64, p: Arr64, z: Arr64, next_rho: Arr64, rho: Arr64, pap: Arr64, done: ArrI
):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    denom = pap[0]
    r0 = rho[0]
    if denom <= D64(0.0):
        return
    pi = p[i]
    x[i] = x[i] + (r0 / denom) * pi
    beta = (next_rho[0] / r0) if r0 > D64(0.0) else D64(0.0)
    p[i] = z[i] + beta * pi


@wp.kernel
def _up_action_dot_f64(
    N: int,
    offset: ArrI,
    links: ArrI,
    tri: Arr2DI,
    grad: Arr2D64,
    area: Arr64,
    c64: Arr2D64,
    mask64: Arr64,
    p: Arr64,
    ap: Arr64,
    pap_buckets: Arr64,
    done: ArrI,
):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    px = p[i]
    py = p[N + i]
    mx = mask64[i]
    my = mask64[N + i]
    fx = D64(0.0)
    fy = D64(0.0)
    start = offset[i]
    end = offset[i + 1]
    for ptr in range(start, end):
        code = links[ptr]
        e = code // 3
        lv = code - 3 * e
        n0, n1, n2 = tri[e, 0], tri[e, 1], tri[e, 2]
        u0x, u0y = mask64[n0] * p[n0], mask64[N + n0] * p[N + n0]
        u1x, u1y = mask64[n1] * p[n1], mask64[N + n1] * p[N + n1]
        u2x, u2y = mask64[n2] * p[n2], mask64[N + n2] * p[N + n2]
        dx0, dx1, dx2 = grad[0, e], grad[1, e], grad[2, e]
        dy0, dy1, dy2 = grad[3, e], grad[4, e], grad[5, e]
        ex = dx0 * u0x + dx1 * u1x + dx2 * u2x
        ey = dy0 * u0y + dy1 * u1y + dy2 * u2y
        gam = dy0 * u0x + dy1 * u1x + dy2 * u2x + dx0 * u0y + dx1 * u1y + dx2 * u2y
        sx = c64[0, e] * ex + c64[1, e] * ey + c64[2, e] * gam
        sy = c64[1, e] * ex + c64[3, e] * ey + c64[4, e] * gam
        sxy = c64[2, e] * ex + c64[4, e] * ey + c64[5, e] * gam
        dx = grad[lv, e]
        dy = grad[lv + 3, e]
        ar = area[e]
        fx += ar * (dx * sx + dy * sxy)
        fy += ar * (dx * sxy + dy * sy)
    ax_out = fx if mx != D64(0.0) else px
    ay_out = fy if my != D64(0.0) else py
    ap[i] = ax_out
    ap[N + i] = ay_out
    wp.atomic_add(pap_buckets, i & (_BUCKETS - 1), px * ax_out + py * ay_out)


@wp.kernel
def _up_precond_dot_f64(
    N: int,
    r: Arr64,
    inv_diag: Arr2D64,
    z: Arr64,
    rho_buckets: Arr64,
    done: ArrI,
):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    rx = r[i]
    ry = r[N + i]
    zx = inv_diag[0, i] * rx + inv_diag[1, i] * ry
    zy = inv_diag[1, i] * rx + inv_diag[2, i] * ry
    z[i] = zx
    z[N + i] = zy
    wp.atomic_add(rho_buckets, i & (_BUCKETS - 1), rx * zx + ry * zy)


@wp.kernel
def _cg_step_f64(
    x: Arr64,
    r: Arr64,
    p: Arr64,
    ap: Arr64,
    rho: Arr64,
    pap: Arr64,
    err_buckets: Arr64,
    compute_err: int,
    done: ArrI,
):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    denom = pap[0]
    if denom <= D64(0.0):
        return
    alpha = rho[0] / denom
    x[i] = x[i] + alpha * p[i]
    ri = r[i] - alpha * ap[i]
    r[i] = ri
    if compute_err != 0:
        wp.atomic_add(err_buckets, i & (_BUCKETS - 1), ri * ri)


@wp.kernel
def _cg_dir_f64(p: Arr64, z: Arr64, next_rho: Arr64, rho: Arr64, done: ArrI):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    r0 = rho[0]
    beta = (next_rho[0] / r0) if r0 > D64(0.0) else D64(0.0)
    p[i] = z[i] + beta * p[i]


@wp.kernel
def _cg_check_f64(
    err_sq: Arr64, tol_sq: Arr64, pap: Arr64, done: ArrI, iters: ArrI, stride: int
):
    if done[0] != 0:
        return
    iters[0] = iters[0] + stride
    if err_sq[0] <= tol_sq[0] or pap[0] <= D64(0.0) or not wp.isfinite(err_sq[0]):
        done[0] = 1


@wp.kernel
def _add_f64(u: Arr64, dx: Arr64, mask64: Arr64):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    u[i] = u[i] + mask64[i] * dx[i]


@wp.kernel
def _up_update_work(
    N: int,
    h: D64,
    tri: Arr2DI,
    grad: Arr2D64,
    u_old: Arr64,
    u_trial: Arr64,
    old_stress: Arr2D64,
    trial_stress: Arr2D64,
    old_state: Arr2D64,
    trial_state: Arr2D64,
    wm: Arr2D64,
):
    e = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n0, n1, n2 = tri[e, 0], tri[e, 1], tri[e, 2]
    dx0, dx1, dx2 = grad[0, e], grad[1, e], grad[2, e]
    dy0, dy1, dy2 = grad[3, e], grad[4, e], grad[5, e]
    dex = (
        dx0 * (u_trial[n0] - u_old[n0])
        + dx1 * (u_trial[n1] - u_old[n1])
        + dx2 * (u_trial[n2] - u_old[n2])
    )
    dey = (
        dy0 * (u_trial[N + n0] - u_old[N + n0])
        + dy1 * (u_trial[N + n1] - u_old[N + n1])
        + dy2 * (u_trial[N + n2] - u_old[N + n2])
    )
    dgam = (
        dy0 * (u_trial[n0] - u_old[n0])
        + dy1 * (u_trial[n1] - u_old[n1])
        + dy2 * (u_trial[n2] - u_old[n2])
        + dx0 * (u_trial[N + n0] - u_old[N + n0])
        + dx1 * (u_trial[N + n1] - u_old[N + n1])
        + dx2 * (u_trial[N + n2] - u_old[N + n2])
    )
    s0 = D64(0.5) * (old_stress[0, e] + trial_stress[0, e])
    s1 = D64(0.5) * (old_stress[1, e] + trial_stress[1, e])
    s2 = D64(0.5) * (old_stress[2, e] + trial_stress[2, e])
    s3 = D64(0.5) * (old_stress[3, e] + trial_stress[3, e])
    total = s0 * dex + s1 * dey + s3 * dgam
    plastic = (
        s0 * (trial_state[1, e] - old_state[1, e])
        + s1 * (trial_state[2, e] - old_state[2, e])
        + s2 * (trial_state[3, e] - old_state[3, e])
        + s3 * (trial_state[4, e] - old_state[4, e])
    )
    dp = trial_state[0, e] - old_state[0, e]
    stored = D64(0.5) * h * (trial_state[0, e] + old_state[0, e]) * dp
    wm[0, e] = wm[0, e] + total
    wm[1, e] = wm[1, e] + total - plastic
    wm[2, e] = wm[2, e] + stored
    wm[3, e] = wm[3, e] + plastic - stored


@wp.kernel
def _up_strain6(N: int, tri: Arr2DI, grad: Arr2D64, u: Arr64, out6: Arr2D64):
    e = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n0, n1, n2 = tri[e, 0], tri[e, 1], tri[e, 2]
    dx0, dx1, dx2 = grad[0, e], grad[1, e], grad[2, e]
    dy0, dy1, dy2 = grad[3, e], grad[4, e], grad[5, e]
    out6[0, e] = dx0 * u[n0] + dx1 * u[n1] + dx2 * u[n2]
    out6[1, e] = dy0 * u[N + n0] + dy1 * u[N + n1] + dy2 * u[N + n2]
    out6[2, e] = D64(0.0)
    out6[3, e] = (
        dy0 * u[n0]
        + dy1 * u[n1]
        + dy2 * u[n2]
        + dx0 * u[N + n0]
        + dx1 * u[N + n1]
        + dx2 * u[N + n2]
    )
    out6[4, e] = D64(0.0)
    out6[5, e] = D64(0.0)


@wp.kernel
def _up_grad4(N: int, tri: Arr2DI, grad: Arr2D64, u: Arr64, out4: Arr2D64):
    e = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n0, n1, n2 = tri[e, 0], tri[e, 1], tri[e, 2]
    out4[0, e] = grad[0, e] * u[n0] + grad[1, e] * u[n1] + grad[2, e] * u[n2]
    out4[1, e] = grad[3, e] * u[n0] + grad[4, e] * u[n1] + grad[5, e] * u[n2]
    out4[2, e] = (
        grad[0, e] * u[N + n0] + grad[1, e] * u[N + n1] + grad[2, e] * u[N + n2]
    )
    out4[3, e] = (
        grad[3, e] * u[N + n0] + grad[4, e] * u[N + n1] + grad[5, e] * u[N + n2]
    )


@wp.kernel
def _up_vec_from_s3(
    N: int,
    offset: ArrI,
    links: ArrI,
    grad: Arr2D64,
    area: Arr64,
    s3: Arr2D64,
    out: Arr64,
):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fx = D64(0.0)
    fy = D64(0.0)
    for ptr in range(offset[i], offset[i + 1]):
        code = links[ptr]
        e = code // 3
        lv = code - 3 * e
        dx = grad[lv, e]
        dy = grad[lv + 3, e]
        ar = area[e]
        fx += ar * (dx * s3[0, e] + dy * s3[2, e])
        fy += ar * (dx * s3[2, e] + dy * s3[1, e])
    out[i] = fx
    out[N + i] = fy


@wp.kernel
def _init_tol_f64(res_sq: Arr64, tol_sq: Arr64, rtol2: D64, floor_sq: D64):
    val = res_sq[0] * rtol2
    tol_sq[0] = max(floor_sq, val)


def _tri3_geometry(
    nodes: np.ndarray, elements: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute shape gradients (6, L), area (L,) and CSR node->element adjacency."""
    tri = np.ascontiguousarray(elements, dtype=np.int32)
    x = np.asarray(nodes, dtype=np.float64)
    n_nodes = len(x)
    n_elem = len(tri)
    x0, x1, x2 = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    det = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x1[:, 1] - x0[:, 1]) * (
        x2[:, 0] - x0[:, 0]
    )
    if np.any(det == 0.0) or not np.isfinite(det).all():
        raise ValueError("degenerate tri3 element")
    area = np.abs(det) * 0.5
    grad = np.empty((6, n_elem), dtype=np.float64)
    grad[0] = (x1[:, 1] - x2[:, 1]) / det
    grad[1] = (x2[:, 1] - x0[:, 1]) / det
    grad[2] = (x0[:, 1] - x1[:, 1]) / det
    grad[3] = (x2[:, 0] - x1[:, 0]) / det
    grad[4] = (x0[:, 0] - x2[:, 0]) / det
    grad[5] = (x1[:, 0] - x0[:, 0]) / det

    flat = tri.ravel()
    counts = np.bincount(flat, minlength=n_nodes)
    offset = np.empty(n_nodes + 1, dtype=np.int32)
    offset[0] = 0
    np.cumsum(counts, out=offset[1:])
    order = np.argsort(flat, kind="stable")
    links = order.astype(np.int32)
    return grad, area, offset, links


class UnstructuredWarpPlane:
    """FP64 Tri3 PCG with block Jacobi and optional auxiliary-grid correction."""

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
    ):
        self.device = device
        self.force_scale = lambda norm: max(norm, 1.0)
        self.N = len(nodes)
        self.D = 2 * self.N
        self.L = len(elements)
        self.g = young / (2.0 * (1.0 + poisson))
        self.k = young / (3.0 * (1.0 - 2.0 * poisson))
        self.sy = float(yield_stress)
        self.h = float(hardening)
        self.is_eliso = int(is_eliso)
        self.has_trial = False
        self.has_committed_tangent = False

        grad, area, offset, links = _tri3_geometry(nodes, elements)
        with wp.ScopedDevice(device):
            self.tri = wp.array(
                np.ascontiguousarray(elements, dtype=np.int32), dtype=I32
            )
            self.grad = wp.array(grad, dtype=D64)
            self.area = wp.array(area, dtype=D64)
            self.offset = wp.array(offset, dtype=I32)
            self.links = wp.array(links, dtype=I32)
            self.u = wp.zeros(self.D, dtype=D64)
            self.trial_u = wp.zeros(self.D, dtype=D64)
            self.u_bc = wp.zeros(self.D, dtype=D64)
            self.old_state = wp.zeros((5, self.L), dtype=D64)
            self.trial_state = wp.zeros((5, self.L), dtype=D64)
            self.old_stress = wp.zeros((4, self.L), dtype=D64)
            self.trial_stress = wp.zeros((4, self.L), dtype=D64)
            self.wm = wp.zeros((4, self.L), dtype=D64)
            self.fint = wp.zeros(self.D, dtype=D64)
            self.trial_fint = wp.zeros(self.D, dtype=D64)
            self.ext_force = wp.zeros(self.D, dtype=D64)
            self.c64 = wp.zeros((6, self.L), dtype=D64)
            self.c_comm = wp.zeros((6, self.L), dtype=D64)
            self.inv_diag = wp.zeros((3, self.N), dtype=D64)
            self.mask64 = wp.zeros(self.D, dtype=D64)
            self.r64 = wp.zeros(self.D, dtype=D64)
            self.x64 = wp.zeros(self.D, dtype=D64)
            self.p64 = wp.zeros(self.D, dtype=D64)
            self.ap64 = wp.zeros(self.D, dtype=D64)
            self.z64 = wp.zeros(self.D, dtype=D64)
            self.res_buckets = wp.zeros(_BUCKETS, dtype=D64)
            self.fint_buckets = wp.zeros(_BUCKETS, dtype=D64)
            self.pap_buckets = wp.zeros(_BUCKETS, dtype=D64)
            self.rho_buckets = wp.zeros(_BUCKETS, dtype=D64)
            self.err_buckets = wp.zeros(_BUCKETS, dtype=D64)
            self.n_blocks_n = (self.N + _TILE_DIM - 1) // _TILE_DIM
            self.n_blocks_d = (self.D + _TILE_DIM - 1) // _TILE_DIM
            self.pap_partial = wp.zeros(self.n_blocks_n, dtype=D64)
            self.rho_partial = wp.zeros(self.n_blocks_n, dtype=D64)
            self.err_partial = wp.zeros(self.n_blocks_d, dtype=D64)
            self._use_tiled = wp.get_device(device).is_cuda
            self.res_sq = wp.zeros(1, dtype=D64)
            self.fint_sq = wp.zeros(1, dtype=D64)
            self.rho = wp.zeros(1, dtype=D64)
            self.next_rho = wp.zeros(1, dtype=D64)
            self.pap = wp.zeros(1, dtype=D64)
            self.err_sq = wp.zeros(1, dtype=D64)
            self.tol_sq = wp.zeros(1, dtype=D64)
            self.done = wp.zeros(1, dtype=I32)
            self.cg_iters = wp.zeros(1, dtype=I32)
            self.bad = wp.zeros(1, dtype=I32)
            self.point_eval: Any = None
            self._scratch6: Any = None
            self._s3: Any = None
            self.cg_graph: Any = None
            degree = int(np.diff(offset).max())
            self.packed = self._use_tiled and self.N >= 512 and degree <= 32
            if self.packed:
                shape = (2 * degree + 2, self.N)
                self.packed_cols = wp.zeros(shape, dtype=I32)
                self.packed_blocks = wp.empty(shape, dtype=wp.mat22d)
            self._hybrid_scaled = False
            self.grid = (
                plane_accel.PlaneGrid(nodes, young)
                if self._use_tiled and self.N >= 1024
                else None
            )
            self.set_mask(fixed_mask)
            self._build_graph()

    def set_mask(self, fixed_mask: np.ndarray) -> None:
        free = (~np.asarray(fixed_mask, dtype=bool).ravel()).astype(np.float64)
        self.mask64.assign(free)
        if self.grid is not None:
            self._grid_fixed = np.asarray(fixed_mask, dtype=bool).copy()
            self.grid.set_mask(self._grid_fixed)

    def _run_cg_batch_unpacked(self, batch: int) -> None:
        rho_a, rho_b = self.rho, self.next_rho
        for k in range(1, batch + 1):
            do_check = 1 if (k % 16 == 0 or k == batch) else 0
            if self._use_tiled:
                if self.packed:
                    wp.launch_tiled(
                        plane_accel.action,
                        dim=[self.n_blocks_n],
                        inputs=[
                            self.N,
                            self.packed_cols,
                            self.packed_blocks,
                            self.mask64,
                            self.p64,
                            self.ap64,
                            self.pap_partial,
                            self.done,
                        ],
                        block_dim=_TILE_DIM,
                    )
                else:
                    wp.launch_tiled(
                        _up_action_dot_tiled_f64,
                        dim=[self.n_blocks_n],
                        inputs=[
                            self.N,
                            self.offset,
                            self.links,
                            self.tri,
                            self.grad,
                            self.area,
                            self.c64,
                            self.mask64,
                            self.p64,
                            self.ap64,
                            self.pap_partial,
                            self.done,
                        ],
                        block_dim=_TILE_DIM,
                    )
                wp.launch_tiled(
                    _tile_finish_f64,
                    dim=[1],
                    inputs=[self.pap_partial, self.n_blocks_n, self.pap, self.done],
                    block_dim=_TILE_DIM,
                )
                wp.launch_tiled(
                    _cg_step_tiled_f64,
                    dim=[self.n_blocks_d],
                    inputs=[
                        self.D,
                        self.r64,
                        self.ap64,
                        rho_a,
                        self.pap,
                        self.err_partial,
                        do_check,
                        self.done,
                    ],
                    block_dim=_TILE_DIM,
                )
                if do_check:
                    wp.launch_tiled(
                        _tile_finish_f64,
                        dim=[1],
                        inputs=[
                            self.err_partial,
                            self.n_blocks_d,
                            self.err_sq,
                            self.done,
                        ],
                        block_dim=_TILE_DIM,
                    )
                if self.grid is not None:
                    self.grid.apply(self)
                else:
                    wp.launch_tiled(
                        _up_precond_dot_tiled_f64,
                        dim=[self.n_blocks_n],
                        inputs=[
                            self.N,
                            self.r64,
                            self.inv_diag,
                            self.z64,
                            self.rho_partial,
                            self.done,
                        ],
                        block_dim=_TILE_DIM,
                    )
                wp.launch_tiled(
                    _tile_finish_f64,
                    dim=[1],
                    inputs=[self.rho_partial, self.n_blocks_n, rho_b, self.done],
                    block_dim=_TILE_DIM,
                )
                wp.launch(
                    _cg_dir_x_f64,
                    self.D,
                    inputs=[
                        self.x64,
                        self.p64,
                        self.z64,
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
                            self.done,
                            self.cg_iters,
                            16,
                        ],
                    )
            else:
                self.pap_buckets.zero_()
                wp.launch(
                    _up_action_dot_f64,
                    self.N,
                    inputs=[
                        self.N,
                        self.offset,
                        self.links,
                        self.tri,
                        self.grad,
                        self.area,
                        self.c64,
                        self.mask64,
                        self.p64,
                        self.ap64,
                        self.pap_buckets,
                        self.done,
                    ],
                )
                wp.launch(_zero_scalar64, 1, inputs=[self.pap])
                wp.launch(_finish_sum64, _BUCKETS, inputs=[self.pap_buckets, self.pap])
                if do_check:
                    self.err_buckets.zero_()
                wp.launch(
                    _cg_step_f64,
                    self.D,
                    inputs=[
                        self.x64,
                        self.r64,
                        self.p64,
                        self.ap64,
                        rho_a,
                        self.pap,
                        self.err_buckets,
                        do_check,
                        self.done,
                    ],
                )
                if do_check:
                    wp.launch(_zero_scalar64, 1, inputs=[self.err_sq])
                    wp.launch(
                        _finish_sum64, _BUCKETS, inputs=[self.err_buckets, self.err_sq]
                    )
                    wp.launch(
                        _cg_check_f64,
                        1,
                        inputs=[
                            self.err_sq,
                            self.tol_sq,
                            self.pap,
                            self.done,
                            self.cg_iters,
                            16,
                        ],
                    )
                self.rho_buckets.zero_()
                wp.launch(
                    _up_precond_dot_f64,
                    self.N,
                    inputs=[
                        self.N,
                        self.r64,
                        self.inv_diag,
                        self.z64,
                        self.rho_buckets,
                        self.done,
                    ],
                )
                wp.launch(_zero_scalar64, 1, inputs=[rho_b])
                wp.launch(_finish_sum64, _BUCKETS, inputs=[self.rho_buckets, rho_b])
                wp.launch(
                    _cg_dir_f64,
                    self.D,
                    inputs=[self.p64, self.z64, rho_b, rho_a, self.done],
                )
            rho_a, rho_b = rho_b, rho_a

    def _build_graph(self) -> None:
        if not wp.get_device(self.device).is_cuda:
            return
        with wp.ScopedDevice(self.device):
            self.done.fill_(1)
            self._run_cg_batch_unpacked(16)
            wp.synchronize()
            was_gc = gc.isenabled()
            gc.disable()
            try:
                with wp.ScopedCapture(force_module_load=False) as cap:
                    self._run_cg_batch_unpacked(16)
                self.cg_graph = cap.graph
            finally:
                if was_gc:
                    gc.enable()
            self.done.zero_()

    def _solve_cg_f64(self, rtol: float, max_cg: int, floor_sq: float = 1e-32) -> int:
        wp.launch(
            _init_tol_f64,
            1,
            inputs=[self.res_sq, self.tol_sq, D64(rtol * rtol), D64(floor_sq)],
        )
        if self.packed:
            wp.launch(
                plane_accel.assemble,
                self.N,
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
        if self._use_tiled:
            if self.grid is not None:
                self.grid.apply(self)
            else:
                wp.launch_tiled(
                    _up_precond_dot_tiled_f64,
                    dim=[self.n_blocks_n],
                    inputs=[
                        self.N,
                        self.r64,
                        self.inv_diag,
                        self.z64,
                        self.rho_partial,
                        self.done,
                    ],
                    block_dim=_TILE_DIM,
                )
            wp.launch_tiled(
                _tile_finish_f64,
                dim=[1],
                inputs=[self.rho_partial, self.n_blocks_n, self.rho, self.done],
                block_dim=_TILE_DIM,
            )
        else:
            self.rho_buckets.zero_()
            wp.launch(
                _up_precond_dot_f64,
                self.N,
                inputs=[
                    self.N,
                    self.r64,
                    self.inv_diag,
                    self.z64,
                    self.rho_buckets,
                    self.done,
                ],
            )
            wp.launch(_zero_scalar64, 1, inputs=[self.rho])
            wp.launch(_finish_sum64, _BUCKETS, inputs=[self.rho_buckets, self.rho])
        wp.copy(self.p64, self.z64)
        batches = max(1, (max_cg + 15) // 16)
        for _ in range(batches):
            if self.cg_graph is not None:
                wp.capture_launch(self.cg_graph)
            else:
                self._run_cg_batch_unpacked(16)
            if int(self.done.numpy()[0]):
                break
        return int(self.cg_iters.numpy()[0])

    def advance(
        self,
        *,
        ext_force: np.ndarray | None,
        u_bc: np.ndarray | None,
        tol_nr: float,
        max_subiter: int,
        cg_rtol: float = 1e-10,
    ) -> tuple[bool, int, int, float]:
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
                self.D,
                inputs=[self.u, self.trial_u, self.u_bc, self.mask64, has_bc],
            )
            self.bad.zero_()
            total_cg = 0
            last_err = float("inf")
            max_cg = max(512, 4 * self.N)

            for it in range(max_subiter + 1):
                if it == 0 and has_bc != 0 and self.is_eliso == 0:
                    pred_mode = 2 if self.has_committed_tangent else 1
                else:
                    pred_mode = 0
                if self.point_eval is not None:
                    self.point_eval(self._strain6_device(self.trial_u))
                else:
                    wp.launch(
                        _up_eval_mat,
                        self.L,
                        inputs=[
                            self.N,
                            D64(self.g),
                            D64(self.k),
                            D64(self.sy),
                            D64(self.h),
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
                    self.N,
                    inputs=[
                        self.N,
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
                wp.launch(
                    _finish_sum64, _BUCKETS, inputs=[self.res_buckets, self.res_sq]
                )
                wp.launch(
                    _finish_sum64, _BUCKETS, inputs=[self.fint_buckets, self.fint_sq]
                )
                res_norm = float(np.sqrt(max(0.0, float(self.res_sq.numpy()[0]))))
                fint_norm = float(np.sqrt(max(0.0, float(self.fint_sq.numpy()[0]))))
                if int(self.bad.numpy()[0]) or not np.isfinite(res_norm):
                    self.has_trial = False
                    return False, it, total_cg, float("inf")
                force_scale = self.force_scale(fint_norm)
                last_err = res_norm / force_scale
                if pred_mode == 0 and last_err <= tol_nr:
                    self.has_trial = True
                    return True, it, total_cg, last_err
                if it == max_subiter:
                    break
                newton_target = tol_nr * force_scale
                floor_sq = (0.01 * newton_target) ** 2
                total_cg += self._solve_cg_f64(cg_rtol, max_cg, floor_sq=floor_sq)
                wp.launch(
                    _add_f64, self.D, inputs=[self.trial_u, self.x64, self.mask64]
                )

            self.has_trial = False
            return False, max_subiter, total_cg, last_err

    def commit(self) -> None:
        if not self.has_trial:
            return
        with wp.ScopedDevice(self.device):
            wp.launch(
                _up_update_work,
                self.L,
                inputs=[
                    self.N,
                    D64(self.h),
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

    def rollback(self) -> None:
        self.has_trial = False

    def download_u(self) -> np.ndarray:
        return (self.trial_u if self.has_trial else self.u).numpy()

    def download_stress4(self) -> np.ndarray:
        return (self.trial_stress if self.has_trial else self.old_stress).numpy()

    def download_stress6_into(self, dst: np.ndarray) -> np.ndarray:
        src = self.trial_stress if self.has_trial else self.old_stress
        wp.copy(wp.array(dst[:4], copy=False, device="cpu"), src)
        dst[4:] = 0.0
        wp.synchronize()
        return dst

    def download_p(self) -> np.ndarray:
        src = self.trial_state if self.has_trial else self.old_state
        return src[0].numpy()

    def download_state5(self) -> np.ndarray:
        return (self.trial_state if self.has_trial else self.old_state).numpy()

    def download_wm(self) -> np.ndarray:
        return self.wm.numpy()

    def download_fint(self) -> np.ndarray:
        return (self.trial_fint if self.has_trial else self.fint).numpy()

    def download_strain6(self) -> np.ndarray:
        return self._strain6_device(self.trial_u if self.has_trial else self.u).numpy()

    def _strain6_device(self, src):
        with wp.ScopedDevice(self.device):
            if self._scratch6 is None:
                self._scratch6 = wp.empty((6, self.L), dtype=D64)
            wp.launch(
                _up_strain6,
                self.L,
                inputs=[self.N, self.tri, self.grad, src, self._scratch6],
            )
            return self._scratch6

    def hybrid_grad(self, u_host: np.ndarray) -> np.ndarray:
        with wp.ScopedDevice(self.device):
            if self._scratch6 is None:
                self._scratch6 = wp.empty((6, self.L), dtype=D64)
            self.x64.assign(np.ascontiguousarray(u_host, dtype=np.float64))
            wp.launch(
                _up_grad4,
                self.L,
                inputs=[self.N, self.tri, self.grad, self.x64, self._scratch6],
            )
            out4 = self._scratch6[:4].numpy()
            grad = np.zeros((3, 3, self.L), dtype=np.float64)
            grad[0, 0] = out4[0]
            grad[0, 1] = out4[1]
            grad[1, 0] = out4[2]
            grad[1, 1] = out4[3]
            return grad

    def hybrid_vector(self, s3_host: np.ndarray) -> np.ndarray:
        with wp.ScopedDevice(self.device):
            if self._s3 is None:
                self._s3 = wp.empty((3, self.L), dtype=D64)
            self._s3.assign(np.ascontiguousarray(s3_host, dtype=np.float64))
            wp.launch(
                _up_vec_from_s3,
                self.N,
                inputs=[
                    self.N,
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
        rhs_norm = float(np.linalg.norm(rhs_host))
        if rhs_norm == 0.0:
            return np.zeros(self.D, dtype=np.float64)
        with wp.ScopedDevice(self.device):
            # A user-defined law has no known Young modulus at attachment.
            # Scale its coarse correction once from the first axial tangent.
            if self.grid is not None and not self._hybrid_scaled:
                scale = float(np.mean(c6_host[0]))
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError("PCG requires a positive finite axial stiffness")
                self.grid.young = scale
                self.grid.set_mask(self._grid_fixed)
                self._hybrid_scaled = True
            self.c64.assign(np.ascontiguousarray(c6_host, dtype=np.float64))
            wp.launch(
                _up_build_diag_only,
                self.N,
                inputs=[
                    self.N,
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
            self._solve_cg_f64(rtol, max(512, 4 * self.N))
            return self.x64.numpy()
