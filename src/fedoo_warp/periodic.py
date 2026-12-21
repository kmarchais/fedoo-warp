"""Pure-Warp 3D linear & nonlinear periodic homogenization (hex8, hex20, tet4, tet10)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp
from simcoon_warp.chaboche import _epcha_primal, epcha_consistent_tangent, vec6d
from simcoon_warp.hyperelastic import neohc_cauchy_and_pk1
from simcoon_warp.plasticity import epicp_3d_point
from simcoon_warp.viscoelastic import (
    isotropic_3d,
    visco_coefficients,
    visco_point_update,
)
from warp.optim.linear import LinearOperator, cg, preconditioner
from warp.sparse import bsr_from_triplets

from .solid_kernels import (
    I3,
    D,
    M,
    V,
    _reference_rule,
    _solid_assemble_general,
    _solid_geom,
    _voigt_idx,
)

_IJ = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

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


def periodic_mapping(mesh: Any) -> tuple[np.ndarray, int]:
    """Identify periodic node pairs on a unit cube [0, 1]^3 with matching opposite faces."""
    x = np.asarray(mesh.nodes, dtype=np.float64)
    if not np.isfinite(x).all() or np.any((x < -1e-12) | (x > 1.0 + 1e-12)):
        raise ValueError("periodic_mapping expects unit cube [0, 1]^3")
    if len(np.unique(np.round(x, 12), axis=0)) != len(x):
        raise ValueError("duplicate periodic coordinates")
    folded = np.where(np.abs(x - 1.0) <= 1e-12, 0.0, x)
    unique, ids, counts = np.unique(
        np.round(folded, 12), axis=0, return_inverse=True, return_counts=True
    )
    if not np.array_equal(
        counts, 2 ** np.sum(unique == 0.0, axis=1)
    ) or not np.array_equal(unique[0], [0.0, 0.0, 0.0]):
        raise ValueError("opposite faces must match on [0, 1]^3")
    return ids.ravel()[mesh.elements].astype(np.int32), len(unique)


@wp.kernel
def _pbpx_restrict(x: ArrV, b: ArrV, m: int):
    t = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n = 2 * m
    i = 2 * (t // (m * m))
    j = 2 * ((t // m) % m)
    k = 2 * (t % m)
    total = V()
    for a in range(3):
        for d in range(3):
            for e in range(3):
                q = ((i + a + n - 1) % n * n + (j + d + n - 1) % n) * n + (
                    k + e + n - 1
                ) % n
                w = (2 - wp.abs(a - 1)) * (2 - wp.abs(d - 1)) * (2 - wp.abs(e - 1))
                total += x[q] * D(w)
    b[t] = total * D(0.125)


@wp.kernel
def _pbpx_prolong(coarse: ArrV, x: ArrV, n: int, scale: D):
    t = int(wp.tid())  # ty: ignore[invalid-argument-type]
    m = n // 2
    i = t // (n * n)
    j = (t // n) % n
    k = t % n
    val = V()
    for a in range(2):
        for d in range(2):
            for e in range(2):
                q = (((i + a) // 2 % m) * m + (j + d) // 2 % m) * m + (k + e) // 2 % m
                val += coarse[q]
    x[t] = x[t] * scale + val * D(0.125)


@wp.kernel
def _pbpx_anchor(rhs: ArrV, total: ArrV):
    rhs[0] -= total[0]


@wp.kernel
def _pbpx_pin(corr: ArrV, out: ArrV):
    i = wp.tid()
    out[i] = corr[i] - corr[0]


@wp.kernel
def _pbpx_scatter(x: ArrV, indices: ArrI, fine: ArrV):
    i = wp.tid()
    fine[indices[i]] = x[i]


@wp.kernel
def _pbpx_gather(fine: ArrV, indices: ArrI, out: ArrV):
    i = wp.tid()
    out[i] = fine[indices[i]] - fine[0]


def periodic_bpx(side: int, coordinates: np.ndarray | None = None) -> LinearOperator:
    """Periodic additive geometric multigrid (BPX) preconditioner for regular nested cells."""
    if side < 4 or side % 2:
        raise ValueError("periodic BPX requires even nested lattice side >= 4")
    indices = None
    count = side**3
    if coordinates is not None:
        ijk = np.rint(coordinates * side).astype(int)
        if not np.allclose(ijk, coordinates * side, rtol=0.0, atol=1e-9):
            raise ValueError("periodic BPX requires nodes on the nested lattice")
        ids = np.asarray(np.ravel_multi_index(ijk.T, (side,) * 3), dtype=np.int32)
        if int(ids[0]) != 0 or len(np.unique(ids)) != len(ids):
            raise ValueError("invalid periodic BPX lattice embedding")
        count = len(ids)
        indices = wp.array(ids, dtype=wp.int32)
    levels = [(side, wp.empty(side**3, dtype=V))]
    cur = side
    while cur > 3 and cur % 2 == 0:
        cur //= 2
        levels.append((cur, wp.empty(cur**3, dtype=V)))
    total = wp.empty(1, dtype=V)
    n0, fine = levels[0]

    def apply(x, y, z, alpha, beta):
        if alpha != 1 or beta != 0:
            raise ValueError("only PCG preconditioning is supported")
        if indices is None:
            wp.copy(fine, x)
        else:
            fine.zero_()
            wp.launch(_pbpx_scatter, count, inputs=[x, indices, fine])
        wp.utils.array_sum(x, out=total)
        wp.launch(_pbpx_anchor, 1, inputs=[fine, total])
        prev = fine
        for m, buf in levels[1:]:
            wp.launch(_pbpx_restrict, m**3, inputs=[prev, buf, m])
            prev = buf
        for m, buf in reversed(levels[:-1]):
            wp.launch(
                _pbpx_prolong, m**3, inputs=[prev, buf, m, D(float(m) / float(cur))]
            )
            prev = buf
        if indices is None:
            wp.launch(_pbpx_pin, n0**3, inputs=[fine, z])
        else:
            wp.launch(_pbpx_gather, count, inputs=[fine, indices, z])

    return LinearOperator((3 * count, 3 * count), D, wp.get_device(), apply)


@wp.kernel
def _per_blocks_iso(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    mat: Arr2DD,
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
    blk = M()
    if i != 0 and j != 0:
        bulk = mat[e, 0]
        shear = mat[e, 1]
        lam = bulk - D(2.0) * shear / D(3.0)
        for q in range(nq):
            wq = weight[e, q]
            gx = grad[e, q, a]
            gy = grad[e, q, b]
            dot_xy = wp.dot(gx, gy)
            for r in range(3):
                for s in range(3):
                    blk[r, s] = blk[r, s] + wq * (
                        lam * gx[r] * gy[s]
                        + shear * (gx[s] * gy[r] + (dot_xy if r == s else D(0.0)))
                    )
    elif i == j and a == b:
        blk = I3
    blocks[idx] = blk


@wp.kernel
def _per_response_iso(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    mat: Arr2DD,
    u: ArrV,
    macro: M,
    rhs: ArrV,
    avg_stress: ArrM,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    strain = macro
    for a in range(width):
        v = wp.outer(u[cells[e, a]], grad[e, q, a])
        strain += (v + wp.transpose(v)) * D(0.5)  # ty: ignore[unsupported-operator]
    sig = isotropic_3d(strain, mat[e, 0], mat[e, 1]) * weight[e, q]
    avg_stress[e * weight.shape[1] + q] = sig
    for a in range(width):
        if cells[e, a] != 0:
            wp.atomic_add(rhs, cells[e, a], -(sig * grad[e, q, a]))


@wp.kernel
def _per_eval_neohc(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    phases: ArrI,
    phase_props: Arr2DD,
    u: ArrV,
    macro: M,
    tang81: Arr2DD,
    rhs: ArrV,
    avg_stress: Arr2DD,
    bad: ArrI,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    ph = phases[e]
    mu0 = phase_props[ph, 0]
    kappa = phase_props[ph, 1]
    F = I3 + macro
    for a in range(width):
        F += wp.outer(u[cells[e, a]], grad[e, q, a])
    ok, cauchy, pk1, invT, J, mu, v, tr = neohc_cauchy_and_pk1(mu0, kappa, F)
    if ok == 0:
        wp.atomic_max(bad, 0, 1)
        return
    wq = weight[e, q]
    for k in range(6):
        avg_stress[k, t] = cauchy[k] * wq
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
                    tang81[t, 9 * row9 + col9] = (
                        (mu if (i == k and j == l) else D(0.0))
                        - (D(2.0) * mu / D(3.0)) * (x * F[k, l] + y * F[i, j])
                        + c_bulk * x * y
                        - c_iso * invT[i, l] * invT[k, j]
                    )
    for a in range(width):
        if cells[e, a] != 0:
            wp.atomic_add(rhs, cells[e, a], -(pk1 * grad[e, q, a]) * wq)


@wp.kernel
def _per_eval_epcha(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    phases: ArrI,
    phase_props: Arr2DD,
    u: ArrV,
    macro: M,
    old_strain: Arr2DD,
    old_state: Arr2DD,
    trial_strain: Arr2DD,
    trial_state: Arr2DD,
    tang81: Arr2DD,
    rhs: ArrV,
    avg_stress: Arr2DD,
    bad: ArrI,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    ph = phases[e]
    du = macro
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
        phase_props[ph, 0],
        phase_props[ph, 1],
        phase_props[ph, 3],
        phase_props[ph, 4],
        phase_props[ph, 5],
        phase_props[ph, 6],
        phase_props[ph, 7],
        phase_props[ph, 8],
        phase_props[ph, 9],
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
        phase_props[ph, 0],
        phase_props[ph, 1],
        phase_props[ph, 3],
        phase_props[ph, 4],
        phase_props[ph, 5],
        phase_props[ph, 6],
        phase_props[ph, 7],
        phase_props[ph, 8],
        phase_props[ph, 9],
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
    trial_state[1, t] = p_new
    wq = weight[e, q]
    for k in range(6):
        trial_strain[k, t] = en[k]
        trial_state[2 + k, t] = ep_new[k]
        trial_state[8 + k, t] = a1_new[k]
        trial_state[14 + k, t] = a2_new[k]
        avg_stress[k, t] = s_out[k] * wq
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
    for a in range(width):
        if cells[e, a] != 0:
            wp.atomic_add(rhs, cells[e, a], -(sig * grad[e, q, a]) * wq)


@wp.kernel
def _per_eval_epicp(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    phases: ArrI,
    phase_props: Arr2DD,
    u: ArrV,
    macro: M,
    old_strain: Arr2DD,
    old_state: Arr2DD,
    trial_strain: Arr2DD,
    trial_state: Arr2DD,
    tang81: Arr2DD,
    rhs: ArrV,
    avg_stress: Arr2DD,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    ph = phases[e]
    du = macro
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
    ep0 = vec6d(
        old_state[2, t],
        old_state[3, t],
        old_state[4, t],
        old_state[5, t],
        old_state[6, t],
        old_state[7, t],
    )
    zero = vec6d(D(0.0))
    young = phase_props[ph, 0]
    nu = phase_props[ph, 1]
    bulk = young / (D(3.0) * (D(1.0) - D(2.0) * nu))
    shear = young / (D(2.0) * (D(1.0) + nu))
    s_out, p_new, ep_new, c, _w0, _w1, _w2, _w3 = epicp_3d_point(
        en,
        eo,
        zero,
        old_state[1, t],
        ep0,
        bulk,
        shear,
        phase_props[ph, 3],
        phase_props[ph, 4],
        phase_props[ph, 5] == D(0.5),
    )
    trial_state[1, t] = p_new
    wq = weight[e, q]
    for k in range(6):
        trial_strain[k, t] = en[k]
        trial_state[2 + k, t] = ep_new[k]
        avg_stress[k, t] = s_out[k] * wq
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
    for a in range(width):
        if cells[e, a] != 0:
            wp.atomic_add(rhs, cells[e, a], -(sig * grad[e, q, a]) * wq)


@wp.kernel
def _per_eval_visco(
    cells: Arr2DI,
    grad: Arr3DV,
    weight: Arr2DD,
    phases: ArrI,
    mat: Arr2DD,
    zener: int,
    dt: D,
    u: ArrV,
    macro: M,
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
    rhs: ArrV,
    avg_stress: Arr2DD,
    write_trial: int,
):
    e, q = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    ne = cells.shape[0]
    width = cells.shape[1]
    t = q * ne + e
    du = macro
    for a in range(width):
        du += wp.outer(u[cells[e, a]], grad[e, q, a])
    strain = (du + wp.transpose(du)) * D(0.5)
    sig = visco_point_update(
        t,
        phases[e] * (ev_old.shape[1] + 1),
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
    wq = weight[e, q]
    if write_trial != 0:
        trial_strain_m[t] = strain
        trial_stress_m[t] = sig
        avg_stress[0, t] = sig[0, 0] * wq
        avg_stress[1, t] = sig[1, 1] * wq
        avg_stress[2, t] = sig[2, 2] * wq
        avg_stress[3, t] = sig[0, 1] * wq
        avg_stress[4, t] = sig[0, 2] * wq
        avg_stress[5, t] = sig[1, 2] * wq
    for a in range(width):
        if cells[e, a] != 0:
            wp.atomic_add(rhs, cells[e, a], -(sig * grad[e, q, a]) * wq)


@wp.kernel
def _per_add_du(u: ArrV, du: ArrV, alpha: D):
    i = wp.tid()
    if i != 0:
        u[i] = u[i] + du[i] * alpha


def _make_periodic_preconditioner(mesh: Any, n_per: int, a: Any, multigrid: bool):
    if not multigrid:
        return preconditioner(a, "diag")
    uniq = np.unique(np.round(np.asarray(mesh.nodes) % 1.0, 12), axis=0)
    # Infer nested lattice side from unique coordinate spacing along x
    xs = np.unique(np.round(uniq[:, 0], 10))
    side = len(xs)
    coords = None if n_per == side**3 else uniq
    return periodic_bpx(side, coords)


def periodic_effective_stiffness(
    mesh: Any,
    material: np.ndarray,
    *,
    device: str = "cuda:0",
    multigrid: bool = False,
) -> np.ndarray:
    """Compute the (6, 6) effective elastic stiffness of a heterogeneous periodic unit cell.

    Parameters
    ----------
    mesh : fedoo.Mesh
        Unit-cube [0, 1]^3 mesh (``hex8``, ``hex20``, ``tet4`` or ``tet10``)
        with matching opposite faces.
    material : np.ndarray, shape (n_elements, 2)
        Bulk and shear moduli ``[K, G]`` per element.
    """
    c_per, n_per = periodic_mapping(mesh)
    mat = np.ascontiguousarray(material, dtype=np.float64)
    if mat.shape != (len(c_per), 2) or not np.all(np.isfinite(mat) & (mat > 0.0)):
        raise ValueError("expected positive (n_elements, 2) [K, G] moduli")
    ref_d, ref_w = _reference_rule(mesh.elm_type)
    ne, width = c_per.shape
    nq = len(ref_w)

    with wp.ScopedDevice(device):
        raw_cells = wp.array(
            np.ascontiguousarray(mesh.elements, dtype=np.int32), dtype=wp.int32
        )
        xyz = wp.array(np.ascontiguousarray(mesh.nodes, dtype=np.float64), dtype=V)
        grad = wp.empty((ne, nq, width), dtype=V)
        weight = wp.empty((ne, nq), dtype=D)
        bad = wp.zeros(1, dtype=wp.int32)
        wp.launch(
            _solid_geom,
            (ne, nq),
            inputs=[
                raw_cells,
                xyz,
                wp.array(ref_d, dtype=D),
                wp.array(ref_w, dtype=D),
                grad,
                weight,
                bad,
            ],
        )
        if int(bad.numpy()[0]):
            raise ValueError("invalid 3D element orientation")

        cells = wp.array(c_per, dtype=wp.int32)
        mat_d = wp.array(mat, dtype=D)
        rows = wp.empty(ne * width * width, dtype=wp.int32)
        cols = wp.empty_like(rows)
        blocks = wp.empty(rows.size, dtype=M)
        wp.launch(
            _per_blocks_iso,
            (ne, width, width),
            inputs=[cells, grad, weight, mat_d, rows, cols, blocks],
        )
        a = bsr_from_triplets(n_per, n_per, rows, cols, blocks)
        pre = _make_periodic_preconditioner(mesh, n_per, a, multigrid)
        rhs = wp.zeros(n_per, dtype=V)
        x = wp.zeros(n_per, dtype=V)
        zero = wp.zeros(n_per, dtype=V)
        s_gp = wp.zeros(ne * nq, dtype=M)
        cols_out = []
        for i, j in _IJ:
            eps = np.zeros((3, 3), dtype=np.float64)
            eps[i, j] = eps[j, i] = 1.0 if i == j else 0.5
            macro = M(*eps.ravel())
            rhs.zero_()
            wp.launch(
                _per_response_iso,
                (ne, nq),
                inputs=[cells, grad, weight, mat_d, zero, macro, rhs, s_gp],
            )
            x.zero_()
            res = cg(
                a,
                rhs,
                x,
                M=pre,
                tol=1e-11,
                maxiter=max(1000, 4 * n_per),
                check_every=10,
            )
            _, err, target = cast(tuple[int, float, float], res)
            if not np.isfinite(err) or err > max(target, 1e-8):
                raise RuntimeError(f"periodic linear CG failed: {err} > {target}")
            rhs.zero_()
            wp.launch(
                _per_response_iso,
                (ne, nq),
                inputs=[cells, grad, weight, mat_d, x, macro, rhs, s_gp],
            )
            if float(np.linalg.norm(rhs.numpy())) > 1e-8:
                raise RuntimeError("unbalanced periodic linear forces")
            avg = s_gp.numpy().sum(axis=0)
            cols_out.append([avg[r, k] for r, k in _IJ])
        return np.array(cols_out, dtype=np.float64).T


def periodic_rve_solve(
    mesh: Any,
    law_name: str,
    phase_props: np.ndarray,
    phases: np.ndarray,
    macro_history: np.ndarray,
    *,
    dt: float | None = None,
    tol_nr: float = 1e-8,
    max_subiter: int = 25,
    multigrid: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Solve a multi-phase nonlinear periodic unit cell under a macroscopic gradient history.

    Supports ``NEOHC`` (finite strain), ``EPCHA`` (Chaboche plasticity), ``EPICP``
    (J2 plasticity), ``ZENER_closed`` and ``PRONK_closed`` on ``hex8``, ``hex20``,
    ``tet4`` and ``tet10`` meshes in pure Warp FP64 with optional periodic BPX multigrid.

    Parameters
    ----------
    macro_history : np.ndarray, shape (n_steps, 3, 3)
        Macroscopic displacement gradient ``H_bar(t)`` at each step.
    """
    if law_name not in ("NEOHC", "EPCHA", "EPICP", "ZENER_closed", "PRONK_closed"):
        raise ValueError(f"unsupported periodic law {law_name!r}")
    c_per, n_per = periodic_mapping(mesh)
    ph = np.ascontiguousarray(phases, dtype=np.int32)
    props_arr = np.ascontiguousarray(phase_props, dtype=np.float64)
    if props_arr.ndim == 1:
        props_arr = props_arr[None, :]
    if law_name == "EPICP" and (
        props_arr.ndim != 2
        or props_arr.shape[1] != 6
        or not np.isfinite(props_arr).all()
        or np.any(props_arr[:, 2] != 0)
        or not np.isin(props_arr[:, 5], (0.5, 1.0)).all()
        or np.any(props_arr[:, 0] <= 0)
        or np.any(props_arr[:, 1] <= -1)
        or np.any(props_arr[:, 1] >= 0.5)
        or np.any(props_arr[:, 3] <= 0)
        or np.any(props_arr[:, 4] < 0)
    ):
        raise ValueError("invalid isothermal EPICP properties or hardening exponent")
    hist = np.ascontiguousarray(macro_history, dtype=np.float64)
    if hist.ndim != 3 or hist.shape[1:] != (3, 3):
        raise ValueError("macro_history must have shape (n_steps, 3, 3)")
    n_steps = len(hist)
    step_dt = (1.0 / n_steps) if dt is None else float(dt)

    ref_d, ref_w = _reference_rule(mesh.elm_type)
    ne, width = c_per.shape
    nq = len(ref_w)
    n_gp = ne * nq

    with wp.ScopedDevice(device):
        raw_cells = wp.array(
            np.ascontiguousarray(mesh.elements, dtype=np.int32), dtype=wp.int32
        )
        xyz = wp.array(np.ascontiguousarray(mesh.nodes, dtype=np.float64), dtype=V)
        grad = wp.empty((ne, nq, width), dtype=V)
        weight = wp.empty((ne, nq), dtype=D)
        bad = wp.zeros(1, dtype=wp.int32)
        wp.launch(
            _solid_geom,
            (ne, nq),
            inputs=[
                raw_cells,
                xyz,
                wp.array(ref_d, dtype=D),
                wp.array(ref_w, dtype=D),
                grad,
                weight,
                bad,
            ],
        )
        if int(bad.numpy()[0]):
            raise ValueError("invalid 3D element orientation")

        cells = wp.array(c_per, dtype=wp.int32)
        ph_d = wp.array(ph, dtype=wp.int32)
        free_np = np.ones((n_per, 3), dtype=np.float64)
        free_np[0] = 0.0
        free_d = wp.array(free_np, dtype=V)
        rows = wp.empty(ne * width * width, dtype=wp.int32)
        cols = wp.empty_like(rows)
        blocks = wp.empty(rows.size, dtype=M)
        u = wp.zeros(n_per, dtype=V)
        cand = wp.zeros(n_per, dtype=V)
        du = wp.zeros(n_per, dtype=V)
        rhs = wp.zeros(n_per, dtype=V)
        avg_s = wp.zeros((6, n_gp), dtype=D)
        stress_history: list[np.ndarray] = []
        cg_iters_total = 0

        if law_name in ("ZENER_closed", "PRONK_closed"):
            zener = 1 if law_name == "ZENER_closed" else 0
            mats, tans = zip(
                *(visco_coefficients(law_name, step_dt, row) for row in props_arr),
                strict=True,
            )
            nb = len(mats[0]) - 1
            mat_stack = np.ascontiguousarray(
                np.stack(mats).reshape(-1, 4), dtype=np.float64
            )
            tan_elem = np.ascontiguousarray(np.stack(tans)[ph], dtype=np.float64)
            mat_d = wp.array(mat_stack, dtype=D)
            wp.launch(
                _per_blocks_iso,
                (ne, width, width),
                inputs=[
                    cells,
                    grad,
                    weight,
                    wp.array(tan_elem, dtype=D),
                    rows,
                    cols,
                    blocks,
                ],
            )
            a = bsr_from_triplets(n_per, n_per, rows, cols, blocks)
            pre = _make_periodic_preconditioner(mesh, n_per, a, multigrid)
            ev_old = wp.zeros((n_gp, nb), dtype=M)
            ev_new = wp.zeros((n_gp, nb), dtype=M)
            acc_old = wp.zeros((n_gp, nb), dtype=D)
            acc_new = wp.zeros((n_gp, nb), dtype=D)
            prev_e = wp.zeros(n_gp, dtype=M)
            prev_s = wp.zeros(n_gp, dtype=M)
            trial_e = wp.zeros(n_gp, dtype=M)
            trial_s = wp.zeros(n_gp, dtype=M)
            w_old = wp.zeros((4, n_gp), dtype=D)
            w_new = wp.zeros((4, n_gp), dtype=D)
            zero = wp.zeros(n_per, dtype=V)

            for h_bar in hist:
                macro = M(*h_bar.ravel())
                rhs.zero_()
                wp.launch(
                    _per_eval_visco,
                    (ne, nq),
                    inputs=[
                        cells,
                        grad,
                        weight,
                        ph_d,
                        mat_d,
                        zener,
                        D(step_dt),
                        zero,
                        macro,
                        ev_old,
                        ev_new,
                        acc_old,
                        acc_new,
                        prev_e,
                        prev_s,
                        trial_e,
                        trial_s,
                        w_old,
                        w_new,
                        rhs,
                        avg_s,
                        0,
                    ],
                )
                u.zero_()
                res = cg(
                    a,
                    rhs,
                    u,
                    M=pre,
                    tol=1e-11,
                    maxiter=max(1000, 4 * n_per),
                    check_every=10,
                )
                it_cg, err, target = cast(tuple[int, float, float], res)
                cg_iters_total += it_cg
                if not np.isfinite(err) or err > max(target, 1e-8):
                    raise RuntimeError(f"periodic visco CG failed: {err} > {target}")
                rhs.zero_()
                wp.launch(
                    _per_eval_visco,
                    (ne, nq),
                    inputs=[
                        cells,
                        grad,
                        weight,
                        ph_d,
                        mat_d,
                        zener,
                        D(step_dt),
                        u,
                        macro,
                        ev_old,
                        ev_new,
                        acc_old,
                        acc_new,
                        prev_e,
                        prev_s,
                        trial_e,
                        trial_s,
                        w_old,
                        w_new,
                        rhs,
                        avg_s,
                        1,
                    ],
                )
                if float(np.linalg.norm(rhs.numpy())) > max(tol_nr, 1e-7):
                    raise RuntimeError("unbalanced periodic visco forces")
                wp.copy(ev_old, ev_new)
                wp.copy(acc_old, acc_new)
                wp.copy(prev_e, trial_e)
                wp.copy(prev_s, trial_s)
                wp.copy(w_old, w_new)
                stress_history.append(avg_s.numpy().sum(axis=1))
            return {
                "macro_stress": np.stack(stress_history),
                "fluctuation": u.numpy().T,
                "cg_iterations": cg_iters_total,
            }

        # Nonlinear periodic Newton (NEOHC, EPCHA, EPICP)
        props_d = wp.array(props_arr, dtype=D)
        tang81 = wp.empty((n_gp, 81), dtype=D)
        old_strain = wp.zeros((6, n_gp), dtype=D)
        trial_strain = wp.zeros((6, n_gp), dtype=D)
        n_state = 33 if law_name == "EPCHA" else 8
        old_state = wp.zeros((n_state, n_gp), dtype=D)
        trial_state = wp.zeros((n_state, n_gp), dtype=D)

        pre_mg = (
            _make_periodic_preconditioner(mesh, n_per, None, True)
            if multigrid
            else None
        )

        for h_bar in hist:
            macro = M(*h_bar.ravel())
            best = float("inf")
            alpha = 1.0
            has_step = False
            converged = False
            for it in range(max_subiter + 1):
                rhs.zero_()
                bad.zero_()
                if law_name == "NEOHC":
                    wp.launch(
                        _per_eval_neohc,
                        (ne, nq),
                        inputs=[
                            cells,
                            grad,
                            weight,
                            ph_d,
                            props_d,
                            u,
                            macro,
                            tang81,
                            rhs,
                            avg_s,
                            bad,
                        ],
                    )
                elif law_name == "EPCHA":
                    wp.launch(
                        _per_eval_epcha,
                        (ne, nq),
                        inputs=[
                            cells,
                            grad,
                            weight,
                            ph_d,
                            props_d,
                            u,
                            macro,
                            old_strain,
                            old_state,
                            trial_strain,
                            trial_state,
                            tang81,
                            rhs,
                            avg_s,
                            bad,
                        ],
                    )
                else:
                    wp.launch(
                        _per_eval_epicp,
                        (ne, nq),
                        inputs=[
                            cells,
                            grad,
                            weight,
                            ph_d,
                            props_d,
                            u,
                            macro,
                            old_strain,
                            old_state,
                            trial_strain,
                            trial_state,
                            tang81,
                            rhs,
                            avg_s,
                        ],
                    )
                norm = float(np.linalg.norm(rhs.numpy()))
                is_bad = int(bad.numpy()[0]) != 0 or not np.isfinite(norm)
                if is_bad or (has_step and norm > best * 1.05):
                    if not has_step or alpha <= 2**-10:
                        raise RuntimeError(
                            f"periodic Newton failed to converge: norm={norm}"
                        )
                    alpha *= 0.5
                    wp.copy(u, cand)
                    wp.launch(_per_add_du, n_per, inputs=[u, du, D(alpha)])
                    continue
                if norm <= tol_nr * max(
                    float(np.linalg.norm(avg_s.numpy().sum(axis=1))), 1.0
                ):
                    converged = True
                    break
                if it == max_subiter:
                    break
                best = norm
                wp.launch(
                    _solid_assemble_general,
                    (ne, width, width),
                    inputs=[cells, grad, weight, free_d, tang81, rows, cols, blocks],
                )
                a = bsr_from_triplets(n_per, n_per, rows, cols, blocks)
                pre = pre_mg if pre_mg is not None else preconditioner(a, "diag")
                du.zero_()
                res = cg(
                    a,
                    rhs,
                    du,
                    M=pre,
                    tol=1e-10,
                    maxiter=max(1000, 4 * n_per),
                    check_every=10,
                )
                it_cg, err, target = cast(tuple[int, float, float], res)
                cg_iters_total += it_cg
                if not np.isfinite(err) or err > max(target, 1e-7):
                    raise RuntimeError(
                        f"periodic nonlinear CG failed: {err} > {target}"
                    )
                wp.copy(cand, u)
                alpha = 1.0
                has_step = True
                wp.launch(_per_add_du, n_per, inputs=[u, du, D(1.0)])
            if not converged:
                raise RuntimeError(f"periodic Newton exceeded {max_subiter} iterations")
            if law_name in ("EPCHA", "EPICP"):
                wp.copy(old_strain, trial_strain)
                wp.copy(old_state, trial_state)
            stress_history.append(avg_s.numpy().sum(axis=1))

        return {
            "macro_stress": np.stack(stress_history),
            "fluctuation": u.numpy().T,
            "cg_iterations": cg_iters_total,
        }
