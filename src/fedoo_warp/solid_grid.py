"""Additive multilevel preconditioner on nested Cartesian Hex8 grids."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator

D = wp.float64

if TYPE_CHECKING:
    V = Any
else:
    V = wp.array[wp.vec3d]


@wp.kernel
def _restrict(m: int, fine: V, coarse: V):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n = 2 * m - 1
    x = 2 * (i % m)
    y = 2 * ((i // m) % m)
    z = 2 * (i // (m * m))
    val = wp.vec3d()
    for k in range(27):
        a = k % 3 - 1
        b = (k // 3) % 3 - 1
        c = k // 9 - 1
        if (
            x + a >= 0
            and x + a < n
            and y + b >= 0
            and y + b < n
            and z + c >= 0
            and z + c < n
        ):
            w = (2 - wp.abs(a)) * (2 - wp.abs(b)) * (2 - wp.abs(c))
            val += fine[x + a + n * (y + b + n * (z + c))] * (D(w) * D(0.125))
    coarse[i] = val


@wp.kernel
def _add(n: int, mask: V, rhs: V, coarse: V, dst: V, last: int):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    s = wp.cw_mul(rhs[i], mask[i])
    if not last:
        m = (n + 1) // 2
        x = i % n
        y = (i // n) % n
        z = i // (n * n)
        base = x // 2 + m * (y // 2 + m * (z // 2))
        dx = x % 2
        dy = (y % 2) * m
        dz = (z % 2) * m * m
        val = (
            coarse[base]
            + coarse[base + dx]
            + coarse[base + dy]
            + coarse[base + dx + dy]
        )
        base += dz
        val += (
            coarse[base]
            + coarse[base + dx]
            + coarse[base + dy]
            + coarse[base + dx + dy]
        )
        # Trilinear prolongation times h_f / h_c in three dimensions.
        s += D(0.0625) * val
    dst[i] = s


@wp.kernel
def _project(z: V, free: V):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    z[i] = wp.cw_mul(z[i], free[i])


def grid_side(nodes):
    n = round(len(nodes) ** (1 / 3))
    if n < 9 or n % 2 == 0 or n**3 != len(nodes):
        return 0
    span = np.ptp(nodes, axis=0)
    if span.min() <= 0 or span.max() > 2 * span.min():
        return 0
    loc = (nodes - nodes.min(axis=0)) * ((n - 1) / span)
    ids = np.arange(len(nodes))
    if not np.allclose(
        loc,
        np.column_stack([ids % n, ids // n % n, ids // (n * n)]),
        rtol=0,
        atol=1.0e-8,
    ):
        return 0
    return n


def solid_bpx(n, free, free_host):
    levels = []
    m = n
    while True:
        stride = (n - 1) // (m - 1)
        w = free_host.reshape(n, n, n, 3)[::stride, ::stride, ::stride].copy()
        # Boundary basis functions have half as much support per exposed face.
        w[[0, -1]] *= 2.0
        w[:, [0, -1]] *= 2.0
        w[:, :, [0, -1]] *= 2.0
        weights = wp.array(w.reshape(-1, 3), dtype=wp.vec3d)
        levels.append((m, wp.empty(m**3, dtype=wp.vec3d), weights))
        if m <= 3 or m % 2 == 0:
            break
        m = (m + 1) // 2

    def apply(x, y, z, alpha, beta):
        if alpha != 1 or beta != 0:
            raise ValueError("BPX is a PCG preconditioner")
        fine = x
        for m, v, _ in levels[1:]:
            wp.launch(_restrict, m**3, inputs=[m, fine, v])
            fine = v
        for m, v, w in reversed(levels):
            dst = z if m == n else v
            wp.launch(
                _add,
                m**3,
                inputs=[m, w, x if m == n else v, fine, dst, int(m == levels[-1][0])],
            )
            fine = dst
        wp.launch(_project, n**3, inputs=[z, free])

    return LinearOperator((3 * n**3, 3 * n**3), D, wp.get_device(), apply)
