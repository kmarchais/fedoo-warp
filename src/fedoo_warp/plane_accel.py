"""FP64 block ELL operator and an auxiliary grid for irregular plane meshes."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

D = wp.float64
Vec: Any = wp.vec2d
TILE = 256
if TYPE_CHECKING:
    A = B = I = J = M = V = Any
else:
    A = wp.array[D]
    B = wp.array2d[D]
    I = wp.array[wp.int32]
    J = wp.array2d[wp.int32]
    M = wp.array2d[wp.mat22d]
    V = wp.array[wp.vec2d]


@wp.kernel
def assemble(offset: I, links: I, tri: J, grad: B, area: A, c: B, cols: J, blocks: M):
    # One thread owns a row, accumulating B_i^T C B_j once per Newton solve.
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    count = wp.int32(0)
    for k in range(offset[i], offset[i + 1]):
        code = links[k]
        e = code // 3
        a = code % 3
        x = area[e] * grad[a, e]
        y = area[e] * grad[a + 3, e]
        xx = x * c[0, e] + y * c[2, e]
        xy = x * c[1, e] + y * c[4, e]
        xt = x * c[2, e] + y * c[5, e]
        yx = y * c[1, e] + x * c[2, e]
        yy = y * c[3, e] + x * c[4, e]
        yt = y * c[4, e] + x * c[5, e]
        for j in range(3):
            col = tri[e, j]
            slot = wp.int32(0)
            while slot < count:
                if cols[slot, i] == col:
                    break
                slot += 1
            u = grad[j, e]
            v = grad[j + 3, e]
            b = wp.mat22d(
                xx * u + xt * v, xy * v + xt * u, yx * u + yt * v, yy * v + yt * u
            )
            if slot == count:
                cols[slot, i] = col
                count += 1
            else:
                b += blocks[slot, i]
            blocks[slot, i] = b
    cols[count, i] = -1


@wp.kernel
def action(n: int, cols: J, blocks: M, mask: A, p: A, ap: A, partial: A, done: I):
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment,not-iterable]
    i = bid * TILE + tid
    dot = D(0.0)
    if i < n:
        acc = Vec()
        for k in range(cols.shape[0]):
            j = cols[k, i]
            if j < 0:
                break
            acc += blocks[k, i] * wp.vec2d(p[j], p[n + j])
        x = acc[0] if mask[i] != D(0.0) else p[i]
        y = acc[1] if mask[n + i] != D(0.0) else p[n + i]
        ap[i] = x
        ap[n + i] = y
        dot = p[i] * x + p[n + i] * y
    wp.tile_store(partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]


@wp.kernel
def scatter(n: int, m: int, base: I, w: B, r: A, coarse: V, done: I):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    v = wp.vec2d(r[i], r[n + i])
    for j in range(4):
        wp.atomic_add(coarse, base[i] + (j % 2) + (j // 2) * m, v * w[j, i])


@wp.kernel
def restrict(m: int, fine: V, coarse: V, done: I):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n = 2 * m - 1
    val = wp.vec2d()
    for j in range(3):
        y = 2 * (i // m) + j - 1
        for k in range(3):
            x = 2 * (i % m) + k - 1
            if x >= 0 and x < n and y >= 0 and y < n:
                a = (2 - wp.abs(j - 1)) * (2 - wp.abs(k - 1))
                val += fine[y * n + x] * (D(a) * D(0.25))
    coarse[i] = val


@wp.kernel
def add_level(n: int, mask: V, level: V, coarse: V, done: I):
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    val = wp.cw_mul(level[i], mask[i])
    if n > 2:
        m = (n + 1) // 2
        y = i // n
        x = i % n
        p = (y // 2) * m + x // 2
        dx = x % 2
        dy = (y % 2) * m
        val += (coarse[p] + coarse[p + dx] + coarse[p + dy] + coarse[p + dx + dy]) * D(
            0.25
        )
    level[i] = val


@wp.kernel
def prolong(
    n: int,
    m: int,
    base: I,
    w: B,
    mask: A,
    coarse: V,
    r: A,
    inv: B,
    z: A,
    partial: A,
    done: I,
):
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment,not-iterable]
    i = bid * TILE + tid
    dot = D(0.0)
    if i < n:
        v = wp.vec2d()
        for j in range(4):
            v += coarse[base[i] + (j % 2) + (j // 2) * m] * w[j, i]
        rx = r[i]
        ry = r[n + i]
        zx = inv[0, i] * rx + inv[1, i] * ry + mask[i] * v[0]
        zy = inv[1, i] * rx + inv[2, i] * ry + mask[n + i] * v[1]
        z[i] = zx
        z[n + i] = zy
        dot = rx * zx + ry * zy
    wp.tile_store(partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]


class PlaneGrid:
    """Additive BPX on a Cartesian background grid. No remeshing of the FE model."""

    def __init__(self, nodes, young):
        self.young = young
        xy = nodes[:, :2]
        self.coords = (xy - xy.min(axis=0)) / np.ptp(xy, axis=0)
        m = 2 ** round(np.log2(np.sqrt(len(nodes)) / 2)) + 1
        self.side = m
        loc = self.coords * (m - 1)
        ix = np.minimum(loc.astype(np.int32), m - 2)
        x, y = (loc - ix).T
        self.base = wp.array(ix[:, 0] + ix[:, 1] * m, dtype=wp.int32)
        self.w = wp.array(
            np.array([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y]), dtype=D
        )
        self.levels = []
        while m > 1:
            self.levels.append(
                (m, wp.zeros(m * m, dtype=wp.vec2d), wp.zeros(m * m, dtype=wp.vec2d))
            )
            m = (m + 1) // 2

    def set_mask(self, fixed):
        # Drop coarse basis functions centred on constrained nodes. The
        # exact constraint projection still acts on every fine-grid update.
        idx, comp = np.nonzero(np.asarray(fixed).reshape(2, -1).T)
        for m, _, mask in self.levels:
            x, y = np.rint(self.coords[idx] * (m - 1)).astype(int).T
            weights = np.full((m * m, 2), 0.7 / self.young)
            weights[x + y * m, comp] = 0.0
            mask.assign(weights)

    def apply(self, e):
        levels = self.levels
        first = levels[0][1]
        first.zero_()
        wp.launch(
            scatter,
            e.N,
            inputs=[e.N, self.side, self.base, self.w, e.r64, first, e.done],
        )
        for j, (m, v, _) in enumerate(levels[1:]):
            wp.launch(restrict, m * m, inputs=[m, levels[j][1], v, e.done])
        prev = levels[-1][1]
        for m, v, mask in reversed(levels):
            wp.launch(add_level, m * m, inputs=[m, mask, v, prev, e.done])
            prev = v
        wp.launch_tiled(
            prolong,
            dim=[e.n_blocks_n],
            inputs=[
                e.N,
                self.side,
                self.base,
                self.w,
                e.mask64,
                first,
                e.r64,
                e.inv_diag,
                e.z64,
                e.rho_partial,
                e.done,
            ],
            block_dim=TILE,
        )
