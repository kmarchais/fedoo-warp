"""Additive multilevel preconditioning on nested Cartesian grids."""

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator

from .explicit import Vector


@wp.kernel
def _restrict(x: Vector, b: Vector, mask: Vector, m: int):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    n = 2 * m - 1
    row = (i // m) % m
    col = i % m
    start = (i // (m * m)) * n * n
    total = x.dtype(0.0)
    for j in range(3):
        for k in range(3):
            y = 2 * row + j - 1
            u = 2 * col + k - 1
            if y >= 0 and y < n and u >= 0 and u < n:
                weight = x.dtype((2 - wp.abs(j - 1)) * (2 - wp.abs(k - 1))) * x.dtype(
                    0.25
                )
                total += weight * x[start + y * n + u]
    b[i] = total * mask[i]


@wp.kernel
def _prolong(coarse: Vector, x: Vector, z: Vector, mask: Vector, n: int):
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    m = (n + 1) // 2
    row = (i // n) % n
    col = i % n
    base = (i // (n * n)) * m * m + (row // 2) * m + col // 2
    right = base + col % 2
    down = (row % 2) * m
    v = coarse[base] + coarse[right] + coarse[base + down] + coarse[right + down]
    z[i] = x[i] + x.dtype(0.25) * mask[i] * v


def bpx(mesh, fixed, device, dtype=wp.float64):
    """Sum P P^T over bilinearly nested grids. Pin constrained coarse nodes."""
    n = int(np.sqrt(len(mesh.nodes)))
    if n < 3 or n * n != len(mesh.nodes) or (n - 1) & (n - 2):
        raise ValueError("BPX requires (2**k + 1) nodes per side")
    coords = mesh.nodes.reshape(n, n, 2)
    if not (
        np.allclose(coords[:, :, 0], np.linspace(coords[0, 0, 0], coords[0, -1, 0], n))
        and np.allclose(
            coords[:, :, 1], np.linspace(coords[0, 0, 1], coords[-1, 0, 1], n)[:, None]
        )
    ):
        raise ValueError("BPX requires a row-major rectangular grid")
    levels = []
    mask = (~fixed).reshape(2, n, n)
    while True:
        side = mask.shape[1]
        free = wp.array(mask.astype(np.float64).ravel(), dtype=dtype, device=device)
        levels.append((side, free, wp.empty_like(free)))
        if side == 2:
            break
        mask = mask[:, ::2, ::2]

    def apply(x, y, z, alpha, beta):
        if alpha != 1 or beta != 0:
            raise ValueError("BPX only supports CG preconditioner application")
        fine = x
        for side, free, rhs in levels[1:]:
            wp.launch(
                _restrict,
                2 * side * side,
                inputs=[fine, rhs, free, side],
                device=device,
            )
            fine = rhs
        for side, free, rhs in reversed(levels[:-1]):
            src, dst = (x, z) if side == n else (rhs, rhs)
            wp.launch(
                _prolong,
                2 * side * side,
                inputs=[fine, src, dst, free, side],
                device=device,
            )
            fine = dst

    return LinearOperator((2 * n * n, 2 * n * n), dtype, device, apply)
