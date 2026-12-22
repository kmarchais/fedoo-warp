"""Additive multilevel preconditioning on nested Cartesian grids."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator

from ._typing import kernel
from .explicit import Vector

if TYPE_CHECKING:
    from fedoo import Mesh


@kernel
def _restrict(fine: Vector, coarse: Vector, mask: Vector, coarse_side: int) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fine_side = 2 * coarse_side - 1
    row = (i // coarse_side) % coarse_side
    col = i % coarse_side
    start = (i // (coarse_side * coarse_side)) * fine_side * fine_side
    total = fine.dtype(0.0)
    for j in range(3):
        for k in range(3):
            fine_row = 2 * row + j - 1
            fine_column = 2 * col + k - 1
            if (
                fine_row >= 0
                and fine_row < fine_side
                and fine_column >= 0
                and fine_column < fine_side
            ):
                weight = fine.dtype(
                    (2 - wp.abs(j - 1)) * (2 - wp.abs(k - 1))
                ) * fine.dtype(0.25)
                total += weight * fine[start + fine_row * fine_side + fine_column]
    coarse[i] = total * mask[i]


@kernel
def _prolong(
    coarse: Vector, source: Vector, destination: Vector, mask: Vector, fine_side: int
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    coarse_side = (fine_side + 1) // 2
    row = (i // fine_side) % fine_side
    col = i % fine_side
    base = (
        (i // (fine_side * fine_side)) * coarse_side * coarse_side
        + (row // 2) * coarse_side
        + col // 2
    )
    right = base + col % 2
    down = (row % 2) * coarse_side
    coarse_sum = (
        coarse[base] + coarse[right] + coarse[base + down] + coarse[right + down]
    )
    destination[i] = source[i] + source.dtype(0.25) * mask[i] * coarse_sum


def bpx(
    mesh: Mesh, fixed: np.ndarray, device: str, dtype: type = wp.float64
) -> LinearOperator:
    """Sum P P^T over bilinearly nested grids. Pin constrained coarse nodes."""
    grid_side = int(np.sqrt(len(mesh.nodes)))
    if (
        grid_side < 3
        or grid_side * grid_side != len(mesh.nodes)
        or (grid_side - 1) & (grid_side - 2)
    ):
        msg = "BPX requires (2**k + 1) nodes per side"
        raise ValueError(msg)
    coords = mesh.nodes.reshape(grid_side, grid_side, 2)
    if not (
        np.allclose(
            coords[:, :, 0], np.linspace(coords[0, 0, 0], coords[0, -1, 0], grid_side)
        )
        and np.allclose(
            coords[:, :, 1],
            np.linspace(coords[0, 0, 1], coords[-1, 0, 1], grid_side)[:, None],
        )
    ):
        msg = "BPX requires a row-major rectangular grid"
        raise ValueError(msg)
    levels = []
    mask = (~fixed).reshape(2, grid_side, grid_side)
    while True:
        side = mask.shape[1]
        free = wp.array(mask.astype(np.float64).ravel(), dtype=dtype, device=device)
        levels.append((side, free, wp.empty_like(free)))
        if side == 2:
            break
        mask = mask[:, ::2, ::2]

    def apply(
        x: wp.array[Any], _y: wp.array[Any], z: wp.array[Any], alpha: float, beta: float
    ) -> None:
        if alpha != 1 or beta != 0:
            msg = "BPX only supports CG preconditioner application"
            raise ValueError(msg)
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
            source, destination = (x, z) if side == grid_side else (rhs, rhs)
            wp.launch(
                _prolong,
                2 * side * side,
                inputs=[fine, source, destination, free, side],
                device=device,
            )
            fine = destination

    return LinearOperator(
        (2 * grid_side * grid_side, 2 * grid_side * grid_side), dtype, device, apply
    )
