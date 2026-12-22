"""Additive multilevel preconditioner on nested Cartesian Hex8 grids."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator

from ._typing import kernel

Float64 = wp.float64

if TYPE_CHECKING:
    VectorArray = Any
else:
    VectorArray = wp.array[wp.vec3d]


@kernel
def _restrict(coarse_side: int, fine: VectorArray, coarse: VectorArray) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fine_side = 2 * coarse_side - 1
    x = 2 * (i % coarse_side)
    y = 2 * ((i // coarse_side) % coarse_side)
    z = 2 * (i // (coarse_side * coarse_side))
    weighted_sum = wp.vec3d()
    for k in range(27):
        offset_x = k % 3 - 1
        offset_y = (k // 3) % 3 - 1
        offset_z = k // 9 - 1
        if (
            x + offset_x >= 0
            and x + offset_x < fine_side
            and y + offset_y >= 0
            and y + offset_y < fine_side
            and z + offset_z >= 0
            and z + offset_z < fine_side
        ):
            weight = (
                (2 - wp.abs(offset_x)) * (2 - wp.abs(offset_y)) * (2 - wp.abs(offset_z))
            )
            weighted_sum += fine[
                x + offset_x + fine_side * (y + offset_y + fine_side * (z + offset_z))
            ] * (Float64(weight) * Float64(0.125))
    coarse[i] = weighted_sum


@kernel
def _add(
    fine_side: int,
    mask: VectorArray,
    rhs: VectorArray,
    coarse: VectorArray,
    dst: VectorArray,
    last: int,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    correction = wp.cw_mul(rhs[i], mask[i])
    if not last:
        coarse_side = (fine_side + 1) // 2
        x = i % fine_side
        y = (i // fine_side) % fine_side
        z = i // (fine_side * fine_side)
        base = x // 2 + coarse_side * (y // 2 + coarse_side * (z // 2))
        dx = x % 2
        dy = (y % 2) * coarse_side
        dz = (z % 2) * coarse_side * coarse_side
        coarse_sum = (
            coarse[base]
            + coarse[base + dx]
            + coarse[base + dy]
            + coarse[base + dx + dy]
        )
        base += dz
        coarse_sum += (
            coarse[base]
            + coarse[base + dx]
            + coarse[base + dy]
            + coarse[base + dx + dy]
        )
        # Trilinear prolongation times h_f / h_c in three dimensions.
        correction += Float64(0.0625) * coarse_sum
    dst[i] = correction


@kernel
def _project(z: VectorArray, free: VectorArray) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    z[i] = wp.cw_mul(z[i], free[i])


_MIN_GRID_SIDE = 9


def grid_side(nodes: np.ndarray) -> int:
    """Return the regular cube side length or zero for unsupported meshes."""
    side = round(float(len(nodes) ** (1 / 3)))
    if side < _MIN_GRID_SIDE or side % 2 == 0 or side**3 != len(nodes):
        return 0
    span = np.ptp(nodes, axis=0)
    if span.min() <= 0 or span.max() > 2 * span.min():
        return 0
    coordinates = (nodes - nodes.min(axis=0)) * ((side - 1) / span)
    node_ids = np.arange(len(nodes))
    if not np.allclose(
        coordinates,
        np.column_stack([
            node_ids % side,
            node_ids // side % side,
            node_ids // (side * side),
        ]),
        rtol=0,
        atol=1.0e-8,
    ):
        return 0
    return side


def solid_bpx(n: int, free: wp.array[Any], free_host: np.ndarray) -> LinearOperator:
    """Build a BPX preconditioner for a structured hexahedral mesh."""
    levels = []
    level_side = n
    while True:
        stride = (n - 1) // (level_side - 1)
        level_mask = free_host.reshape(n, n, n, 3)[::stride, ::stride, ::stride].copy()
        # Boundary basis functions have half as much support per exposed face.
        level_mask[[0, -1]] *= 2.0
        level_mask[:, [0, -1]] *= 2.0
        level_mask[:, :, [0, -1]] *= 2.0
        weights = wp.array(level_mask.reshape(-1, 3), dtype=wp.vec3d)
        levels.append((level_side, wp.empty(level_side**3, dtype=wp.vec3d), weights))
        if level_side <= 3 or level_side % 2 == 0:
            break
        level_side = (level_side + 1) // 2

    def apply(
        x: wp.array[Any], _y: wp.array[Any], z: wp.array[Any], alpha: float, beta: float
    ) -> None:
        if alpha != 1 or beta != 0:
            msg = "BPX is a PCG preconditioner"
            raise ValueError(msg)
        fine = x
        for level_side, level_vector, _ in levels[1:]:
            wp.launch(_restrict, level_side**3, inputs=[level_side, fine, level_vector])
            fine = level_vector
        for level_side, level_vector, level_mask in reversed(levels):
            dst = z if level_side == n else level_vector
            wp.launch(
                _add,
                level_side**3,
                inputs=[
                    level_side,
                    level_mask,
                    x if level_side == n else level_vector,
                    fine,
                    dst,
                    int(level_side == levels[-1][0]),
                ],
            )
            fine = dst
        wp.launch(_project, n**3, inputs=[z, free])

    return LinearOperator((3 * n**3, 3 * n**3), Float64, wp.get_device(), apply)
