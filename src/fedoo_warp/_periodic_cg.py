"""FP64 matrix products for periodic three-component CG systems."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator, preconditioner

from ._typing import kernel

if TYPE_CHECKING:
    # Warp generates concrete BSR structures and indexed array types at runtime.
    BsrMatrix = Indices = Blocks = Entries = Vectors = Any
else:
    Indices = wp.array[wp.int32]
    Blocks = wp.array[wp.mat33d]
    Entries = wp.array2d[wp.float64]
    Vectors = wp.array[wp.vec3d]


WIDTH = 32
MIN_ROWS = 1024


@kernel
def _pack(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - The kernel takes the original and packed sparse arrays.
    offsets: Indices,
    columns: Indices,
    values: Blocks,
    starts: Indices,
    neighbors: Indices,
    entries: Entries,
) -> None:
    row = wp.tid()
    slot = starts[row]
    for index in range(offsets[row], offsets[row + 1]):  # ty: ignore[unsupported-operator] - One-dimensional launch.
        neighbors[slot] = columns[index]
        block = values[index]
        for i in range(3):
            for j in range(3):
                entries[3 * i + j, slot] = block[i, j]
        slot += WIDTH


@kernel
def _multiply(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Match the Warp linear operator and its four sparse arrays.
    offsets: Indices,
    starts: Indices,
    neighbors: Indices,
    entries: Entries,
    x: Vectors,
    y: Vectors,
    result: Vectors,
    alpha: wp.float64,
    beta: wp.float64,
) -> None:
    row = wp.tid()
    slot = starts[row]
    total = wp.vec3d(0.0)
    for _ in range(offsets[row + 1] - offsets[row]):  # ty: ignore[unsupported-operator] - One-dimensional launch.
        value = x[neighbors[slot]]
        for i in range(3):
            for j in range(3):
                total[i] += entries[3 * i + j, slot] * value[j]  # ty: ignore[not-subscriptable] - Warp lowers indexed vector updates.
        slot += WIDTH
    total *= alpha
    if beta != wp.float64(0.0):
        total += beta * y[row]
    result[row] = total


def periodic_system(
    matrix: BsrMatrix, multigrid: LinearOperator | None
) -> tuple[BsrMatrix | LinearOperator, LinearOperator]:
    """Pack compact 3x3 rows for repeated CUDA products under the active device.

    Each group of 32 nodes shares a stride. Adjacent threads read the same
    block component from consecutive addresses. Bound padding on irregular
    meshes and keep Warp's standard path for short or multigrid solves.
    """
    if multigrid is not None:
        return matrix, multigrid
    rows = matrix.nrow
    if (
        not matrix.device.is_cuda
        or rows < MIN_ROWS
        or matrix.row_counts is not None
        or matrix.block_shape != (3, 3)
        or matrix.scalar_type != wp.float64
    ):
        return matrix, preconditioner(matrix, "diag")
    offsets = matrix.offsets
    lengths = np.diff(offsets.numpy()[: rows + 1])
    widths = np.maximum.reduceat(lengths, np.arange(0, rows, WIDTH))
    ends = WIDTH * np.cumsum(widths, dtype=np.int64)
    size = int(ends[-1])
    # Each padded slot costs nine doubles and one column index.
    if (
        size > 2 * lengths.sum()
        or size > np.iinfo(np.int32).max // 9
        or 76 * size > matrix.device.free_memory // 2
    ):
        return matrix, preconditioner(matrix, "diag")
    starts = wp.array(
        np.repeat(np.r_[0, ends[:-1]], WIDTH)[:rows] + np.arange(rows) % WIDTH,
        dtype=wp.int32,
    )
    neighbors = wp.empty(size, dtype=wp.int32)
    entries = wp.empty((9, size), dtype=wp.float64)
    wp.launch(
        _pack,
        rows,
        inputs=[offsets, matrix.columns, matrix.values, starts, neighbors, entries],
    )

    def apply(
        x: wp.array[Any], y: wp.array[Any], z: wp.array[Any], alpha: float, beta: float
    ) -> None:
        wp.launch(
            _multiply,
            rows,
            inputs=[
                offsets,
                starts,
                neighbors,
                entries,
                x,
                y,
                z,
                wp.float64(alpha),
                wp.float64(beta),
            ],
        )

    return LinearOperator(
        matrix.shape, matrix.dtype, matrix.device, apply
    ), preconditioner(matrix, "block_jacobi_direct")
