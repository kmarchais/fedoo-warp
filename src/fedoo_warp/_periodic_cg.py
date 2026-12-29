"""FP64 matrix products for periodic three-component CG systems."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator, preconditioner

from ._typing import kernel

if TYPE_CHECKING:
    from collections.abc import Callable

    # Warp generates concrete BSR structures and indexed array types at runtime.
    BsrMatrix = GridIndices = Indices = Blocks = Entries = Vectors = Any
else:
    Indices = wp.array[wp.int32]
    GridIndices = wp.array2d[wp.int32]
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


@kernel
def _restrict(
    residual: Vectors, indices: GridIndices, weights: Entries, forces: Vectors
) -> None:
    node = wp.tid()
    for corner in range(8):
        wp.atomic_add(
            forces, indices[corner, node], residual[node] * weights[corner, node]
        )


@kernel
def _prolong(
    coarse: Vectors,
    indices: GridIndices,
    weights: Entries,
    result: Vectors,
    scale: wp.float64,
) -> None:
    node = wp.tid()
    value = wp.vec3d()
    for corner in range(8):
        value += coarse[indices[corner, node]] * weights[corner, node]
    result[node] += value * scale


class AuxiliaryGrid:
    r"""Add a periodic grid correction to block Jacobi on an irregular mesh.

    The same trilinear weights restrict forces and interpolate displacement.
    Translating the grid puts the pinned node exactly at the BPX origin.
    The correction :math:`P B P^T` therefore preserves the pin and is
    symmetric positive semidefinite. Only the preconditioner sees this grid.
    """

    def __init__(
        self, nodes: np.ndarray, shear: float, bpx: Callable[[int], LinearOperator]
    ) -> None:
        # Roughly one coarse node per eight mesh nodes, on a dyadic grid.
        side = 2 ** max(2, round(np.log2(len(nodes)) / 3) - 1)
        points = (nodes - nodes[0]) * side
        lower = np.floor(points).astype(int)
        delta = points - lower
        corners = np.indices((2, 2, 2)).reshape(3, 8).T[:, None, :]
        weights = np.where(corners, delta, 1 - delta).prod(axis=2)
        indices = np.ravel_multi_index(
            np.moveaxis((lower + corners) % side, 2, 0), (side,) * 3
        )
        self.indices = wp.array(indices, dtype=wp.int32)
        self.weights = wp.array(weights, dtype=wp.float64)
        self.forces = wp.empty(side**3, dtype=wp.vec3d)
        self.correction = wp.empty_like(self.forces)
        self.grid = bpx(side)
        # BPX supplies the level weights. Scale its compliance by shear stiffness.
        self.scale = wp.float64(1.0 / (3.0 * shear))

    def combine(self, local: LinearOperator) -> LinearOperator:
        """Reuse grid transfers as the local tangent changes during Newton."""

        def apply(
            x: wp.array[Any],
            y: wp.array[Any],
            z: wp.array[Any],
            alpha: float,
            beta: float,
        ) -> None:
            if alpha != 1 or beta != 0:
                msg = "Only PCG preconditioning is supported"
                raise ValueError(msg)
            local.matvec(x, y, z, alpha=alpha, beta=beta)
            self.forces.zero_()
            wp.launch(
                _restrict, x.size, inputs=[x, self.indices, self.weights, self.forces]
            )
            self.grid.matvec(self.forces, self.correction, self.correction, 1.0, 0.0)
            wp.launch(
                _prolong,
                x.size,
                inputs=[self.correction, self.indices, self.weights, z, self.scale],
            )

        return LinearOperator(local.shape, local.dtype, local.device, apply)


def periodic_system(
    matrix: BsrMatrix, multigrid: LinearOperator | AuxiliaryGrid | None
) -> tuple[BsrMatrix | LinearOperator, LinearOperator]:
    """Pack compact 3x3 rows for repeated CUDA products under the active device.

    Each group of 32 nodes shares a stride. Adjacent threads read the same
    block component from consecutive addresses. Bound padding on irregular
    meshes and keep Warp's standard path for short or multigrid solves.
    """
    if isinstance(multigrid, AuxiliaryGrid):
        operator, local = periodic_system(matrix, None)
        return operator, multigrid.combine(local)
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
