"""Assemble the condensed MINI operator on moving tetrahedra with Warp."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import warp as wp
from scipy.sparse import csr_matrix

from examples.pore_fem import AXES, TetGrid
from examples.pore_gpu import RepeatedPores
from fedoo_warp._typing import kernel, override  # ruff: ignore[import-private-name] - Use the project's Warp decorators.

if TYPE_CHECKING:
    from typing import Any

    Vectors = Scalars = Indices = Table = Any
    Gradients: Any
else:
    Vectors = wp.array[wp.vec3d]
    Scalars = wp.array[wp.float64]
    Indices = wp.array[wp.int32]
    Table = wp.array2d[wp.int32]
    Gradients = wp.types.matrix(shape=(4, 3), dtype=wp.float64)


@kernel
def _assemble(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Fuse the element geometry, five blocks and two loads.
    points: Vectors,
    cells: Table,
    labels: Table,
    orientation: Scalars,
    slots: Table,
    stride: int,
    blocks: Scalars,
    mass: Scalars,
    pressure: Vectors,
    bubble: Scalars,
) -> None:
    element = wp.tid()
    origin = points[cells[element, 0]]
    a = points[cells[element, 1]] - origin
    b = points[cells[element, 2]] - origin
    c = points[cells[element, 3]] - origin
    det = wp.dot(a, wp.cross(b, c))
    volume = orientation[element] * det / wp.float64(6.0)
    if not (volume > wp.float64(0.0)) or not wp.isfinite(volume):
        bubble[element] = wp.float64(-1.0)
        return
    grad = Gradients()
    grad[1] = wp.cross(b, c) / det
    grad[2] = wp.cross(c, a) / det
    grad[3] = wp.cross(a, b) / det
    grad[0] = -(grad[1] + grad[2] + grad[3])
    trace = wp.float64(0.0)
    for i in range(4):
        trace += wp.dot(grad[i], grad[i])
    tau = wp.float64(3.0) / (wp.float64(140.0) * trace)
    bubble[element] = volume * tau
    weight = volume / wp.float64(4.0)
    for i in range(4):
        node = labels[element, i]
        wp.atomic_add(mass, node, weight)
        wp.atomic_add(pressure, node, (-volume * tau) * grad[i])
        for j in range(4):
            slot = slots[element, 4 * i + j]
            gram = volume * wp.dot(grad[i], grad[j])
            wp.atomic_add(blocks, slot, gram)
            wp.atomic_add(blocks, stride + slot, -tau * gram)
            for axis in range(3):
                wp.atomic_add(
                    blocks, (axis + 2) * stride + slot, weight * grad[i, axis]
                )


@kernel
def _gather(blocks: Scalars, slots: Indices, values: Scalars) -> None:
    index = wp.tid()
    values[index] = blocks[slots[index]]


class WarpPores(RepeatedPores):
    """Keep element connectivity and the reduced saddle-point layout on the device."""

    def __init__(self, grid: TetGrid, device: str = "cuda:0") -> None:
        super().__init__(grid)
        self.device = device
        stride = len(self.columns)
        if (2 + len(AXES)) * stride > np.iinfo(np.int32).max:
            msg = "The periodic block layout exceeds 32-bit indexing"
            raise ValueError(msg)

        # Send scalar slot numbers through the same constraints and transpose
        # as the CPU reference. Each reduced CSR entry then needs one gather.
        def encoded(block: int) -> csr_matrix:
            ids = np.arange(stride, dtype=np.int32) + block * stride
            return csr_matrix(
                (ids, self.columns, self.offsets), (self.count, self.count)
            )

        self.pattern = self.blocks(
            encoded(0), encoded(1), [encoded(2 + i) for i in AXES]
        )
        with wp.ScopedDevice(device):
            self.topology = [
                wp.array(grid.cells, dtype=wp.int32),
                wp.array(self.cells, dtype=wp.int32),
                wp.array(self.orientation, dtype=wp.float64),
                wp.array(self.slots.reshape(-1, 16), dtype=wp.int32),
            ]
            self.entries = wp.array(self.pattern.data, dtype=wp.int32)

    @override
    def assemble_at(self, nodes: np.ndarray) -> tuple[csr_matrix, np.ndarray, float]:
        """Return the physical CSR matrix for independent residual checks."""
        if nodes.shape != self.grid.nodes.shape:
            msg = "Expected one position per pore node"
            raise ValueError(msg)
        stride = len(self.columns)
        with wp.ScopedDevice(self.device):
            points = wp.array(nodes, dtype=wp.vec3d)
            blocks = wp.zeros((2 + len(AXES)) * stride, dtype=wp.float64)
            mass = wp.zeros(self.count, dtype=wp.float64)
            pressure = wp.zeros(self.count, dtype=wp.vec3d)
            bubble = wp.empty(len(self.cells), dtype=wp.float64)
            values = wp.empty(self.pattern.nnz, dtype=wp.float64)
            wp.launch(
                _assemble,
                len(self.cells),
                inputs=[points, *self.topology, stride, blocks, mass, pressure, bubble],
            )
            wp.launch(_gather, self.pattern.nnz, inputs=[blocks, self.entries, values])
            weights = bubble.numpy()
            if not np.all(np.isfinite(weights) & (weights > 0)):
                msg = "Collapsed or inverted pore element"
                raise ValueError(msg)
            matrix = csr_matrix(
                (values.numpy(), self.pattern.indices, self.pattern.indptr),
                shape=self.pattern.shape,
            )
            rhs = self.loads(mass.numpy(), pressure.numpy())
        return matrix, rhs, float(weights.sum())
