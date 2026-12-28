"""Experimental two-level additive multigrid for Tet4 solids.

Use piecewise constant vector prolongation on spatial aggregates and one
block-Jacobi correction on each level. The coarse diagonal is assembled from
P.T @ K @ P without materializing either transfer operator.
"""

import numpy as np
import warp as wp

from ._typing import kernel, override
from .solid_cg import (
    _TILE_DIM,
    Float32,
    Float64,
    IndexArray,
    Matrix3D,
    Matrix3F,
    MatrixArray3D,
    MatrixArray3F,
    ScalarArray64,
    SparseSolidCG,
    Vector3F,
    VectorArray3F,
)


@kernel
def _diagonal(
    offsets: IndexArray,
    cols: IndexArray,
    blocks: MatrixArray3D,
    groups: IndexArray,
    coarse: MatrixArray3D,
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]  # 1D launch
    group = groups[i]
    if group >= 0:
        value = Matrix3D()
        for j in range(offsets[i], offsets[i + 1]):
            if groups[cols[j]] == group:
                value += blocks[j]
        wp.atomic_add(coarse, group, value)


@kernel
def _invert(coarse: MatrixArray3D, inverse: MatrixArray3F) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]  # 1D launch
    inv = wp.inverse(coarse[i])
    value = Matrix3F()
    for j in range(3):
        for k in range(3):
            value[j, k] = Float32(inv[j, k])  # ty: ignore[not-subscriptable]  # Warp matrix indexing
    inverse[i] = value


@kernel
def _restrict(
    groups: IndexArray, residual: VectorArray3F, coarse: VectorArray3F
) -> None:
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]  # 1D launch
    if groups[i] >= 0:
        wp.atomic_add(coarse, groups[i], residual[i])


@kernel
def _correct(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Warp kernels take positional buffers.
    count: int,
    groups: IndexArray,
    residual: VectorArray3F,
    inverse: MatrixArray3F,
    coarse: VectorArray3F,
    coarse_inverse: MatrixArray3F,
    output: VectorArray3F,
    partial: ScalarArray64,
    done: IndexArray,
) -> None:
    if done[0] != 0:
        return
    block, lane = wp.tid()  # ty: ignore[invalid-assignment,not-iterable]  # Tiled 2D launch
    i = block * _TILE_DIM + lane
    dot = Float64(0.0)
    if i < count:
        r = residual[i]
        value = inverse[i] * r
        group = groups[i]
        if group >= 0:
            value += coarse_inverse[group] * coarse[group]
        output[i] = value
        for j in range(3):
            dot += Float64(value[j]) * Float64(r[j])
    wp.tile_store(partial, wp.tile_sum(wp.tile(dot)), offset=block)  # ty: ignore[no-matching-overload]  # Warp tile overload


class AggregationCG(SparseSolidCG):
    """Fixed supports only. Pass fully constrained node indices as fixed."""

    _fuse = False

    def __init__(
        self, points: np.ndarray, fixed: np.ndarray, width: float, device: str
    ) -> None:
        super().__init__(len(points), device)
        free = np.ones(len(points), dtype=bool)
        free[fixed] = False
        groups = np.full(len(points), -1, dtype=np.int32)
        bins = np.floor((points[free] - points.min(axis=0)) / width)
        unique, ids = np.unique(bins, axis=0, return_inverse=True)
        groups[free] = ids.ravel()
        self.groups = wp.array(groups, dtype=wp.int32, device=device)
        self.count = max(len(unique), 1)
        self.coarse = wp.zeros(self.count, dtype=Vector3F, device=device)
        self.diagonal = wp.zeros(self.count, dtype=Matrix3D, device=device)
        self.coarse_inverse = wp.zeros(self.count, dtype=Matrix3F, device=device)

    @override
    def assemble(
        self, rows: IndexArray, columns: IndexArray, blocks: MatrixArray3D
    ) -> None:
        """Refresh both diagonal blocks when the material tangent changes."""
        super().assemble(rows, columns, blocks)
        self.diagonal.zero_()
        wp.launch(
            _diagonal,
            self.n_nodes,
            inputs=[
                self.matrix.offsets,
                self.matrix.columns,
                self.matrix.values,
                self.groups,
                self.diagonal,
            ],
        )
        wp.launch(_invert, self.count, inputs=[self.diagonal, self.coarse_inverse])

    @override
    def _run_init_unpacked(self) -> None:
        # Later iterations fuse restriction into the residual update.
        self.coarse.zero_()
        wp.launch(_restrict, self.n_nodes, inputs=[self.groups, self.r32, self.coarse])
        super()._run_init_unpacked()

    @override
    def _precondition(self, rho_dst: ScalarArray64) -> None:
        wp.launch_tiled(
            _correct,
            dim=[self.n_blocks_n],
            inputs=[
                self.n_nodes,
                self.groups,
                self.r32,
                self.inverse,
                self.coarse,
                self.coarse_inverse,
                self.z32,
                self.rho_partial,
                self.done,
            ],
            block_dim=_TILE_DIM,
        )
        self._finish_rho(rho_dst)
