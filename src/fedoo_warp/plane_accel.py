"""Block ELL operator and an auxiliary grid for irregular plane meshes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp

from ._typing import kernel

Float64 = wp.float64
TILE = 256
if TYPE_CHECKING:
    PackedField = Any
    ScalarArray = ScalarField = IndexArray = IndexField = BlockField = RealArray = (
        RealField
    ) = Any
else:
    ScalarArray = wp.array[Float64]
    ScalarField = wp.array2d[Float64]
    IndexArray = wp.array[wp.int32]
    IndexField = wp.array2d[wp.int32]
    BlockField = wp.array2d[wp.mat22d]
    PackedField = wp.array2d[wp.mat22f]
    RealArray = wp.array[Any]
    RealField = wp.array2d[Any]


@kernel
def assemble(
    offset: IndexArray,
    links: IndexArray,
    triangles: IndexField,
    grad: ScalarField,
    area: ScalarArray,
    tangent: ScalarField,
    cols: IndexField,
    blocks: BlockField,
) -> None:
    """Accumulate element tangent entries into the nodal sparse stencil."""
    # One thread owns a row, accumulating B_i^T C B_j once per Newton solve.
    row = int(wp.tid())  # ty: ignore[invalid-argument-type]
    count = wp.int32(0)
    for k in range(offset[row], offset[row + 1]):
        code = links[k]
        element = code // 3
        local_row = code % 3
        weighted_dx = area[element] * grad[local_row, element]
        weighted_dy = area[element] * grad[local_row + 3, element]
        xx = weighted_dx * tangent[0, element] + weighted_dy * tangent[2, element]
        xy = weighted_dx * tangent[1, element] + weighted_dy * tangent[4, element]
        xt = weighted_dx * tangent[2, element] + weighted_dy * tangent[5, element]
        yx = weighted_dy * tangent[1, element] + weighted_dx * tangent[2, element]
        yy = weighted_dy * tangent[3, element] + weighted_dx * tangent[4, element]
        yt = weighted_dy * tangent[4, element] + weighted_dx * tangent[5, element]
        for j in range(3):
            col = triangles[element, j]
            slot = wp.int32(0)
            while slot < count:
                if cols[slot, row] == col:
                    break
                slot += 1
            gradient_x = grad[j, element]
            gradient_y = grad[j + 3, element]
            block = wp.mat22d(
                xx * gradient_x + xt * gradient_y,
                xy * gradient_y + xt * gradient_x,
                yx * gradient_x + yt * gradient_y,
                yy * gradient_y + yt * gradient_x,
            )
            if slot == count:
                cols[slot, row] = col
                count += 1
            else:
                block += blocks[slot, row]
            blocks[slot, row] = block
    cols[count, row] = -1


@kernel
def round_blocks(cols: IndexField, assembled: BlockField, packed: PackedField) -> None:
    """Round each complete nodal block once, after summing all adjacent elements."""
    row = int(wp.tid())  # ty: ignore[invalid-argument-type]
    for slot in range(cols.shape[0]):
        if cols[slot, row] < 0:
            break
        packed[slot, row] = wp.mat22f(assembled[slot, row])


@kernel
def action(
    node_count: int,
    cols: IndexField,
    blocks: RealField,
    mask: ScalarArray,
    direction: RealArray,
    matrix_product: RealArray,
    partial: RealArray,
    done: IndexArray,
) -> None:
    """Apply the assembled stencil while preserving constrained components."""
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment,not-iterable]
    i = bid * TILE + tid
    dot = partial.dtype(0.0)
    if i < node_count:
        row_sum = wp.types.vector(length=2, dtype=direction.dtype)
        for k in range(cols.shape[0]):
            j = cols[k, i]
            if j < 0:
                break
            neighbor = wp.types.vector(
                direction[j], direction[node_count + j], dtype=direction.dtype
            )
            row_sum += blocks[k, i] * neighbor
        x = row_sum[0] if mask[i] != Float64(0.0) else direction[i]
        y = (
            row_sum[1]
            if mask[node_count + i] != Float64(0.0)
            else direction[node_count + i]
        )
        matrix_product[i] = x
        matrix_product[node_count + i] = y
        dot = direction[i] * x + direction[node_count + i] * y
    wp.tile_store(partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]


@kernel
def scatter(
    node_count: int,
    grid_side: int,
    base: IndexArray,
    weights: RealField,
    residual: RealArray,
    coarse: RealArray,
    done: IndexArray,
) -> None:
    """Distribute the fine-grid residual to nearby grid nodes."""
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    node_residual = coarse.dtype(residual[i], residual[node_count + i])
    for j in range(4):
        wp.atomic_add(
            coarse,
            base[i] + (j % 2) + (j // 2) * grid_side,
            node_residual * weights[j, i],
        )


@kernel
def restrict(
    coarse_side: int, fine: RealArray, coarse: RealArray, done: IndexArray
) -> None:
    """Restrict the residual to the next coarser grid."""
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fine_side = 2 * coarse_side - 1
    weighted_sum = coarse.dtype()
    for j in range(3):
        y = 2 * (i // coarse_side) + j - 1
        for k in range(3):
            x = 2 * (i % coarse_side) + k - 1
            if x >= 0 and x < fine_side and y >= 0 and y < fine_side:
                weight = (2 - wp.abs(j - 1)) * (2 - wp.abs(k - 1))
                weighted_sum += fine[y * fine_side + x] * (
                    fine.dtype.dtype(weight) * fine.dtype.dtype(0.25)
                )
    coarse[i] = weighted_sum


@kernel
def add_level(
    fine_side: int,
    mask: RealArray,
    level: RealArray,
    coarse: RealArray,
    done: IndexArray,
) -> None:
    """Accumulate the masked correction from one multigrid level."""
    if done[0] != 0:
        return
    i = int(wp.tid())  # ty: ignore[invalid-argument-type]
    correction = wp.cw_mul(level[i], mask[i])
    if fine_side > 2:
        coarse_side = (fine_side + 1) // 2
        y = i // fine_side
        x = i % fine_side
        p = (y // 2) * coarse_side + x // 2
        dx = x % 2
        dy = (y % 2) * coarse_side
        correction += (
            coarse[p] + coarse[p + dx] + coarse[p + dy] + coarse[p + dx + dy]
        ) * level.dtype.dtype(0.25)
    level[i] = correction


@kernel
def prolong(
    node_count: int,
    grid_side: int,
    base: IndexArray,
    weights: RealField,
    mask: ScalarArray,
    coarse: RealArray,
    residual: RealArray,
    inverse_diagonal: ScalarField,
    preconditioned: RealArray,
    partial: RealArray,
    done: IndexArray,
) -> None:
    """Interpolate the grid correction back to the original nodes."""
    if done[0] != 0:
        return
    bid, tid = wp.tid()  # ty: ignore[invalid-assignment,not-iterable]
    i = bid * TILE + tid
    dot = partial.dtype(0.0)
    if i < node_count:
        correction = coarse.dtype()
        for j in range(4):
            correction += (
                coarse[base[i] + (j % 2) + (j // 2) * grid_side] * weights[j, i]
            )
        rx = residual[i]
        ry = residual[node_count + i]
        zx = (
            residual.dtype(inverse_diagonal[0, i]) * rx
            + residual.dtype(inverse_diagonal[1, i]) * ry
            + residual.dtype(mask[i]) * correction[0]
        )
        zy = (
            residual.dtype(inverse_diagonal[1, i]) * rx
            + residual.dtype(inverse_diagonal[2, i]) * ry
            + residual.dtype(mask[node_count + i]) * correction[1]
        )
        preconditioned[i] = zx
        preconditioned[node_count + i] = zy
        dot = rx * zx + ry * zy
    wp.tile_store(partial, wp.tile_sum(wp.tile(dot)), offset=bid)  # ty: ignore[no-matching-overload]


# Register both precisions before capturing the first CUDA graph.
for _scalar, _vector, _block in (
    (wp.float32, wp.vec2f, wp.mat22f),
    (wp.float64, wp.vec2d, wp.mat22d),
):
    _values = wp.array[_scalar]
    _weights = wp.array2d[_scalar]
    _vectors = wp.array[_vector]
    wp.overload(
        action,
        [
            int,
            IndexField,
            wp.array2d[_block],
            ScalarArray,
            _values,
            _values,
            _values,
            IndexArray,
        ],
    )
    wp.overload(
        scatter, [int, int, IndexArray, _weights, _values, _vectors, IndexArray]
    )
    wp.overload(restrict, [int, _vectors, _vectors, IndexArray])
    wp.overload(add_level, [int, _vectors, _vectors, _vectors, IndexArray])
    wp.overload(
        prolong,
        [
            int,
            int,
            IndexArray,
            _weights,
            ScalarArray,
            _vectors,
            _values,
            ScalarField,
            _values,
            _values,
            IndexArray,
        ],
    )


class PlaneGrid:
    """Additive BPX on a Cartesian background grid. No remeshing of the FE model."""

    def __init__(
        self, nodes: np.ndarray, young: float, precision: type = Float64
    ) -> None:
        self.young = young
        xy = nodes[:, :2]
        self.coords = (xy - xy.min(axis=0)) / np.ptp(xy, axis=0)
        side = 2 ** round(np.log2(np.sqrt(len(nodes)) / 2)) + 1
        self.side = side
        grid_coordinates = self.coords * (side - 1)
        cell_indices = np.minimum(grid_coordinates.astype(np.int32), side - 2)
        x, y = (grid_coordinates - cell_indices).T
        self.base = wp.array(
            cell_indices[:, 0] + cell_indices[:, 1] * side, dtype=wp.int32
        )
        self.interpolation_weights = wp.array(
            np.array([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y]),
            dtype=precision,
        )
        vector = wp.vec2f if precision is wp.float32 else wp.vec2d
        self.levels = []
        while side > 1:
            self.levels.append((
                side,
                wp.zeros(side * side, dtype=vector),
                wp.zeros(side * side, dtype=vector),
            ))
            side = (side + 1) // 2

    def set_mask(self, fixed: np.ndarray) -> None:
        """Exclude coarse basis functions centered on constrained nodes."""
        # Drop coarse basis functions centred on constrained nodes. The
        # exact constraint projection still acts on every fine-grid update.
        indices, component = np.nonzero(np.asarray(fixed).reshape(2, -1).T)
        for side, _, mask in self.levels:
            x, y = np.rint(self.coords[indices] * (side - 1)).astype(int).T
            weights = np.full(
                (side * side, 2),
                0.7 / self.young,
                dtype=wp.dtype_to_numpy(self.interpolation_weights.dtype),
            )
            weights[x + y * side, component] = 0.0
            mask.assign(weights)

    def apply(self, engine: Any) -> None:
        """Apply the multilevel preconditioner to the current residual."""
        levels = self.levels
        first = levels[0][1]
        first.zero_()
        wp.launch(
            scatter,
            engine.node_count,
            inputs=[
                engine.node_count,
                self.side,
                self.base,
                self.interpolation_weights,
                engine.residual,
                first,
                engine.done,
            ],
        )
        for j, (side, values, _) in enumerate(levels[1:]):
            wp.launch(
                restrict, side * side, inputs=[side, levels[j][1], values, engine.done]
            )
        previous_level = levels[-1][1]
        for side, values, mask in reversed(levels):
            wp.launch(
                add_level,
                side * side,
                inputs=[side, mask, values, previous_level, engine.done],
            )
            previous_level = values
        wp.launch_tiled(
            prolong,
            dim=[engine.n_blocks_n],
            inputs=[
                engine.node_count,
                self.side,
                self.base,
                self.interpolation_weights,
                engine.mask64,
                first,
                engine.residual,
                engine.inv_diag,
                engine.preconditioned,
                engine.rho_partial,
                engine.done,
            ],
            block_dim=TILE,
        )
