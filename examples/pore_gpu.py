"""FP64 MINRES for the three simultaneous right-hand sides of periodic Stokes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import warp as wp
from scipy.sparse import csr_matrix

from examples.pore_fem import Pores, TetGrid
from fedoo_warp._typing import kernel, override  # ruff: ignore[import-private-name] - Use the project's Warp decorators.

if TYPE_CHECKING:
    from typing import Any

    Vectors = Scalars = Partial = Indices = Any
else:
    Vectors = wp.array[wp.vec3d]
    Scalars = wp.array[wp.float64]
    Indices = wp.array[wp.int32]
    Partial = wp.array2d[wp.float64]

TILE_DIM = 256
WIDTH = 32
BATCH = 24
AXES = 3
SCALED_RESIDUAL = 1.0e-11
# Device state slots for the symmetric Lanczos recurrence and Givens rotations.
ALPHA, BETA, COS, SIN, DBAR, EPS, RES, PHI, INV, DELTA, OLD_EPS, NEXT, INV_BETA = range(
    13
)


@kernel
def _pack(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Convert CSR to interleaved rows while copying values.
    offsets: Indices,
    indices: Indices,
    values: Scalars,
    scale: Scalars,
    order: Indices,
    starts: Indices,
    stride: int,
    columns: Indices,
    entries: Scalars,
) -> None:
    thread = wp.tid()
    row = order[thread]
    slot = starts[thread]
    for index in range(offsets[row], offsets[row + 1]):
        columns[slot] = indices[index]
        entries[slot] = values[index] * scale[indices[index]] * scale[row]
        slot += stride


@kernel
def _multiply(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Share a sparse multiply across three independent systems.
    order: Indices,
    starts: Indices,
    stride: int,
    lengths: Indices,
    indices: Indices,
    values: Scalars,
    current: Vectors,
    prior: Vectors,
    state: Vectors,
    work: Vectors,
    partial: Partial,
    rows: int,
) -> None:
    block, lane = wp.tid()  # ty: ignore[invalid-assignment, not-iterable] - One-dimensional tiled launch.
    thread = block * TILE_DIM + lane
    dot = wp.vec3d(0.0)
    if thread < rows:
        row = order[thread]
        slot = starts[thread]
        value = wp.vec3d(0.0)
        for _ in range(lengths[row]):
            value += values[slot] * current[indices[slot]]
            slot += stride
        value -= wp.cw_mul(state[BETA], prior[row])
        work[row] = value
        dot = wp.cw_mul(current[row], value)
    for i in range(AXES):
        wp.tile_store(partial[i], wp.tile_sum(wp.tile(dot[i])), offset=block)  # ty: ignore[no-matching-overload, not-subscriptable] - Warp lowers vector indexing and tile stores at compile time.


def _packed(matrix: csr_matrix) -> list[Any]:
    """Group similar row lengths and interleave entries for adjacent GPU threads."""
    lengths = np.diff(matrix.indptr)
    rows = len(lengths)
    order = np.argsort(lengths, kind="stable")
    widths = np.maximum.reduceat(lengths[order], np.arange(0, rows, WIDTH))
    ends = np.cumsum(widths, dtype=np.int64) * WIDTH
    size = int(ends[-1])
    stride = WIDTH
    # Bound padding even if a single row spans the whole matrix.
    if size > 4 * matrix.nnz or size > np.iinfo(np.int32).max:
        order = np.arange(rows)
        stride = 1
        size = matrix.nnz
        starts = matrix.indptr[:-1]
    else:
        starts = (
            np.repeat(ends - widths * WIDTH, WIDTH)[:rows] + np.arange(rows) % WIDTH
        )
    permutation = wp.array(order, dtype=wp.int32)
    offsets = wp.array(starts, dtype=wp.int32)
    columns = wp.empty(size, dtype=wp.int32)
    entries = wp.empty(size, dtype=wp.float64)
    return [
        permutation,
        offsets,
        stride,
        wp.array(lengths, dtype=wp.int32),
        columns,
        entries,
    ]


@kernel
def _sum(partial: Partial, state: Vectors, slot: int, blocks: int) -> None:
    axis, lane = wp.tid()  # ty: ignore[invalid-assignment, not-iterable] - One tile per pressure gradient.
    value = wp.float64(0.0)
    for j in range(lane, blocks, TILE_DIM):
        value += partial[axis, j]
    total = wp.tile_sum(wp.tile(value))[0]  # ty: ignore[not-subscriptable] - A one-element Warp tile.
    if lane == 0:
        state[slot][axis] = total


@kernel
def _orthogonalize(
    current: Vectors, work: Vectors, state: Vectors, partial: Partial, rows: int
) -> None:
    block, lane = wp.tid()  # ty: ignore[invalid-assignment, not-iterable] - One-dimensional tiled launch.
    thread = block * TILE_DIM + lane
    dot = wp.vec3d(0.0)
    if thread < rows:
        value = work[thread] - wp.cw_mul(state[ALPHA], current[thread])
        work[thread] = value
        dot = wp.cw_mul(value, value)
    for i in range(AXES):
        wp.tile_store(partial[i], wp.tile_sum(wp.tile(dot[i])), offset=block)  # ty: ignore[no-matching-overload, not-subscriptable] - Warp lowers vector indexing and tile stores at compile time.


@kernel
def _rotate(state: Vectors) -> None:
    # Each flow direction has its own tridiagonal system.
    i = wp.tid()
    beta = wp.sqrt(state[NEXT][i])
    alpha = state[ALPHA][i]
    cosine = state[COS][i]
    sine = state[SIN][i]
    old = state[DBAR][i]
    diag = sine * old - cosine * alpha
    gamma = wp.max(wp.sqrt(diag * diag + beta * beta), wp.float64(1.0e-100))
    state[DELTA][i] = cosine * old + sine * alpha
    state[OLD_EPS][i] = state[EPS][i]
    state[EPS][i] = sine * beta
    state[DBAR][i] = -cosine * beta
    state[BETA][i] = beta
    state[INV_BETA][i] = wp.float64(1.0) / wp.max(beta, wp.float64(1.0e-100))
    state[COS][i] = diag / gamma
    state[SIN][i] = beta / gamma
    state[PHI][i] = diag / gamma * state[RES][i]
    state[RES][i] = beta / gamma * state[RES][i]
    state[INV][i] = wp.float64(1.0) / gamma


@kernel
def _update(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Fuse vector updates while the current row is in registers.
    current: Vectors,
    work: Vectors,
    state: Vectors,
    last: Vectors,
    older: Vectors,
    solution: Vectors,
) -> None:
    row = wp.tid()
    q = current[row]
    w = wp.cw_mul(
        q - wp.cw_mul(state[OLD_EPS], older[row]) - wp.cw_mul(state[DELTA], last[row]),
        state[INV],
    )
    older[row] = w
    solution[row] = solution[row] + wp.cw_mul(state[PHI], w)  # ruff: ignore[non-augmented-assignment] - += emits an atomic in Warp.
    work[row] = wp.cw_mul(work[row], state[INV_BETA])


@kernel
def _check(state: Vectors, running: Indices, count: Indices, limit: Indices) -> None:
    steps = count[0] + BATCH
    count[0] = steps
    done = True
    for axis in range(AXES):
        if wp.abs(state[RES][axis]) >= wp.float64(SCALED_RESIDUAL):
            done = False
    if done or steps + BATCH > limit[0]:
        running[0] = 0


@dataclass
class WarpMinres:
    """Solve a symmetric indefinite CSR system on CUDA with diagonal scaling.

    The caller checks the true residual in the original physical units.
    The pressure block gets extra weight since its diagonal contains only
    the stabilization term. No penalty is added to the physical equations.
    """

    device: str = "cuda:0"
    maxiter: int = 2400
    iterations: int = 0
    _workspace: _Iteration | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _prior: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __call__(self, matrix: csr_matrix, rhs: np.ndarray) -> np.ndarray:
        """Share the sparse operator and launches across three independent solves."""
        if matrix.shape[0] != matrix.shape[1] or matrix.nnz > np.iinfo(np.int32).max:
            msg = "Expected a square CSR matrix with 32-bit indices"
            raise ValueError(msg)
        if rhs.shape != (matrix.shape[0], AXES):
            msg = "Expected three flow directions"
            raise ValueError(msg)
        diag = matrix.diagonal()
        if not np.all(np.isfinite(diag) & (np.abs(diag) > 0)):
            msg = "Missing Stokes diagonal"
            raise ValueError(msg)
        scale = 1 / np.sqrt(np.where(diag < 0, -2 * diag, diag))
        b = scale[:, None] * rhs
        norm = np.linalg.norm(b, axis=0)
        if not np.all(np.isfinite(norm) & (norm > 0)):
            msg = "Expected three nonzero loads"
            raise ValueError(msg)
        # Reuse a previous state only if all three equations get a better start.
        # Keep the stopping test relative to the original scaled loads.
        guess = None
        start = norm
        if self._prior is not None and self._prior.shape == rhs.shape:
            residual = scale[:, None] * (rhs - matrix @ self._prior)
            size = np.linalg.norm(residual, axis=0)
            if np.all((size < norm) & (size > SCALED_RESIDUAL * norm)):
                guess, b, start = self._prior, residual, size
        with wp.ScopedDevice(self.device):
            solver = self._workspace
            if solver is None or not solver.matches(matrix):
                solver = _Iteration(matrix)
                self._workspace = solver
            solver.reset(matrix.data, scale, b / start, start / norm)
            x, self.iterations = solver.run(self.maxiter)
        solution = x * norm * scale[:, None]
        if guess is not None:
            solution += guess
        self._prior = solution.copy()
        return solution


class _Iteration:
    """Hold one CSR pattern and the CUDA graph that references its buffers."""

    def __init__(self, matrix: csr_matrix) -> None:
        self.rows = matrix.shape[0]
        self.indptr = matrix.indptr.copy()
        self.indices = matrix.indices.copy()
        self.source = [wp.array(a, dtype=wp.int32) for a in (self.indptr, self.indices)]
        self.matrix = _packed(matrix)
        self.current = wp.empty(self.rows, dtype=wp.vec3d)
        self.prior, self.work, self.last, self.older, self.solution = (
            wp.empty_like(self.current) for _ in range(5)
        )
        self.blocks = (self.rows + TILE_DIM - 1) // TILE_DIM
        self.partial = wp.empty((AXES, self.blocks), dtype=wp.float64)
        self.state = wp.empty(13, dtype=wp.vec3d)
        wp.load_module(module=__name__, device=wp.get_device(), block_dim=TILE_DIM)
        self.conditional = wp.is_conditional_graph_supported()
        self.running, self.count, self.limit = (
            wp.zeros(1, dtype=wp.int32) for _ in range(3)
        )
        with wp.ScopedCapture(force_module_load=False) as capture:
            if self.conditional:
                wp.capture_while(self.running, self.batch)
            else:
                self.batch()
        self.graph = capture.graph

    def matches(self, matrix: csr_matrix) -> bool:
        return (
            bool(self.current.device == wp.get_device())
            and np.array_equal(self.indptr, matrix.indptr)
            and np.array_equal(self.indices, matrix.indices)
        )

    def reset(
        self,
        values: np.ndarray,
        scale: np.ndarray,
        normalized: np.ndarray,
        relative: np.ndarray,
    ) -> None:
        permutation, offsets, stride, _, columns, entries = self.matrix
        wp.launch(
            _pack,
            self.rows,
            inputs=[
                *self.source,
                wp.array(values, dtype=wp.float64),
                wp.array(scale, dtype=wp.float64),
                permutation,
                offsets,
                stride,
                columns,
                entries,
            ],
        )
        self.current.assign(normalized)
        for vector in (self.prior, self.last, self.older, self.solution):
            vector.zero_()
        initial = np.zeros((13, AXES))
        initial[COS] = -1
        initial[RES] = relative
        self.state.assign(initial)

    def batch(self) -> None:
        for _ in range(BATCH):
            self.step()
        if self.conditional:
            wp.launch(
                _check, 1, inputs=[self.state, self.running, self.count, self.limit]
            )

    def step(self) -> None:
        wp.launch_tiled(
            _multiply,
            dim=[self.blocks],
            inputs=[
                *self.matrix,
                self.current,
                self.prior,
                self.state,
                self.work,
                self.partial,
                self.rows,
            ],
            block_dim=TILE_DIM,
        )
        wp.launch_tiled(
            _sum,
            dim=[AXES],
            inputs=[self.partial, self.state, ALPHA, self.blocks],
            block_dim=TILE_DIM,
        )
        wp.launch_tiled(
            _orthogonalize,
            dim=[self.blocks],
            inputs=[self.current, self.work, self.state, self.partial, self.rows],
            block_dim=TILE_DIM,
        )
        wp.launch_tiled(
            _sum,
            dim=[AXES],
            inputs=[self.partial, self.state, NEXT, self.blocks],
            block_dim=TILE_DIM,
        )
        wp.launch(_rotate, AXES, inputs=[self.state])
        wp.launch(
            _update,
            self.rows,
            inputs=[
                self.current,
                self.work,
                self.state,
                self.last,
                self.older,
                self.solution,
            ],
        )
        # The captured batch returns both rings to their original positions.
        self.prior, self.current, self.work = self.current, self.work, self.prior
        self.last, self.older = self.older, self.last

    def run(self, limit: int) -> tuple[np.ndarray, int]:
        if limit < BATCH or limit > np.iinfo(np.int32).max - BATCH:
            msg = f"MINRES needs a valid iteration budget of at least {BATCH}"
            raise RuntimeError(msg)
        if self.conditional:
            self.running.fill_(1)
            self.count.zero_()
            self.limit.fill_(limit)
            wp.capture_launch(self.graph)
            if np.max(np.abs(self.state.numpy()[RES])) < SCALED_RESIDUAL:
                return self.solution.numpy(), int(self.count.numpy()[0])
        else:
            for iteration in range(BATCH, limit + 1, BATCH):
                wp.capture_launch(self.graph)
                if np.max(np.abs(self.state.numpy()[RES])) < SCALED_RESIDUAL:
                    return self.solution.numpy(), iteration
        msg = f"MINRES failed to converge in {limit} iterations"
        raise RuntimeError(msg)


class RepeatedPores(Pores):
    """Reuse the periodic CSR sparsity pattern as the cell deforms."""

    def __init__(self, grid: TetGrid) -> None:
        # Encode the local entry -> CSR slot map once for all velocity and
        # pressure blocks. Repeated COO sorting dominates host assembly.
        labels = grid.pairing()[grid.cells]
        count = int(labels.max() + 1)
        slots = labels[:, :, None].astype(np.int64) * count + labels[:, None, :]
        keys, inverse = np.unique(slots, return_inverse=True)
        self.slots = inverse.ravel()
        self.columns = (keys % count).astype(np.int32)
        self.offsets = np.searchsorted(keys, np.arange(count + 1) * count).astype(
            np.int32
        )
        super().__init__(grid)

    @override
    def assemble(self, local: np.ndarray) -> csr_matrix:
        """Accumulate the new coefficients without rediscovering connectivity."""
        values = np.broadcast_to(local, (len(self.cells), 4, 4))
        data = np.bincount(self.slots, values.ravel(), minlength=len(self.columns))
        return csr_matrix(
            (data, self.columns, self.offsets), shape=(self.count, self.count)
        )
