"""FP64 MINRES for the three simultaneous right-hand sides of periodic Stokes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import warp as wp
from scipy.sparse import csr_matrix

from examples.pore_fem import Pores, TetGrid
from fedoo_warp._typing import override  # ruff: ignore[import-private-name] - Use the Python 3.11 compatibility decorator from this project.

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    Vectors = Scalars = Indices = Any
else:
    Vectors = wp.array[wp.vec3d]
    Scalars = wp.array[wp.float64]
    Indices = wp.array[wp.int32]

kernel = cast("Callable[[Callable[..., None]], wp.Kernel]", wp.kernel)
BUCKETS = 256
BATCH = 24
AXES = 3
SCALED_RESIDUAL = 1.0e-11
# Device state slots for the symmetric Lanczos recurrence and Givens rotations.
ALPHA, BETA, COS, SIN, DBAR, EPS, RES, PHI, INV, DELTA, OLD_EPS, NEXT = range(12)


@kernel
def _multiply(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - One launch reads three CSR buffers and all Krylov vectors.
    offsets: Indices,
    indices: Indices,
    values: Scalars,
    current: Vectors,
    prior: Vectors,
    state: Vectors,
    work: Vectors,
    partial: Vectors,
) -> None:
    row = wp.tid()
    value = wp.vec3d(0.0)
    for k in range(offsets[row], offsets[row + 1]):  # ty: ignore[unsupported-operator] - The launch is one-dimensional.
        value += values[k] * current[indices[k]]
    value -= wp.cw_mul(state[BETA], prior[row])
    work[row] = value
    wp.atomic_add(partial, row % BUCKETS, wp.cw_mul(current[row], value))  # ty: ignore[unsupported-operator] - Scalar row index.


@kernel
def _sum(partial: Vectors, state: Vectors, slot: int) -> None:
    i = wp.tid()
    value = wp.float64(0.0)
    for j in range(BUCKETS):
        value += partial[j][i]
    state[slot][i] = value


@kernel
def _orthogonalize(
    current: Vectors, work: Vectors, state: Vectors, partial: Vectors
) -> None:
    row = wp.tid()
    value = work[row] - wp.cw_mul(state[ALPHA], current[row])
    work[row] = value
    wp.atomic_add(partial, row % BUCKETS, wp.cw_mul(value, value))  # ty: ignore[unsupported-operator] - Scalar row index.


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
    state[COS][i] = diag / gamma
    state[SIN][i] = beta / gamma
    state[PHI][i] = diag / gamma * state[RES][i]
    state[RES][i] = beta / gamma * state[RES][i]
    state[INV][i] = wp.float64(1.0) / gamma


@kernel
def _update(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Fuse vector updates while the current row is in registers.
    current: Vectors,
    prior: Vectors,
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
    older[row] = last[row]
    last[row] = w
    solution[row] = solution[row] + wp.cw_mul(state[PHI], w)  # ruff: ignore[non-augmented-assignment] - += emits an atomic in Warp.
    prior[row] = q
    current[row] = wp.cw_div(
        work[row],
        wp.max(state[BETA], wp.vec3d(wp.float64(1.0e-100))),  # ty: ignore[no-matching-overload] - Warp includes a vector overload.
    )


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

    def __call__(self, matrix: csr_matrix, rhs: np.ndarray) -> np.ndarray:
        """Share the sparse operator and launches across three independent solves."""
        if rhs.shape != (matrix.shape[0], AXES):
            msg = "Expected three flow directions"
            raise ValueError(msg)
        diag = matrix.diagonal()
        if not np.all(np.abs(diag) > 0):
            msg = "Missing Stokes diagonal"
            raise ValueError(msg)
        scale = 1 / np.sqrt(np.where(diag < 0, -6 * diag, diag))
        data = (
            matrix.data
            * scale[matrix.indices]
            * np.repeat(scale, np.diff(matrix.indptr))
        )
        b = scale[:, None] * rhs
        norm = np.linalg.norm(b, axis=0)
        if not np.all(norm > 0):
            msg = "Expected three nonzero loads"
            raise ValueError(msg)
        with wp.ScopedDevice(self.device):
            solver = _Iteration(matrix, data, b / norm)
            x, self.iterations = solver.run(self.maxiter)
        return x * norm * scale[:, None]


class _Iteration:
    def __init__(
        self, matrix: csr_matrix, values: np.ndarray, normalized: np.ndarray
    ) -> None:
        self.rows = len(normalized)
        self.matrix = [
            wp.array(matrix.indptr, dtype=wp.int32),
            wp.array(matrix.indices, dtype=wp.int32),
            wp.array(values, dtype=wp.float64),
        ]
        self.current = wp.array(normalized, dtype=wp.vec3d)
        self.prior, self.work, self.last, self.older, self.solution = (
            wp.zeros_like(self.current) for _ in range(5)
        )
        self.partial = wp.zeros(BUCKETS, dtype=wp.vec3d)
        initial = np.zeros((12, 3))
        initial[COS] = -1
        initial[RES] = 1
        self.state = wp.array(initial, dtype=wp.vec3d)

    def step(self) -> None:
        self.partial.zero_()
        wp.launch(
            _multiply,
            self.rows,
            inputs=[
                *self.matrix,
                self.current,
                self.prior,
                self.state,
                self.work,
                self.partial,
            ],
        )
        wp.launch(_sum, AXES, inputs=[self.partial, self.state, ALPHA])
        self.partial.zero_()
        wp.launch(
            _orthogonalize,
            self.rows,
            inputs=[self.current, self.work, self.state, self.partial],
        )
        wp.launch(_sum, AXES, inputs=[self.partial, self.state, NEXT])
        wp.launch(_rotate, AXES, inputs=[self.state])
        wp.launch(
            _update,
            self.rows,
            inputs=[
                self.current,
                self.prior,
                self.work,
                self.state,
                self.last,
                self.older,
                self.solution,
            ],
        )

    def run(self, limit: int) -> tuple[np.ndarray, int]:
        with wp.ScopedCapture() as capture:
            for _ in range(BATCH):
                self.step()
        for iteration in range(BATCH, limit + 1, BATCH):
            wp.capture_launch(capture.graph)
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
