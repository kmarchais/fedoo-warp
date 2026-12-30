"""Move a periodic Tet4 mesh for trial evaluations between independent remeshes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import fedoo as fd
import numpy as np
import warp as wp

from examples.level_set import Sheet
from examples.spline_mesh import DIMENSIONS, value_gradient
from fedoo_warp._typing import kernel  # ruff: ignore[import-private-name] - Use the project's Warp kernel decorator.

if TYPE_CHECKING:
    from typing import Any

    Scalars = Points = Flags = Cells = Position = Indices = Metrics = Any
    from examples.pore_fem import TetGrid
else:
    Position = wp.vec3d
    Indices = wp.vec4i
    Metrics = wp.vec2d
    Scalars = wp.array[wp.float64]
    Points = wp.array[wp.vec3d]
    Flags = wp.array[wp.int32]
    Cells = wp.array[wp.vec4i]

wp.set_module_options({"enable_backward": False})


@wp.func
def _vector(x: wp.float64, y: wp.float64, z: wp.float64) -> Position:
    return wp.vec3d(x, y, z)


@wp.func
def _project(
    point: Position, coeff: Scalars, size: int, level: wp.float64, wall: int
) -> Position:
    # Freeze the cut plane and smoothly reduce normal motion near the cut.
    zero = wp.float64(0.0)
    weight = _vector(zero, zero, zero)
    for axis in range(3):
        distance = wp.min(point[axis], wp.float64(1.0) - point[axis])
        weight[axis] = distance * distance / (distance * distance + wp.float64(0.0025))
    # Suppress the singular normal velocity near interior stationary points.
    damping = wp.float64(0.0) if wall != 0 else wp.float64(3600.0) * level * level
    moved = point
    for _ in range(3):
        sample = value_gradient(coeff, size, moved)
        gradient = _vector(sample[1], sample[2], sample[3])
        normal = wp.cw_mul(gradient, weight)
        denom = wp.dot(gradient, normal) + damping
        if denom > wp.float64(0.0):
            moved -= normal * ((sample[0] - level) / denom)
    return moved


@kernel
def _move(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - One thread per node with separate immutable source and target buffers.
    source: Scalars,
    target: Scalars,
    size: int,
    nodes: Points,
    skin: Flags,
    output: Points,
    failed: Flags,
) -> None:
    i = wp.tid()
    point = nodes[i]
    level = value_gradient(source, size, point)[0]
    wall = skin[i]
    moved = _project(point, target, size, level, wall)
    output[i] = moved
    for axis in range(3):
        x = moved[axis]
        if not wp.isfinite(x) or x < wp.float64(0.0) or x > wp.float64(1.0):
            wp.atomic_max(failed, 0, 1)
            return
    if wall != 0:
        residual = value_gradient(target, size, moved)[0] - level
        if not wp.isfinite(residual) or wp.abs(residual) > wp.float64(1.0e-7):
            wp.atomic_max(failed, 0, 1)


@wp.func
def _metrics(nodes: Points, tet: Indices) -> Metrics:
    origin = nodes[tet[0]]
    a = nodes[tet[1]] - origin
    b = nodes[tet[2]] - origin
    c = nodes[tet[3]] - origin
    det = wp.dot(a, wp.cross(b, c))
    length = wp.dot(a, a) + wp.dot(b, b) + wp.dot(c, c)
    length += wp.dot(a - b, a - b) + wp.dot(b - c, b - c) + wp.dot(c - a, c - a)
    return wp.vec2d(det, length)


@kernel
def _volumes(before: Points, after: Points, cells: Cells, volumes: Scalars) -> None:
    i = wp.tid()
    old = _metrics(before, cells[i])
    new = _metrics(after, cells[i])
    # Reject collapse or a large loss in mean ratio quality before any solve.
    # Q = 12 (det/2)^(2/3) / sum(edge_length^2). Compare its cube.
    left = new[0] * new[0] * old[1] * old[1] * old[1]
    right = old[0] * old[0] * new[1] * new[1] * new[1]
    if (
        old[0] > wp.float64(0.0)
        and new[0] > wp.float64(0.25) * old[0]
        and left > wp.float64(0.125) * right
    ):
        volumes[i] = new[0]
    else:
        volumes[i] = wp.float64(-1.0)


class RemeshRequiredError(Exception):
    """The candidate needs a new conforming mesh."""


class TetMotion:
    """Keep immutable connectivity and restart every proposal at the same nodes."""

    def __init__(
        self,
        field: np.ndarray,
        grid: TetGrid,
        skin: np.ndarray,
        *,
        device: str = "cuda:0",
    ) -> None:
        if field.ndim != DIMENSIONS or len(set(field.shape)) != 1 or not field.size:
            msg = "Expected a cubic periodic field"
            raise ValueError(msg)
        if grid.cells.min() < 0 or grid.cells.max() >= len(grid.nodes):
            msg = "Invalid Tet4 connectivity"
            raise ValueError(msg)
        self.device = device
        self.shape = field.shape
        self.grid = grid
        self.source = self._coefficients(field)
        self.nodes = wp.array(grid.nodes, dtype=wp.vec3d, device=device)
        self.cells = wp.array(grid.cells, dtype=wp.vec4i, device=device)
        wall = np.zeros(len(grid.nodes), dtype=np.int32)
        wall[skin] = 1
        self.wall = wp.array(wall, dtype=wp.int32, device=device)
        self.output = wp.empty_like(self.nodes)
        self.volumes = wp.empty(len(grid.cells), dtype=wp.float64, device=device)
        self.failed = wp.zeros(1, dtype=wp.int32, device=device)

    def _coefficients(self, field: np.ndarray) -> Scalars:
        padded = np.pad(field, (1, 2), mode="wrap")
        return wp.array(padded.ravel(), dtype=wp.float64, device=self.device)

    def build(self, field: np.ndarray) -> Sheet:
        """Abort the whole trial if a single mesh cannot follow the field."""
        sheet = self.trial(field)
        if sheet is None:
            raise RemeshRequiredError
        return sheet

    def trial(self, field: np.ndarray) -> Sheet | None:
        """Return a tentative mesh, or request a fresh mesh on failed motion."""
        if field.shape != self.shape or not np.isfinite(field).all():
            return None
        self.failed.zero_()
        wp.launch(
            _move,
            len(self.nodes),
            inputs=[
                self.source,
                self._coefficients(field),
                len(field),
                self.nodes,
                self.wall,
                self.output,
                self.failed,
            ],
            device=self.device,
        )
        if self.failed.numpy()[0]:
            return None
        det = self._check()
        if np.any(det <= 0):
            if not self._repair(det):
                return None
            det = self._check()
            if np.any(det <= 0):
                return None
        nodes = self.output.numpy()
        if self.device == "cpu":
            nodes = nodes.copy()
        mesh = fd.Mesh(nodes, self.grid.cells, "tet4")
        return Sheet(field, mesh, float(det.sum() / 6))

    def _check(self) -> np.ndarray:
        wp.launch(
            _volumes,
            len(self.cells),
            inputs=[self.nodes, self.output, self.cells, self.volumes],
            device=self.device,
        )
        return self.volumes.numpy()

    def _repair(self, det: np.ndarray) -> bool:
        # Average displacements over each failed vertex's incident cells.
        # Neither the physical wall nor the periodic cuts may move in repair.
        cells = self.grid.cells
        nodes = self.grid.nodes
        mobile = np.all((nodes > 0) & (nodes < 1), axis=1)
        mobile[self.wall.numpy() != 0] = False
        active = np.zeros(len(nodes), dtype=bool)
        active[cells[det <= 0]] = True
        active &= mobile
        if not active.any():
            return False
        rows, corners = np.nonzero(active[cells])
        ids = cells[rows, corners]
        repaired = self.output.numpy().copy()
        shift = repaired - nodes
        total = np.zeros_like(shift)
        np.add.at(total, ids, shift[cells[rows]].sum(axis=1) - shift[ids])
        counts = np.bincount(ids, minlength=len(nodes))
        shift[active] = total[active] / (3 * counts[active, None])
        repaired[active] = nodes[active] + shift[active]
        if np.any((repaired[active] <= 0) | (repaired[active] >= 1)):
            return False
        self.output.assign(repaired)
        return True
