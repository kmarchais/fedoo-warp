"""Trace steady z-flow at each equilibrated load for the gallery."""

import logging
from pathlib import Path

import fedoo as fd
import numpy as np
from scipy.spatial import KDTree

from examples.loaded_design import Measurement
from examples.multiload import DEPTHS
from examples.permeability import compression
from examples.pore_fem import Pores
from examples.pore_gpu import WarpMinres
from examples.pore_gradient import nodal_fields

LOGGER = logging.getLogger(__name__)
Z = 2
MIN_SPEED = 0.00045


class Velocity:
    """Evaluate the MINI field, including the eliminated bubble inside each tet."""

    def __init__(self, fluid: Pores, nodes: np.ndarray, solution: np.ndarray) -> None:
        velocity, pressure = nodal_fields(fluid, solution[:, Z])
        self.linear = velocity[fluid.cells]
        corners = nodes[fluid.grid.cells]
        self.origin = corners[:, 0]
        self.tree = KDTree(corners.mean(axis=1))
        elements = fluid.elements(nodes)
        self.grad = elements.gradients
        force = np.eye(3)[Z] - np.einsum("ni,nij->nj", pressure[fluid.cells], self.grad)
        # For b = λ₁λ₂λ₃λ₄, mean(b) = 1/840 and mean(|∇b|²) = Σ|∇λ|²/15120.
        self.bubble = 18 * force / np.sum(self.grad**2, axis=(1, 2))[:, None]
        self.flux = elements.volume @ (self.linear.mean(axis=1) + self.bubble / 840)

    def sample(self, points: np.ndarray) -> np.ndarray:
        """Stop a trace if none of the nearby tetrahedra contains the point."""
        _, ids = self.tree.query(points, k=min(32, len(self.origin)))
        ids = ids.reshape(len(points), -1)
        offset = points[:, None] - self.origin[ids]
        weights = np.einsum("nkj,nkij->nki", offset, self.grad[ids])
        weights[:, :, 0] += 1
        inside = weights.min(axis=2)
        pick = np.arange(len(points)), inside.argmax(axis=1)
        cells, bary = ids[pick], weights[pick]
        value = np.einsum("ni,nij->nj", bary, self.linear[cells])
        value += self.bubble[cells] * bary.prod(axis=1, keepdims=True)
        value[inside[pick] < 0] = 0
        return value


def traces(field: Velocity, height: float) -> np.ndarray:
    """Integrate steady streamlines by midpoint steps in normalized model time."""
    row = (np.arange(12) + 0.5) / 12
    grid = np.meshgrid(row, row, [0.005, 0.5 * height])
    points = np.column_stack([axis.ravel() for axis in grid])
    paths = np.zeros((len(points), 480, 4))
    active = np.arange(len(points))
    for step in range(paths.shape[1]):
        if not active.size:
            break
        position = points[active]
        start = field.sample(position)
        middle = field.sample(position + 0.5 * start)
        speed = np.linalg.norm(start, axis=1)
        # Omit stagnant regions and stop at the edge of the displayed cell.
        keep = (speed > MIN_SPEED) & np.any(middle != 0, axis=1)
        active = active[keep]
        paths[active, step, :3] = position[keep]
        paths[active, step, 3] = speed[keep]
        points[active] += middle[keep]
    return paths[paths[:, 40, 3] > 0]


def save_flow(output: Path, palette: np.ndarray) -> None:
    """Check each integrated z flux against the permeability before tracing."""
    fd.ModelingSpace("3D")
    result = compression()
    record_flow(result, output, palette)


def streamlines(
    result: Measurement, index: int, *, lift: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Recover the z-driven velocity and deformed solid at one load state."""
    motion = result.motion
    fluid = motion.fluid
    depth = DEPTHS[index - 1] if index else 0.0
    scale = np.array([1.0, 1.0, 1 - depth])
    nodes = fluid.grid.nodes * scale
    wall = motion.solid.nodes * scale
    target = result.flow.unloaded
    if index:
        delta = result.fluctuation[Z, index - 1]
        nodes += motion.lift(delta) if lift is None else lift[index - 1]
        wall += delta
        target = result.flow.loaded[Z, index - 1]
    _, fields = fluid.response(nodes, 1 - depth, WarpMinres())
    velocity = Velocity(fluid, nodes, fields)
    np.testing.assert_allclose(
        velocity.flux / (1 - depth), target[:, Z], rtol=1e-6, atol=1e-11
    )
    return traces(velocity, 1 - depth), wall


def record_flow(result: Measurement, output: Path, palette: np.ndarray) -> None:
    """Keep the original scale and a shared speed range across all load states."""
    motion = result.motion
    lift = motion.lift(result.fluctuation[Z])
    tensors = np.vstack((result.flow.unloaded[None], result.flow.loaded[Z]))
    depths = np.r_[0.0, DEPTHS]
    arrays = {}
    peak = 0.0
    for i, depth in enumerate(depths):
        LOGGER.info("Step %d: tracing z flow at %.1f%% compression", i, 100 * depth)
        paths, wall = streamlines(result, i, lift=lift)
        arrays[f"paths_{i}"] = paths
        arrays[f"nodes_{i}"] = wall
        peak = max(peak, float(paths[:, :, 3].max()))
    intervals = 48
    np.savez(
        output,
        **arrays,
        cells=motion.solid.cells,
        intervals=intervals,
        frames=intervals * len(depths),
        fps=18,
        palette=palette,
        cap=peak,
        load=depths,
        metrics=tensors.diagonal(axis1=1, axis2=2),
        allow_pickle=False,
    )
