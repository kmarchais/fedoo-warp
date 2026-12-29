"""Discrete shape derivatives of moving-pore MINI Stokes permeability."""

from dataclasses import dataclass
from functools import singledispatch

import numpy as np

from examples.pore_fem import AXES, Elements, Harmonic, Pores
from examples.pore_motion import Motion


def _scatter(
    fluid: Pores, element: Elements, density: np.ndarray, gradient_bar: np.ndarray
) -> np.ndarray:
    """Differentiate the determinant and inverse element map."""
    tensor = (
        density[:, None, None] * np.eye(3)
        - element.gradients.transpose(0, 2, 1) @ gradient_bar
    )
    local = element.volume[:, None, None] * (
        element.gradients @ tensor.transpose(0, 2, 1)
    )
    result = np.zeros_like(fluid.grid.nodes)
    np.add.at(result, fluid.grid.cells, local)
    return result


def nodal_fields(fluid: Pores, coeff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Restore zero wall velocities and pressure gauges in periodic node order."""
    count = int(fluid.free.sum()) * 3
    velocity = np.zeros((fluid.count, 3))
    pressure = np.zeros(fluid.count)
    velocity[fluid.free] = coeff[:count].reshape(3, -1).T
    pressure[fluid.pressure] = coeff[count:]
    return velocity, pressure


def hydraulic_gradient(
    fluid: Pores, nodes: np.ndarray, volume: float, solution: np.ndarray, axis: int
) -> np.ndarray:
    r"""Differentiate K_ii with respect to pore nodes at fixed cell size.

    At the stationary solution differentiate only the explicit coordinate
    dependence of the condensed energy density

    .. math::
        2\bar v\cdot(f-\nabla p)-|\nabla v|^2+\tau |f-\nabla p|^2.

    Here v is the linear velocity, the bar denotes its element average,
    and the last term includes the eliminated velocity bubbles.
    """
    if axis not in AXES or not np.isfinite(volume) or volume <= 0:
        msg = "Expected a Cartesian direction and positive cell volume"
        raise ValueError(msg)
    if nodes.shape != fluid.grid.nodes.shape:
        msg = "Expected one position per pore node"
        raise ValueError(msg)
    velocity, pressure = nodal_fields(fluid, solution[:, axis])
    return stokes_gradient(fluid, nodes, velocity, pressure, axis) / volume


@singledispatch
def stokes_gradient(
    fluid: Pores,
    nodes: np.ndarray,
    velocity: np.ndarray,
    pressure: np.ndarray,
    axis: int,
) -> np.ndarray:
    """Differentiate the stationary MINI energy before cell normalization."""
    element = fluid.elements(nodes)
    grad = element.gradients
    local, potential = velocity[fluid.cells], pressure[fluid.cells]
    mean = local.mean(axis=1)
    jacobian = local.transpose(0, 2, 1) @ grad
    force = np.eye(3)[axis] - np.einsum("ni,nij->nj", potential, grad)
    gram = np.sum(grad**2, axis=(1, 2))
    tau = (3 / 140) / gram
    bubble = tau * np.sum(force**2, axis=1)
    energy = (
        2 * np.sum(mean * force, axis=1) - np.sum(jacobian**2, axis=(1, 2)) + bubble
    )
    gradient_bar = -2 * (
        local @ jacobian
        + potential[:, :, None] * (mean + tau[:, None] * force)[:, None, :]
        + (bubble / gram)[:, None, None] * grad
    )
    return _scatter(fluid, element, energy, gradient_bar)


def _extension(
    motion: Motion, lifted: np.ndarray, seed: np.ndarray, system: Harmonic
) -> tuple[np.ndarray, np.ndarray]:
    """Reverse the reference harmonic extension with a zero-wall adjoint."""
    fluid = motion.fluid
    rhs = np.zeros((fluid.count, 3))
    np.add.at(rhs, fluid.ids, seed)
    adjoint = np.zeros_like(rhs)
    free = fluid.free
    adjoint[free] = system.interior.solve(rhs[free], trans="T")
    wall = (rhs - system.matrix.T @ adjoint)[~free]
    return wall, extension_gradient(fluid, system.elements, lifted, adjoint)


@singledispatch
def extension_gradient(
    fluid: Pores, element: Elements, lifted: np.ndarray, adjoint: np.ndarray
) -> np.ndarray:
    """Differentiate the harmonic bilinear form at fixed primal and dual fields."""
    local = lifted[fluid.grid.cells]
    dual = adjoint[fluid.cells]
    grad = local.transpose(0, 2, 1) @ element.gradients
    adj = dual.transpose(0, 2, 1) @ element.gradients
    density = -np.sum(grad * adj, axis=(1, 2))
    return _scatter(fluid, element, density, -(local @ adj + dual @ grad))


def _face_derivative(
    xyz: np.ndarray,
    values: np.ndarray,
    force: np.ndarray,
    weights: np.ndarray,
    residual: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate the normal equations restricted to a face or edge."""
    basis = xyz[:, 1:] - xyz[:, :1]
    rhs = (values[:, 1:] - values[:, :1]) @ force[:, :, None]
    dual = np.linalg.solve(basis @ basis.transpose(0, 2, 1), rhs)[:, :, 0]
    tangent = np.einsum("ni,nij->nj", dual, basis)
    coeff = np.column_stack((-dual.sum(axis=1), dual))
    face = (
        -weights[:, :, None] * tangent[:, None, :]
        - coeff[:, :, None] * residual[:, None, :]
    )
    return tangent, face


def _projection(
    motion: Motion, fluctuation: np.ndarray, wall: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pull back closest-point weights on the current active face, edge or vertex."""
    targets = motion.targets
    indices = motion.trace.indices.reshape(-1, 3)
    weights = motion.trace.data.reshape(-1, 3)
    offsets = motion.solid.nodes[indices] - motion.fluid.grid.nodes[targets, None, :]
    offsets -= np.rint(offsets.mean(axis=1))[:, None, :]
    residual = np.einsum("ni,nij->nj", weights, offsets)
    solid_bar = np.zeros_like(motion.solid.nodes)
    pore_bar = np.zeros_like(motion.fluid.grid.nodes)
    # A vertex has constant interpolation weight. Solve the normal equations
    # only along the one or two active edges for the other projections.
    # A zero weight need not be a binding constraint. At a shared edge
    # of coplanar faces the closest point can slide across the edge.
    # Keep directions with zero first variation of squared distance.
    reduced = np.einsum("nij,nj->ni", offsets - residual[:, None], residual)
    roundoff = np.finfo(float).eps * np.max(np.sum(offsets**2, axis=2), axis=1)
    active = (weights > 0) | (reduced <= 32 * roundoff[:, None])
    for width in (2, 3):
        use = active.sum(axis=1) == width
        if not np.any(use):
            continue
        ids = indices[use][active[use]].reshape(-1, width)
        bary = weights[use][active[use]].reshape(-1, width)
        pore_bar[targets[use]], face = _face_derivative(
            motion.solid.nodes[ids], fluctuation[ids], wall[use], bary, residual[use]
        )
        np.add.at(solid_bar, ids, face)
    return solid_bar, pore_bar


@dataclass
class Pullback:
    """Seeds on solid coordinates, pore coordinates and the solid fluctuation."""

    solid: np.ndarray
    pore: np.ndarray
    fluctuation: np.ndarray


def motion_gradient(  # ruff: ignore[too-many-parameters] - The optional factorization is shared across adjoint solves.
    motion: Motion,
    fluctuation: np.ndarray,
    lifted: np.ndarray,
    scale: np.ndarray,
    seed: np.ndarray,
    *,
    system: Harmonic | None = None,
) -> Pullback:
    """Pull the moved pore coordinates back to both reference meshes."""
    wall, extension = _extension(
        motion, lifted, seed, system or motion.fluid.harmonic()
    )
    solid, pore = _projection(motion, fluctuation, wall)
    return Pullback(solid, pore + extension + seed * scale, motion.trace.T @ wall)
