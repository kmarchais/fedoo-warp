"""Optimize physical gyroid coordinates for the final nonlinear reaction."""

import argparse
import logging
from pathlib import Path

import fedoo as fd
import meshers
import numpy as np

from examples.graded_gyroid import surface
from examples.nonlinear_adjoint import Solid, edges, scatter

LOGGER = logging.getLogger(__name__)
DEPTHS = np.array([0.002, 0.004, 0.006])
STRENGTH = 200.0
MIN_RATIO = 0.6


def basis_vectors(nodes: np.ndarray) -> np.ndarray:
    """Vanish on all six exterior planes."""
    x, y, z = nodes.T
    envelope = x * (1.0 - x) * y * (1.0 - y) * z * (1.0 - z)
    basis = envelope[:, None] * np.column_stack([
        np.ones_like(x),
        x,
        y,
        z,
        x * z,
        y * z,
        x * y,
        z * z,
    ])
    modes, _ = np.linalg.qr(basis)
    return modes


def design_direction(mesh: fd.Mesh, derivative: np.ndarray) -> np.ndarray:
    """Project the reaction gradient onto smooth, volume-neutral x motions."""
    modes = basis_vectors(mesh.nodes)
    cells = np.asarray(mesh.elements)
    shape = edges(mesh.nodes, cells)
    inverse = np.linalg.inv(shape)
    cofactor = (np.abs(np.linalg.det(shape)) / 6)[:, None, None] * inverse.transpose(
        0, 2, 1
    )
    volume_gradient = scatter(cofactor, cells, len(mesh.nodes))[::3]
    normal = modes.T @ volume_gradient
    steepest = modes.T @ derivative[:, 0]
    # Only one coordinate changes. Each determinant is affine in the step.
    projected = steepest - normal * (normal @ steepest) / (normal @ normal)
    motion = np.zeros_like(mesh.nodes)
    motion[:, 0] = modes @ projected
    distortion = edges(motion, cells) @ inverse
    return motion / np.linalg.norm(distortion, axis=(1, 2)).max()


def evaluate(mesh: fd.Mesh, *, differentiate: bool) -> tuple[float, np.ndarray]:
    """Solve every increment from virgin material after each shape change."""
    model = Solid(mesh)
    steps = model.path(DEPTHS, STRENGTH)
    force = float(model.load @ steps[-1].force)
    if not differentiate:
        return force, np.zeros_like(mesh.nodes)
    if not np.any(steps[-1].state[1] > 0):
        msg = "Expected plastic flow on the gyroid"
        raise RuntimeError(msg)
    weights = np.zeros_like(DEPTHS)
    weights[-1] = 1.0
    _, gradient = model.backward(steps, STRENGTH, weights)
    LOGGER.info(
        "Reaction %.8f N, plastic elements %d",
        force,
        np.count_nonzero(steps[-1].state[1]),
    )
    return force, gradient


def check_shape(mesh: fd.Mesh, motion: np.ndarray, slope: float) -> None:
    """Compare with independent paths on two perturbed meshes."""
    cells = np.asarray(mesh.elements)
    delta = 1.0e-4
    plus, _ = evaluate(
        fd.Mesh(mesh.nodes + delta * motion, cells, "tet4"), differentiate=False
    )
    minus, _ = evaluate(
        fd.Mesh(mesh.nodes - delta * motion, cells, "tet4"), differentiate=False
    )
    difference = (plus - minus) / (2 * delta)
    LOGGER.info("Shape adjoint %.8f, centered %.8f", slope, difference)
    np.testing.assert_allclose(slope, difference, rtol=1.0e-4)


def optimize(output: Path | None = None) -> fd.Mesh:
    """Check a shape derivative, then take three safeguarded ascent steps."""
    fd.ModelingSpace("3D")
    grid = meshers.generate(
        surface,
        bounds=(0, 1, 0, 1, 0, 1),
        cells=(10, 10, 10),
        band=(-1.0, 1.0),
        geometry_tolerance=0.02,
        expected_components=1,
    )
    mesh = fd.Mesh(grid.points, grid.tetrahedra, "tet4")
    cells = np.asarray(mesh.elements)
    original = np.linalg.det(edges(mesh.nodes, cells))
    force, gradient = evaluate(mesh, differentiate=True)
    initial = force
    for iteration in range(3):
        motion = design_direction(mesh, gradient)
        slope = float(np.sum(gradient * motion))
        if iteration == 0:
            check_shape(mesh, motion, slope)
        for step in (0.15, 0.075, 0.0375, 0.01875):
            trial = fd.Mesh(mesh.nodes + step * motion, cells, "tet4")
            determinants = np.linalg.det(edges(trial.nodes, cells))
            np.testing.assert_allclose(
                np.abs(determinants).sum(),
                np.abs(original).sum(),
                rtol=1.0e-12,
                atol=0.0,
            )
            if np.min(determinants / original) < MIN_RATIO:
                continue
            value, updated = evaluate(trial, differentiate=True)
            if value > force:
                mesh, force, gradient = trial, value, updated
                break
        else:
            msg = "No feasible improving step"
            raise RuntimeError(msg)
    LOGGER.info(
        "Reaction gain %.3f%%, min volume ratio %.6f, max motion %.6f mm",
        100 * (force / initial - 1),
        np.min(determinants / original),
        np.abs(mesh.nodes - grid.points).max(),
    )
    if output is not None:
        grid_out = mesh.to_pyvista()
        grid_out.point_data["shape_change_mm"] = mesh.nodes - grid.points
        grid_out.point_data["reaction_gradient_N_per_mm"] = gradient
        grid_out.cell_data["volume_ratio"] = determinants / original
        grid_out.save(output)
    return mesh


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Optional VTU with shape changes and sensitivities"
    )
    optimize(parser.parse_args().output)
