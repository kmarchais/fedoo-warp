"""Three-axis, volume-constrained shape ascent with a resident nonlinear adjoint."""

import argparse
import logging
from pathlib import Path
from typing import Protocol

import fedoo as fd
import meshers
import numpy as np

from examples.graded_gyroid import surface
from examples.gyroid_shape import DEPTHS, MIN_RATIO, STRENGTH
from examples.nonlinear_adjoint import edges, scatter
from examples.resident_adjoint import solve

LOGGER = logging.getLogger(__name__)
PARAMETERS = {"EPICP": STRENGTH, "EPCHA": STRENGTH, "NEOHC": 27000.0}
WEIGHTS = np.array([0.0, 0.0, 1.0])
DISTORTION = 0.15
MAX_DISTORTION = 0.2
VOLUME_TOLERANCE = 1.0e-14


def modes(nodes: np.ndarray, order: int) -> np.ndarray:
    """Tensor-product sine fields vanish on the six exterior faces."""
    harmonics = np.sin(np.pi * nodes[:, :, None] * np.arange(1, order + 1))
    fixed = (np.isclose(nodes, 0.0) | np.isclose(nodes, 1.0)).any(axis=1)
    basis = np.einsum("ni,nj,nk->nijk", *harmonics.transpose(1, 0, 2)).reshape(
        len(nodes), -1
    )
    if order < 1 or basis.shape[1] > np.count_nonzero(~fixed):
        msg = "Choose a positive order with fewer modes than interior nodes"
        raise ValueError(msg)
    vectors = np.zeros_like(basis)
    vectors[~fixed] = np.linalg.qr(basis[~fixed], mode="reduced")[0]
    return vectors


class Direction:
    """Project onto the volume tangent plane, then correct the nonlinear drift."""

    def __init__(self, mesh: fd.Mesh, gradient: np.ndarray, order: int) -> None:
        self.nodes = mesh.nodes
        self.cells = np.asarray(mesh.elements)
        shape = edges(self.nodes, self.cells)
        self.inverse = np.linalg.inv(shape)
        self.volumes = np.abs(np.linalg.det(shape)) / 6
        cofactor = self.volumes[:, None, None] * self.inverse.transpose(0, 2, 1)
        normal = scatter(cofactor, self.cells, len(self.nodes)).reshape(-1, 3)
        basis = modes(self.nodes, order)
        restricted = basis.T @ normal
        steepest = basis.T @ gradient
        magnitude = np.sum(restricted**2)
        if magnitude <= np.finfo(float).eps * np.sum(normal**2):
            msg = "No volume-changing direction in the selected basis"
            raise ValueError(msg)
        self.correction = basis @ restricted / magnitude
        motion = basis @ steepest - self.correction * np.sum(steepest * restricted)
        distortion = edges(motion, self.cells) @ self.inverse
        scale = np.linalg.norm(distortion, axis=(1, 2)).max()
        if not np.isfinite(scale) or scale <= 0:
            msg = "No feasible ascent direction"
            raise ValueError(msg)
        self.motion = motion / scale
        self.slope = float(np.sum(self.motion * gradient))

    def trial(self, step: float) -> fd.Mesh:
        """Newton correction along the projected volume normal."""
        nodes = self.nodes + step * self.motion
        correction = edges(self.correction, self.cells)
        for _ in range(8):
            shape = edges(nodes, self.cells)
            volume = np.abs(np.linalg.det(shape)) / 6
            mismatch = (volume - self.volumes).sum()
            if abs(mismatch) < VOLUME_TOLERANCE:
                return fd.Mesh(nodes, self.cells, "tet4")
            rate = np.einsum("nij,nji->n", np.linalg.inv(shape), correction)
            nodes -= self.correction * (mismatch / (volume @ rate))
        msg = "Volume correction failed"
        raise RuntimeError(msg)


def response(
    mesh: fd.Mesh, law: str = "EPICP", *, gradient: bool = True
) -> tuple[float, np.ndarray]:
    """Return the reaction after all three increments, with FP64 adjoint solves."""
    reactions, _, derivative = solve(
        mesh,
        DEPTHS,
        PARAMETERS[law],
        WEIGHTS if gradient else None,
        law=law,
        mixed=True,
    )
    return float(reactions[-1]), derivative


class Evaluation(Protocol):
    """Reaction and optional gradient on the selected discretization."""

    def __call__(
        self, mesh: fd.Mesh, law: str, *, gradient: bool = True
    ) -> tuple[float, np.ndarray]:
        """Evaluate the current trial geometry."""
        ...


def check(
    direction: Direction, law: str = "EPICP", *, evaluate: Evaluation = response
) -> None:
    """Perturb the complete constrained shape path on both sides."""
    delta = 1.0e-4
    plus, _ = evaluate(direction.trial(delta), law, gradient=False)
    minus, _ = evaluate(direction.trial(-delta), law, gradient=False)
    slope = (plus - minus) / (2 * delta)
    LOGGER.info("Adjoint %.9g, finite difference %.9g", direction.slope, slope)
    np.testing.assert_allclose(slope, direction.slope, rtol=1.0e-4)


def improve(
    direction: Direction,
    original: np.ndarray,
    force: float,
    law: str = "EPICP",
    *,
    evaluate: Evaluation = response,
) -> tuple[fd.Mesh, float, np.ndarray]:
    """Reject inverted, excessively distorted and non-improving steps."""
    for power in range(10):
        trial = direction.trial(DISTORTION * 0.5**power)
        shape = edges(trial.nodes, direction.cells)
        ratio = np.linalg.det(shape) / original
        change = shape @ direction.inverse - np.eye(3)
        if (
            ratio.min() < MIN_RATIO
            or np.linalg.norm(change, axis=(1, 2)).max() > MAX_DISTORTION
        ):
            continue
        value, gradient = evaluate(trial, law)
        if value > force:
            return trial, value, gradient
    msg = "No improving feasible step"
    raise RuntimeError(msg)


def optimize(  # ruff: ignore[too-many-parameters] - Optional history keeps existing calls and VTU output intact.
    n: int,
    order: int,
    iterations: int,
    output: Path | None = None,
    *,
    law: str = "EPICP",
    history: list[tuple[np.ndarray, float]] | None = None,
) -> fd.Mesh:
    """Optimize one graded cell at constant volume and fixed exterior planes.

    If requested, save the unloaded nodes and final reaction of the initial
    mesh and every accepted design. Rejected line search trials are excluded.
    """
    fd.ModelingSpace("3D")
    grid = meshers.generate(
        surface,
        bounds=(0, 1, 0, 1, 0, 1),
        cells=(n, n, n),
        band=(-1.0, 1.0),
        geometry_tolerance=0.02,
        expected_components=1,
    )
    cells = grid.tetrahedra
    mesh = fd.Mesh(grid.points, cells, "tet4")
    original = np.linalg.det(edges(mesh.nodes, cells))
    force, gradient = response(mesh, law)
    LOGGER.info("%d Tet4, %d modes, initial %.9g N", len(cells), 3 * order**3, force)
    if history is not None:
        history.append((mesh.nodes.copy(), force))
    for index in range(iterations):
        direction = Direction(mesh, gradient, order)
        if index == 0:
            check(direction, law)
        mesh, force, gradient = improve(direction, original, force, law)
        current = np.linalg.det(edges(mesh.nodes, cells))
        np.testing.assert_allclose(
            abs(current).sum(), abs(original).sum(), rtol=1.0e-12, atol=0.0
        )
        if history is not None:
            history.append((mesh.nodes.copy(), force))
        LOGGER.info(
            "Update %d, %.9g N, min ratio %.6g",
            index + 1,
            force,
            min(current / original),
        )
    if output is not None:
        result = mesh.to_pyvista()
        result.point_data["shape_change_mm"] = mesh.nodes - grid.points
        result.point_data["reaction_gradient_N_per_mm"] = gradient
        result.cell_data["volume_ratio"] = (
            np.linalg.det(edges(mesh.nodes, cells)) / original
        )
        result.save(output)
    return mesh


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--law", choices=tuple(PARAMETERS), default="EPICP")
    args = parser.parse_args()
    optimize(args.cells, args.order, args.iterations, args.output, law=args.law)
