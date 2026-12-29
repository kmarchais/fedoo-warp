"""Optimize an implicit gyroid sheet and remesh every candidate with Meshers."""

import argparse
import logging
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import fedoo as fd
import meshers
import numpy as np

from examples import spatial_field
from examples.graded_gyroid import surface
from examples.nonlinear_adjoint import edges, scatter
from examples.resident_shape import PARAMETERS, response

LOGGER = logging.getLogger(__name__)
FACES = np.array(list(combinations(range(4), 3)))
MODES = 10
MIN_WIDTH = 0.4
MIN_SQUARED = 1.0e-12
MAX_CHANGE = 0.07


def modes(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, ...]:
    """Evaluate the grading and periodic perturbations."""
    a, b, c = 2 * np.pi * x, 2 * np.pi * y, 2 * np.pi * z
    return (
        2 * z - 1,
        np.cos(c),
        np.sin(c),
        np.cos(a),
        np.cos(b),
        np.sin(a),
        np.sin(b),
        np.cos(2 * c),
        np.sin(2 * c),
    )


def basis(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Include the uniform offset in the design matrix."""
    return np.stack((np.ones_like(z), *modes(x, y, z)), axis=-1)


def valid_width(design: np.ndarray) -> bool:
    """Bound the sheet width everywhere, including between grid points."""
    if design.ndim == spatial_field.DIMENSION:
        if design.shape != (len(design),) * 3 or len(design) < spatial_field.MIN_SIZE:
            msg = "Expected a cubic grid of controls"
            raise ValueError(msg)
        return bool(np.isfinite(design).all() and np.min(design) > -MIN_WIDTH)
    return bool(np.sum(abs(design)) < MIN_WIDTH)


@dataclass
class Sheet:
    """A design and its independently generated discretization."""

    design: np.ndarray
    mesh: fd.Mesh
    volume: float

    @classmethod
    def build(cls, n: int, design: np.ndarray) -> "Sheet":
        """Mesh a connected gyroid and measure its actual solid volume."""
        if not valid_width(design):
            msg = "Cannot guarantee a positive level-set width"
            raise ValueError(msg)

        def implicit(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            width = 0.8 - 0.4 * z
            if design.ndim == spatial_field.DIMENSION:
                return (
                    surface(x, y, z)
                    * width
                    / (width + spatial_field.interpolate(design, x, y, z))
                )
            local = width + float(design[0])
            for term, weight in zip(modes(x, y, z), design[1:], strict=True):
                local += term * float(weight)
            return surface(x, y, z) * width / local

        grid = meshers.generate(
            implicit,
            compile_expression=design.ndim == 1,
            bounds=(0, 1, 0, 1, 0, 1),
            cells=(n, n, n),
            band=(-1.0, 1.0),
            geometry_tolerance=0.02,
            expected_components=1,
        )
        mesh = fd.Mesh(grid.points, grid.tetrahedra, "tet4")
        volume = np.abs(np.linalg.det(edges(mesh.nodes, grid.tetrahedra))).sum() / 6
        return cls(design.copy(), mesh, float(volume))

    def direction(self, gradient: np.ndarray) -> np.ndarray:
        """Eliminate the uniform offset using the discrete volume derivative."""
        nodes = self.mesh.nodes
        cells = np.asarray(self.mesh.elements)
        shape = edges(nodes, cells)
        cofactor = (abs(np.linalg.det(shape)) / 6)[:, None, None] * np.linalg.inv(
            shape
        ).transpose(0, 2, 1)
        normal = scatter(cofactor, cells, len(nodes)).reshape(-1, 3)
        skin = boundary(nodes, cells)
        points = nodes[skin]
        velocity = motion(points, self.design)
        if self.design.ndim == spatial_field.DIMENSION:
            return spatial_field.direction(
                points,
                len(self.design),
                np.sum(velocity * gradient[skin], axis=1),
                np.sum(velocity * normal[skin], axis=1),
            )
        modes = basis(*points.T)
        force = modes.T @ np.sum(velocity * gradient[skin], axis=1)
        volume = modes.T @ np.sum(velocity * normal[skin], axis=1)
        if not volume[0] > 0:
            msg = "Expected positive volume sensitivity to uniform thickening"
            raise ValueError(msg)
        step = force - volume * (force[0] / volume[0])
        step[0] = -volume[1:] @ step[1:] / volume[0]
        if not np.isfinite(step).all() or np.linalg.norm(step) <= 0:
            msg = "No finite ascent direction"
            raise ValueError(msg)
        return step / np.max(abs(modes @ step))


def boundary(nodes: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Exclude box faces but keep the curves where the sheet intersects them."""
    faces, counts = np.unique(
        np.sort(cells[:, FACES].reshape(-1, 3)), axis=0, return_counts=True
    )
    skin = faces[counts == 1]
    points = nodes[skin]
    planar = np.any(
        np.all(np.isclose(points, 0.0), axis=1)
        | np.all(np.isclose(points, 1.0), axis=1),
        axis=1,
    )
    return np.unique(skin[~planar])


def motion(points: np.ndarray, design: np.ndarray) -> np.ndarray:
    """Implicit normal velocity per unit increase in the level-set width."""

    def distance(coords: np.ndarray) -> np.ndarray:
        x, y, z = coords.T
        offset = (
            spatial_field.interpolate(design, x, y, z)
            if design.ndim == spatial_field.DIMENSION
            else basis(x, y, z) @ design
        )
        return (abs(surface(x, y, z)) - 1) * (0.8 - 0.4 * z) - offset

    delta = 1.0e-6
    normal = np.column_stack([
        (distance(points + h) - distance(points - h)) / (2 * delta)
        for h in delta * np.eye(3)
    ])
    normal[np.isclose(points, 0.0) | np.isclose(points, 1.0)] = 0.0
    squared = np.sum(normal**2, axis=1, keepdims=True)
    return np.divide(
        normal, squared, out=np.zeros_like(normal), where=squared > MIN_SQUARED
    )


def fit(n: int, design: np.ndarray, budget: float) -> Sheet | None:
    """Correct the uniform offset using measured volumes after remeshing."""
    candidate = design.copy()
    best = None
    slope = 0.7
    for _ in range(7):
        if not valid_width(candidate):
            break
        trial = Sheet.build(n, candidate)
        error = trial.volume - budget
        if error <= 0 and (best is None or trial.volume > best.volume):
            best = trial
            if abs(error) < 1.0e-4 * budget:
                break
        correction = (error + 2.0e-5 * budget) / slope
        if candidate.ndim == 1:
            candidate[0] -= correction
        else:
            candidate -= correction
    return best


def optimize(
    n: int, iterations: int, law: str, *, controls: int | None = None
) -> Sheet:
    """Accept only measured force gains within the initial material budget."""
    current = Sheet.build(n, np.zeros(MODES if controls is None else (controls,) * 3))
    budget = current.volume
    value, gradient = response(current.mesh, law)
    LOGGER.info(
        "Initial %d Tet4 %.9g N volume %.9g",
        len(np.asarray(current.mesh.elements)),
        value,
        budget,
    )
    for _ in range(iterations):
        step = current.direction(gradient)
        for power in range(5):
            trial = fit(n, current.design + MAX_CHANGE * 0.5**power * step, budget)
            if trial is None:
                continue
            force, change = response(trial.mesh, law)
            if force > value:
                current, value, gradient = trial, force, change
                LOGGER.info(
                    "%d Tet4 %.9g N volume %.9g",
                    len(np.asarray(current.mesh.elements)),
                    value,
                    current.volume,
                )
                break
        else:
            break
    return current


def verify(n: int, design: np.ndarray, law: str) -> None:
    """Compare the transferred geometry and a budget-corrected copy on a new grid."""
    original = Sheet.build(n, np.zeros(MODES))
    transferred = Sheet.build(n, design)
    corrected = fit(n, design, original.volume)
    if corrected is None:
        msg = "No feasible volume correction on the verification grid"
        raise RuntimeError(msg)
    for label, sheet in (
        ("original", original),
        ("transferred", transferred),
        ("corrected", corrected),
    ):
        force, _ = response(sheet.mesh, law, gradient=False)
        LOGGER.info(
            "%s: %d Tet4 %.9g N volume %.9g mean control or offset %.9g",
            label,
            len(np.asarray(sheet.mesh.elements)),
            force,
            sheet.volume,
            sheet.design[0] if design.ndim == 1 else np.mean(sheet.design),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--law", choices=tuple(PARAMETERS), default="EPICP")
    parser.add_argument("--verify-cells", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--controls", type=int, help="Spatial controls per axis")
    args = parser.parse_args()
    fd.ModelingSpace("3D")
    result = optimize(args.cells, args.iterations, args.law, controls=args.controls)
    LOGGER.info(
        "%d controls, range %.6g to %.6g",
        result.design.size,
        result.design.min(),
        result.design.max(),
    )
    if args.output is not None:
        np.save(args.output, result.design)
    if args.verify_cells is not None:
        verify(args.verify_cells, result.design, args.law)
