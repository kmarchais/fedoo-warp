"""Maximize the axial stiffness of a two-region gyroid at fixed mass."""

import logging

import fedoo as fd
import meshers
import numpy as np
from scipy.optimize import minimize

from examples.inverse_cube import Compression, stiffness


def surface(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """One gyroid period with a thicker base."""
    a, b, c = 2 * np.pi * x, 2 * np.pi * y, 2 * np.pi * (z + 0.25)
    return (np.sin(a) * np.cos(b) + np.sin(b) * np.cos(c) + np.sin(c) * np.cos(a)) / (
        0.8 - 0.4 * z
    )


def mesh_sheet(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes and Tet4 connectivity for the graded unit cell."""
    grid = meshers.generate(
        surface,
        bounds=(0, 1, 0, 1, 0, 1),
        cells=(subdivisions,) * 3,
        band=(-1.0, 1.0),
        geometry_tolerance=0.02,
        expected_components=1,
    )
    return grid.points, grid.tetrahedra


class Gyroid:
    """Vary the relative densities of two layers on one fixed Tet4 mesh."""

    def __init__(self) -> None:
        fd.ModelingSpace("3D")
        nodes, cells = mesh_sheet(10)
        vertices = nodes[cells]
        midplane = 0.5
        lower = vertices[:, :, 2].mean(axis=1) < midplane
        self.nodes, self.cells, self.lower = nodes, cells, lower
        volume = np.abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])) / 6
        self.fractions = (
            np.array([volume[lower].sum(), volume[~lower].sum()]) / volume.sum()
        )
        self.direction = np.array([self.fractions[1], -self.fractions[0]])
        parts = [
            stiffness(fd.Mesh(nodes, cells[mask], "tet4"), 0.3)
            for mask in (lower, ~lower)
        ]
        self.problem = Compression(nodes, parts)
        self.count = len(cells)

    def evaluate(self, contrast: float) -> tuple[float, float]:
        """Use cubic SIMP interpolation of modulus, with mean density 0.65."""
        density = 0.65 + contrast * self.direction
        np.testing.assert_allclose(
            density @ self.fractions, 0.65, atol=1.0e-14, rtol=0.0
        )
        value, gradient = self.problem.response(70000.0 * density**3)
        return value, float(gradient @ (210000.0 * density**2 * self.direction))


def optimize() -> tuple[float, float, float]:
    """Verify the sensitivity against two complete solves before optimizing."""
    model = Gyroid()
    initial, gradient = model.evaluate(0.0)
    delta = 1.0e-4
    difference = (model.evaluate(delta)[0] - model.evaluate(-delta)[0]) / (2 * delta)
    np.testing.assert_allclose(gradient, difference, rtol=1.0e-5)

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        value, slope = model.evaluate(x[0])
        return -value / initial, np.array([-slope / initial])

    result = minimize(
        objective, np.zeros(1), jac=True, bounds=[(-0.35, 0.35)], tol=1.0e-9
    )
    if not result.success or result.fun >= -1.0:
        raise RuntimeError(result.message)
    logging.getLogger(__name__).info(
        "%d Tet4, densities %s", model.count, 0.65 + result.x * model.direction
    )
    return initial, -initial * float(result.fun), float(result.x[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info("K %.5f -> %.5f N/mm, contrast %.5f", *optimize())
