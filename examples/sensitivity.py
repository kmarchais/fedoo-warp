"""Use the periodic C33 derivative to propose 3D changes for a plastic cell."""

import logging
from collections.abc import Iterator

import fedoo as fd
import numpy as np
from scipy.ndimage import gaussian_filter

from examples.nonlinear_adjoint import BULK, SHEAR
from examples.nucleation import DIAMETER, Cell, baseline, describe, fit, screen, solve
from examples.periodic_topology import euler, raster, sample, transfer
from fedoo_warp.periodic import periodic_axial_sensitivity

LOGGER = logging.getLogger(__name__)
FILLER = 0.001


def material_grid(
    field: np.ndarray, count: int
) -> tuple[fd.Mesh, np.ndarray, np.ndarray]:
    """Sample the two phases at periodic voxel centers in Fedoo element order."""
    side = count + 1
    mesh = fd.mesh.box_mesh(nx=side, ny=side, nz=side, elm_type="hex8")
    centers = mesh.nodes[np.asarray(mesh.elements)].mean(axis=1)
    scale = np.where(sample(field, centers) < 0, 1.0, FILLER)
    return mesh, centers, scale


def phase_changes(mesh: fd.Mesh, scale: np.ndarray) -> Iterator[tuple[float, float]]:
    """Flip one voxel at a time and re-equilibrate the entire periodic cell.

    Yields:
        Predicted and measured signed changes in C33 (MPa) in element order.
        This expensive discrete topological sensitivity is for small grids.

    """
    moduli = np.array([BULK, SHEAR])
    material = scale[:, None] * moduli
    reference, gradient = periodic_axial_sensitivity(mesh, material)
    for index, value in enumerate(scale):
        replacement = FILLER if value > FILLER else 1.0
        trial = material.copy()
        trial[index] = replacement * moduli
        modulus, _ = periodic_axial_sensitivity(mesh, trial)
        yield (
            float(gradient[index] * (replacement - value) / value),
            modulus - reference,
        )


def sensitivity(field: np.ndarray) -> np.ndarray:
    """Differentiate axial stiffness with respect to local material fraction.

    Use a full periodic Hex8 grid with 0.1% stiffness in the void. This is
    a relaxed material derivative, valid for infinitesimal density changes.
    """
    size = len(field)
    mesh, centers, scale = material_grid(field, 2 * size)
    material = scale[:, None] * np.array([BULK, SHEAR])
    modulus, derivative = periodic_axial_sensitivity(mesh, material)
    np.testing.assert_allclose(derivative.sum(), modulus, rtol=1e-8)
    weights = transfer(centers, size)
    return (weights.T @ ((1 - FILLER) * derivative / scale)).reshape(field.shape)


def update(field: np.ndarray, scores: np.ndarray, step: float) -> np.ndarray:
    """Grow high-value regions and erode low-value regions across periodic faces."""
    filtered = gaussian_filter(scores, 0.65, mode="wrap")
    contrast = np.log(np.maximum(filtered, np.finfo(float).tiny))
    return field - step * (contrast - np.median(contrast)) / max(
        float(contrast.std()), np.finfo(float).eps
    )


def optimize(current: Cell, n: int) -> Cell:
    """Accept only a screened topology change that improves the plastic response."""
    field = current.sheet.design
    scores = sensitivity(field)
    original = screen(current.sheet)
    for step in (0.3, 0.5, 0.8, 1.2):
        proposal = update(field, scores, step)
        grid = raster(proposal, 64)
        if euler(grid < np.quantile(grid, current.sheet.volume)) == original:
            continue
        sheet = fit(proposal, n, current.sheet.volume, DIAMETER)
        if sheet is None:
            continue
        try:
            characteristic = screen(sheet)
        except ValueError:
            continue
        if characteristic != original:
            trial = solve(sheet)
            LOGGER.info(
                "Step %g, Euler %d, stress %g MPa",
                step,
                characteristic,
                trial.objective,
            )
            if trial.objective > current.objective:
                return trial
    return current


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fd.ModelingSpace("3D")
    start = baseline(16)
    describe(start)
    describe(optimize(start, 16))
