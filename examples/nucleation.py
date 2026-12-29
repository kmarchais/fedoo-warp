"""Nucleate periodic bridges and bores from the strain field of a J2 unit cell."""

import argparse
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Literal

import fedoo as fd
import numpy as np
from scipy.ndimage import gaussian_filter

from examples.gyroid_shape import DEPTHS, STRENGTH
from examples.level_set import Sheet
from examples.nonlinear_adjoint import BULK, HARDENING, POISSON, SHEAR, YOUNG, edges
from examples.periodic_topology import (
    euler,
    fit,
    initial,
    mesh_euler,
    phase_samples,
    raster,
    wall_fits,
)
from fedoo_warp.periodic import (
    periodic_effective_stiffness,
    periodic_mapping,
    periodic_rve_solve,
)

LOGGER = logging.getLogger(__name__)
DIAMETER = 0.06
PROPERTIES = np.array([YOUNG, POISSON, 0.0, STRENGTH, HARDENING, 1.0])
GRID_MIN_NODES = 4096


def grid_for(mesh: fd.Mesh) -> Literal["auxiliary", False]:
    """Keep local preconditioning for small cells."""
    return "auxiliary" if mesh.n_nodes >= GRID_MIN_NODES else False


def stiffness(mesh: fd.Mesh) -> np.ndarray:
    """Return all six engineering-strain columns, in MPa."""
    matrix = periodic_effective_stiffness(
        mesh, np.tile([BULK, SHEAR], (mesh.n_elements, 1)), multigrid=grid_for(mesh)
    )
    np.testing.assert_allclose(matrix, matrix.T, atol=1.0e-5, rtol=1.0e-8)
    np.linalg.cholesky(matrix)
    return matrix


@dataclass
class Cell:
    """Hold the homogenized history and the local periodic displacement fluctuation."""

    sheet: Sheet
    stress: np.ndarray
    fluctuation: np.ndarray

    @property
    def objective(self) -> float:
        """The magnitude of the final compressive stress in MPa."""
        return -float(self.stress[-1, 2])

    def scores(self) -> np.ndarray:
        """Rank potential axial load paths by volume-weighted squared local strain."""
        mesh = self.sheet.mesh
        cells = np.asarray(mesh.elements)
        coordinates = edges(mesh.nodes, cells)
        mapped, _ = periodic_mapping(mesh)
        gradient = edges(self.fluctuation, mapped) @ np.linalg.inv(coordinates)
        gradient[:, 2, 2] -= DEPTHS[-1]
        strain = 0.5 * (gradient + gradient.transpose(0, 2, 1))
        volume = abs(np.linalg.det(coordinates)) / 6
        size = len(self.sheet.design)
        centers = mesh.nodes[cells].mean(axis=1)[:, :2]
        indices = np.rint(centers * size).astype(int) % size
        bins = np.zeros((size, size))
        np.add.at(bins, tuple(indices.T), volume * np.sum(strain**2, axis=(1, 2)))
        return gaussian_filter(bins, 1.0, mode="wrap")


def solve(sheet: Sheet) -> Cell:
    """Prescribe mean axial strain with all other macro strains zero."""
    history = np.zeros((len(DEPTHS), 3, 3))
    history[:, 2, 2] = -DEPTHS
    result = periodic_rve_solve(
        sheet.mesh,
        "EPICP",
        PROPERTIES,
        np.zeros(sheet.mesh.n_elements, dtype=np.int32),
        history,
        multigrid=grid_for(sheet.mesh),
    )
    return Cell(sheet, result["macro_stress"], result["fluctuation"].T)


def proposals(
    field: np.ndarray, scores: np.ndarray, *, bore: bool
) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
    """Search the periodic grid for a new connection or a through-hole.

    Yields:
        The grid location and modified coefficient field.

    """
    size = len(field)
    x, y = np.indices(scores.shape) / size
    occupied = raster(field, size) < 0
    # Prefer gaps near strained material and cuts in low-strain material.
    fraction = occupied.mean(axis=2)
    rank = (
        fraction / (scores + np.finfo(float).eps) if bore else scores * (1 - fraction)
    )
    original = euler(raster(field, 48) < 0)
    for index in np.argsort(-rank.ravel(), kind="stable"):
        i, j = divmod(int(index), size)
        dx = x - i / size
        dy = y - j / size
        distance = (dx - np.round(dx)) ** 2 + (dy - np.round(dy)) ** 2
        cylinder = 30 * (distance[:, :, None] - 0.105**2)
        trial = np.maximum(field, -cylinder) if bore else np.minimum(field, cylinder)
        values = raster(trial, 48)
        if euler(values < np.quantile(values, 0.39)) != original:
            yield (i, j), trial


def screen(sheet: Sheet) -> int:
    """Cross-check the topology and rolling-ball screen on a second grid."""
    mask = phase_samples(sheet.design, 128) < 0
    characteristic = mesh_euler(sheet.mesh)
    if characteristic != euler(mask) or not wall_fits(mask, DIAMETER):
        msg = "Inconsistent mesh topology or wall screen"
        raise ValueError(msg)
    return characteristic


def search(current: Cell, n: int, *, bore: bool) -> Cell:
    """Evaluate the first feasible topology change and keep only measured gains."""
    scores = current.scores()
    original = screen(current.sheet)
    for center, field in islice(proposals(current.sheet.design, scores, bore=bore), 3):
        LOGGER.info("Trying bore=%s at grid point %s", bore, center)
        candidate = fit(field, n, current.sheet.volume, DIAMETER)
        if candidate is None:
            continue
        try:
            characteristic = screen(candidate)
        except ValueError:
            continue
        if characteristic == original:
            continue
        trial = solve(candidate)
        LOGGER.info(
            "Euler %d, %.9g MPa, volume %.9g",
            characteristic,
            trial.objective,
            candidate.volume,
        )
        return trial if trial.objective > current.objective else current
    return current


def baseline(n: int) -> Cell:
    """Start from the periodic gyroid with a solid fraction at most 39%."""
    sheet = fit(initial(), n, 0.39, DIAMETER)
    if sheet is None:
        msg = "No feasible starting cell"
        raise ValueError(msg)
    return solve(sheet)


def describe(cell: Cell) -> None:
    """Report the elastic tensor separately from the nonlinear objective."""
    matrix = stiffness(cell.sheet.mesh)
    LOGGER.info(
        "C33 %.9g MPa, axial Young modulus %.9g MPa",
        matrix[2, 2],
        1 / np.linalg.inv(matrix)[2, 2],
    )
    LOGGER.info(
        "Euler %d, volume %.9g, axial stress %s MPa, stiffness (MPa)\n%s",
        screen(cell.sheet),
        cell.sheet.volume,
        cell.stress[:, 2],
        matrix,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--verify-cells", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fd.ModelingSpace("3D")
    start = baseline(args.cells)
    describe(start)
    best = search(start, args.cells, bore=False)
    best = search(best, args.cells, bore=True)
    describe(best)
    if args.output:
        np.save(args.output, best.sheet.design)
    if args.verify_cells:
        reference = baseline(args.verify_cells)
        describe(reference)
        refined = fit(
            best.sheet.design, args.verify_cells, reference.sheet.volume, DIAMETER
        )
        if refined is None:
            parser.error("Verification mesh failed")
        describe(solve(refined))
