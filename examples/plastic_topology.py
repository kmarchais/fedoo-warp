"""Optimize periodic geometry for final compression after a J2 loading history."""

import argparse
import logging
from collections.abc import Iterator
from pathlib import Path

import fedoo as fd
import numpy as np
from scipy.ndimage import gaussian_filter

from examples.gyroid_shape import DEPTHS
from examples.nucleation import (
    DIAMETER,
    PROPERTIES,
    Cell,
    baseline,
    describe,
    screen,
    solve,
)
from examples.periodic_topology import direction as project_shape
from examples.periodic_topology import fit, transfer
from examples.sensitivity import FILLER, material_grid
from fedoo_warp.periodic import periodic_rve_solve

LOGGER = logging.getLogger(__name__)


def axial_response(
    mesh: fd.Mesh, materials: np.ndarray, phases: np.ndarray
) -> dict[str, np.ndarray]:
    """Differentiate the same load path used for acceptance."""
    history = np.zeros((len(DEPTHS), 3, 3))
    history[:, 2, 2] = -DEPTHS
    result = periodic_rve_solve(
        mesh, "EPICP", materials, phases, history, axial_sensitivity=True
    )
    return {
        key: result[key]
        for key in ("macro_stress", "axial_coordinates", "axial_sensitivity")
    }


def shape_direction(current: Cell) -> np.ndarray:
    """Move the actual pore surface at constant volume to first order."""
    mesh = current.sheet.mesh
    result = axial_response(mesh, PROPERTIES, np.zeros(mesh.n_elements, dtype=np.int32))
    np.testing.assert_allclose(result["macro_stress"], current.stress, atol=1.0e-7)
    return project_shape(current.sheet, result["axial_coordinates"])


def plastic_field(field: np.ndarray) -> np.ndarray:
    """Project the final stress sensitivity onto periodic material controls."""
    size = len(field)
    mesh, centers, scale = material_grid(field, 2 * size)
    materials = np.tile(PROPERTIES, (2, 1))
    materials[1, [0, 3, 4]] *= FILLER
    result = axial_response(mesh, materials, (scale < 1).astype(np.int32))
    gradient = result["axial_sensitivity"]
    # A uniform rescaling changes all stresses proportionally.
    np.testing.assert_allclose(
        gradient.sum(), -result["macro_stress"][-1, 2], rtol=1e-6
    )
    return (transfer(centers, size).T @ ((1 - FILLER) * gradient / scale)).reshape(
        field.shape
    )


def direction(scores: np.ndarray) -> np.ndarray:
    """Smooth the signed field periodically and center on its median."""
    filtered = gaussian_filter(scores, 0.65, mode="wrap")
    scale = max(float(np.median(abs(filtered))) * 0.1, np.finfo(float).eps)
    contrast = np.arcsinh(filtered / scale)
    return (contrast - np.median(contrast)) / max(
        float(contrast.std()), np.finfo(float).eps
    )


def backtrack(current: Cell, n: int, budget: float, change: np.ndarray) -> Cell | None:
    """Accept only a feasible remesh with a higher final compressive stress."""
    for step in (0.4, 0.2, 0.1, 0.05):
        sheet = fit(current.sheet.design + step * change, n, budget, DIAMETER)
        if sheet is None:
            continue
        try:
            characteristic = screen(sheet)
        except ValueError:
            continue
        trial = solve(sheet)
        LOGGER.info(
            "Step %g, Euler %d, stress %g MPa, solid %g",
            step,
            characteristic,
            trial.objective,
            sheet.volume,
        )
        if trial.objective > current.objective:
            return trial
    return None


def iterate(
    current: Cell, n: int, iterations: int, *, shape_steps: int = 0
) -> Iterator[Cell]:
    """Redistribute material, then refine pore walls on the conforming mesh.

    Each stage keeps its starting volume as an upper bound. Both directions
    are proposals since changing the implicit field can change connectivity.

    Yields:
        Accepted designs after each nonlinear solve.

    """
    screen(current.sheet)
    for stage, count in (("material", iterations), ("surface", shape_steps)):
        budget = current.sheet.volume
        for iteration in range(count):
            LOGGER.info("%s iteration %d", stage, iteration + 1)
            change = (
                -direction(plastic_field(current.sheet.design))
                if stage == "material"
                else shape_direction(current)
            )
            trial = backtrack(current, n, budget, change)
            if trial is None:
                LOGGER.info("No improving feasible step")
                break
            current = trial
            yield current


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--shape-steps", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-cells", type=int)
    args = parser.parse_args()
    if args.iterations < 0 or args.shape_steps < 0:
        parser.error("Step counts must be nonnegative")
    fd.ModelingSpace("3D")
    best = baseline(args.cells)
    describe(best)
    for accepted in iterate(
        best, args.cells, args.iterations, shape_steps=args.shape_steps
    ):
        best = accepted
    describe(best)
    if args.verify_cells is not None:
        reference = baseline(args.verify_cells)
        describe(reference)
        refined = fit(
            best.sheet.design, args.verify_cells, reference.sheet.volume, DIAMETER
        )
        if refined is None or screen(refined) != screen(best.sheet):
            parser.error("Verification mesh failed")
        best = solve(refined)
        describe(best)
    if args.output:
        np.save(args.output, best.sheet.design)
