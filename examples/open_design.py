"""Optimize connected porosity under five stiffness limits and three J2 loads.

The sheet gyroid sets the solid budget and the floors on Ex, Ey, Gxy,
Gxz and Gyz. Its two pore networks are separate. A replacement must have
one continuous pore network throughout the periodic tiling. The objective
weights the final compressive stresses in x, y and z by 20%, 20% and 60%.
"""

import argparse
import logging
from collections.abc import Iterator
from pathlib import Path

import fedoo as fd
import numpy as np

from examples import multiload as ml
from examples import shear_design as sd
from examples.nucleation import DIAMETER, screen
from examples.periodic_topology import fit, initial
from examples.porosity import connected_porosity

LOGGER = logging.getLogger(__name__)


def windows(
    field: np.ndarray, centers: np.ndarray, amplitude: float, *, width: float = 0.052
) -> np.ndarray:
    """Open short passages by raising spline coefficients at shared walls."""
    grid = np.indices(field.shape) / len(field)
    bumps = sum(
        np.exp(
            -np.sum((grid - center[:, None, None, None]) ** 2, axis=0) / (2 * width**2)
        )
        for center in centers
    )
    return field + amplitude * bumps


def layouts() -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Link the chambers to one another and to their three periodic neighbors.

    Yields:
        Four windows for two body-centered pores or six for four face-centered
        pores. The first links form a tree and the others give the three
        independent translation cycles.

    """
    axes = np.eye(3)
    body = 0.25 + 0.5 * np.vstack((np.zeros(3), axes))
    face = np.array([
        0.5 - 0.25 * (np.roll(axis, 1) + sign * axis)
        for axis in axes
        for sign in (-1, 1)
    ])
    (_, bcc), (_, fcc) = sd.chambers()
    yield "BCC", windows(bcc, body, 0.85), body
    yield "FCC", windows(fcc, face, 0.65), face
    yield "FCC narrow", windows(fcc, face, 0.50), face


def movable_controls(field: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Keep the search from spending its largest steps closing windows."""
    grid = np.indices(field.shape) / len(field)
    distance = np.min(
        [
            np.sum((grid - center[:, None, None, None]) ** 2, axis=0)
            for center in centers
        ],
        axis=0,
    )
    # Protect the center and its face and edge neighbors on the control grid.
    return distance > 2 / len(field) ** 2


def seed(reference: ml.Design, n: int) -> tuple[ml.Design, np.ndarray]:
    """Choose a feasible open seed even when the reference has separate pores."""
    if reference.protected != ml.WITH_SHEAR:
        msg = "Expected all five stiffness constraints"
        raise ValueError(msg)
    best = None
    for name, field, centers in layouts():
        sheet = fit(field, n, reference.sheet.volume, DIAMETER)
        if sheet is None or not connected_porosity(sheet):
            continue
        try:
            screen(sheet)
        except ValueError:
            continue
        candidate = ml.evaluate(sheet, reference.protected)
        ml.report(name, candidate)
        if candidate.feasible(reference) and (
            best is None or candidate.objective > best[0].objective
        ):
            best = candidate, centers
    if best is None:
        msg = "No connected topology met the volume, wall and stiffness limits"
        raise ValueError(msg)
    return best


def optimize(reference: ml.Design, n: int, iterations: int) -> ml.Design:
    """Optimize the highest scoring connected seed, rejecting any pore closure."""
    current, centers = seed(reference, n)
    for accepted in ml.iterate(
        reference,
        n,
        iterations,
        start=current,
        geometry=ml.Geometry(
            connected_porosity, movable_controls(current.sheet.design, centers)
        ),
    ):
        current = accepted
        ml.report("Connected update", current)
    return current


def verify(candidate: ml.Design, reference: ml.Design, n: int) -> ml.Design:
    """Recheck the fitted geometry and mechanical constraints under refinement."""
    if not connected_porosity(candidate.sheet):
        msg = "Input has disconnected pores"
        raise ValueError(msg)
    final = sd.verify(candidate, reference, n)
    if not connected_porosity(final.sheet):
        msg = "Pore connectivity failed under refinement"
        raise ValueError(msg)
    return final


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--verify-cells", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations < 0:
        parser.error("Expected nonnegative iterations")
    fd.ModelingSpace("3D")
    original = ml.remesh(initial(), args.cells, 0.39, ml.WITH_SHEAR)
    ml.report("Reference", original)
    best = optimize(original, args.cells, args.iterations)
    if args.verify_cells is not None:
        refined = ml.remesh(initial(), args.verify_cells, 0.39, ml.WITH_SHEAR)
        ml.report("Refined reference", refined)
        best = verify(best, refined, args.verify_cells)
    ml.report("Connected design", best)
    if args.output:
        np.save(args.output, best.sheet.design)
