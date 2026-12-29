"""Nucleate pores, bores and bridges under five stiffness constraints."""

import argparse
import logging
from collections.abc import Iterator
from itertools import product
from pathlib import Path

import fedoo as fd
import numpy as np

from examples import multiload as ml
from examples.nucleation import DIAMETER, screen
from examples.periodic_topology import AXES, SIZE, euler, fit, initial, raster

LOGGER = logging.getLogger(__name__)


def walls(sites: np.ndarray) -> np.ndarray:
    """Grow pores from periodic sites, leaving material where two fronts meet.

    Both nearest images can belong to the same site. The gap between their
    distances vanishes on the faces of the periodic Voronoi tessellation.
    """
    points = np.moveaxis(np.indices((SIZE,) * 3), 0, -1) / SIZE
    distances = np.stack([
        np.linalg.norm(points - site - shift, axis=-1)
        for site in sites
        for shift in product((-1, 0, 1), repeat=3)
    ])
    first, second = np.partition(distances, 1, axis=0)[:2]
    return 4 * (second - first)


def chambers() -> Iterator[tuple[str, np.ndarray]]:
    """Insert symmetry-related pore nuclei at corners or face centers.

    Yields:
        Two periodic partitions of the same volume, starting with a central pore.

    """
    center = np.full(3, 0.5)
    yield "body-centered", walls(np.stack([np.zeros(3), center]))
    yield "face-centered", walls(np.vstack([center, 0.5 * np.eye(3)]))


def cylinders(field: np.ndarray, *, bore: bool) -> Iterator[tuple[str, np.ndarray]]:
    """Try every periodic center on the control lattice along all three axes.

    Yields:
        A cylindrical cut or addition with its axis and two control indices.

    """
    n = len(field)
    x, y = np.indices((n, n)) / n
    cylinder = 30 * (np.minimum(x, 1 - x) ** 2 + np.minimum(y, 1 - y) ** 2 - 0.105**2)
    for i, j in product(range(n), repeat=2):
        shifted = np.roll(cylinder, (i, j), axis=(0, 1))
        for axis in AXES:
            feature = np.expand_dims(shifted, axis)
            label = f"{'bore' if bore else 'bridge'} {'xyz'[axis]} ({i}, {j})"
            yield (
                label,
                np.maximum(field, -feature) if bore else np.minimum(field, feature),
            )


def ranked_changes(
    current: ml.Design, reference: ml.Design, *, bore: bool
) -> Iterator[tuple[str, np.ndarray]]:
    """Rank finite changes by alignment with the constrained surface update.

    This heuristic extrapolates the shape gradient across a topology change.
    The actual acceptance test uses a new mesh and nonlinear solve.

    Yields:
        Proposals in descending order of predicted alignment.

    """
    field = current.sheet.design
    direction = ml.constrained_direction(current, reference)
    direction -= direction.mean()
    ranked = []
    for label, proposal in cylinders(field, bore=bore):
        delta = proposal - field
        norm = np.linalg.norm(delta - delta.mean())
        if norm > 0:
            ranked.append((float(np.sum(direction * delta) / norm), label, proposal))
    for _, label, proposal in sorted(ranked, key=lambda row: -row[0]):
        yield label, proposal


def trial(
    field: np.ndarray, n: int, reference: ml.Design, original: int
) -> ml.Design | None:
    """Require a topology change on the mesh and a separate sampled lattice."""
    sheet = fit(field, n, reference.sheet.volume, DIAMETER)
    if sheet is None:
        return None
    try:
        characteristic = screen(sheet)
    except ValueError:
        return None
    if characteristic == original:
        return None
    candidate = ml.evaluate(sheet, reference.protected)
    ml.report(f"Euler {characteristic}", candidate)
    return candidate


def nucleate(
    current: ml.Design,
    reference: ml.Design,
    n: int,
    proposals: Iterator[tuple[str, np.ndarray]],
    attempts: int,
) -> ml.Design:
    """Keep the best feasible topology after re-equilibrating each candidate."""
    if attempts < 1:
        msg = "Expected at least one topology trial"
        raise ValueError(msg)
    original = screen(current.sheet)
    best = current
    for label, field in proposals:
        mask = raster(field, 48)
        if euler(mask < np.quantile(mask, reference.sheet.volume)) == original:
            continue
        LOGGER.info("Trying %s", label)
        candidate = trial(field, n, reference, original)
        if (
            candidate is not None
            and candidate.feasible(reference)
            and candidate.objective > best.objective
        ):
            best = candidate
            LOGGER.info("Accepted %s", label)
        attempts -= 1
        if attempts == 0:
            break
    return best


def optimize(
    reference: ml.Design, n: int, iterations: int, attempts: int, *, local: bool = False
) -> ml.Design:
    """Compare new pore partitions, nucleate local changes and refine the shape."""
    if reference.protected != ml.WITH_SHEAR:
        msg = "Expected constraints on Ex, Ey, Gxy, Gxz and Gyz"
        raise ValueError(msg)
    current = reference
    if not local:
        current = nucleate(current, reference, n, chambers(), 2)
    for bore in (True, False):
        changes = ranked_changes(current, reference, bore=bore)
        current = nucleate(current, reference, n, changes, attempts)
    for updated in ml.iterate(reference, n, iterations, start=current):
        current = updated
        ml.report("Shape update", current)
    return current


def verify(candidate: ml.Design, reference: ml.Design, n: int) -> ml.Design:
    """Repeat the material budget, topology and mechanical checks at resolution n."""
    if reference.protected != ml.WITH_SHEAR:
        msg = "The refined gyroid must protect all five moduli"
        raise ValueError(msg)
    final = ml.remesh(candidate.sheet.design, n, reference.sheet.volume, ml.WITH_SHEAR)
    ml.report("Refined candidate", final)
    if (
        screen(final.sheet) != screen(candidate.sheet)
        or not final.feasible(reference)
        or final.objective <= reference.objective
    ):
        msg = "Refined design failed topology, stiffness or score verification"
        raise ValueError(msg)
    return final


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument(
        "--attempts", type=int, default=1, help="Trials per local feature type"
    )
    parser.add_argument(
        "--local", action="store_true", help="Skip replacement pore partitions"
    )
    parser.add_argument("--verify-cells", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations < 0 or args.attempts < 1:
        parser.error("Expected nonnegative iterations and positive attempts")
    fd.ModelingSpace("3D")
    original = ml.remesh(initial(), args.cells, 0.39, ml.WITH_SHEAR)
    ml.report("Reference", original)
    best = optimize(
        original, args.cells, args.iterations, args.attempts, local=args.local
    )
    ml.report("Best", best)
    if args.verify_cells is not None:
        refined = ml.remesh(initial(), args.verify_cells, 0.39, ml.WITH_SHEAR)
        ml.report("Refined reference", refined)
        best = refined if best is original else verify(best, refined, args.verify_cells)
    if args.output:
        np.save(args.output, best.sheet.design)
