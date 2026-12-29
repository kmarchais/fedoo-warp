"""Trade compression against three directional permeabilities on the same cell.

One-way coupling through shape. Stokes sees the unloaded spline and the
plasticity solver sees a conforming mesh of that spline. Neither fluid pressure
nor deformation is fed back into the other boundary value problem.
"""

import argparse
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import fedoo as fd
import numpy as np

from examples import multiload as ml
from examples import open_design as od
from examples import shear_design as sd
from examples.gyroid_shape import DEPTHS
from examples.nucleation import DIAMETER, screen
from examples.periodic_topology import fit, initial, raster
from examples.porosity import connected_porosity, open_pores
from examples.stokes import permeability

LOGGER = logging.getLogger(__name__)
PASSAGE = np.array([0.5, 0.5, 0.25])


@dataclass
class Point:
    """One feasible cell with a full elastic tensor and a Darcy tensor."""

    name: str
    design: ml.Design
    darcy: np.ndarray

    @property
    def objectives(self) -> np.ndarray:
        """Maximize weighted stress and axial flows independently."""
        return np.r_[self.design.objective, np.diag(self.darcy)]

    def save(self, path: Path) -> None:
        """Store the geometry, test conditions and tensors without pickling."""
        np.savez(
            path,
            field=self.design.sheet.design,
            volume=self.design.sheet.volume,
            tensor=self.design.tensor,
            compression=DEPTHS,
            weights=ml.WEIGHTS,
            stress=self.design.stress,
            darcy=self.darcy,
        )


def frontier(points: Iterable[Point]) -> list[Point]:
    """Discard a cell only if another matches every objective and beats one."""
    cells = list(points)
    scores = np.array([p.objectives for p in cells])
    if not np.all(np.isfinite(scores)):
        msg = "Nonfinite objective"
        raise ValueError(msg)
    result = []
    for cell, row in zip(cells, scores, strict=True):
        dominated = np.all(scores >= row, axis=1) & np.any(scores > row, axis=1)
        if not dominated.any():
            result.append(cell)
    return sorted(result, key=lambda p: -p.design.objective)


def pierced(reference: ml.Design) -> np.ndarray:
    """Add stiffness before opening a short path between the gyroid networks."""
    if reference.protected != ml.WITH_SHEAR:
        msg = "Expected five stiffness derivatives"
        raise ValueError(msg)
    loads, steps = ml.projected(reference)
    gram = loads[1:].reshape(5, -1) @ steps[1:].reshape(5, -1).T
    # Equal linearized gains on all five constraints before piercing.
    weights = np.linalg.solve(gram, np.ones(5))
    delta = np.einsum("i,ijkl->jkl", weights, steps[1:])
    field = reference.sheet.design
    grid = np.moveaxis(np.indices(field.shape), 0, -1) / len(field)
    offset = grid - PASSAGE
    distance = np.linalg.norm(offset - np.round(offset), axis=-1)
    return (
        field
        + 0.11 * delta / np.max(abs(delta))
        + 0.7 * np.exp(-(distance**2) / (2 * 0.054**2))
    )


def diagonal(amplitude: float) -> np.ndarray:
    """Join both body-centered chambers through their eight periodic walls."""
    _, field = next(sd.chambers())
    grid = np.moveaxis(np.indices(field.shape), 0, -1) / len(field)
    centers = np.array(list(product([0.25, 0.75], repeat=3)))
    delta = grid[..., None, :] - centers
    length2 = np.sum((delta - np.round(delta)) ** 2, axis=-1)
    return field + amplitude * np.exp(-length2 / (2 * 0.083**2)).sum(axis=-1)


def measure(
    name: str, design: ml.Design, reference: ml.Design, side: int
) -> Point | None:
    """Evaluate transport only if mechanics and connectivity both pass."""
    if reference.protected != ml.WITH_SHEAR:
        msg = "Expected all five mechanical limits"
        raise ValueError(msg)
    if not design.feasible(reference) or not connected_porosity(design.sheet):
        return None
    void = raster(design.sheet.design, side) > 0
    if not open_pores(void):
        msg = f"Flow grid {side} does not resolve the pores in {name}"
        raise ValueError(msg)
    tensor = permeability(void)
    np.linalg.cholesky((tensor + tensor.T) / 2)
    point = Point(name, design, tensor)
    LOGGER.info(
        "%s: stress (MPa), Kxx, Kyy, Kzz (normalized by L²) %s", name, point.objectives
    )
    return point


def trial(
    name: str, field: np.ndarray, reference: ml.Design, n: int, side: int
) -> Point | None:
    """Refit the solid budget and solve three plastic and three Stokes loads."""
    sheet = fit(field, n, reference.sheet.volume, DIAMETER)
    if sheet is None:
        return None
    try:
        screen(sheet)
    except ValueError:
        return None
    return measure(name, ml.evaluate(sheet, reference.protected), reference, side)


def candidates(
    reference: ml.Design, best: ml.Design
) -> Iterator[tuple[str, np.ndarray]]:
    """Propose new openings in the gyroid and both chamber families.

    Yields:
        The design name and the spline to refit at constant solid budget.

    """
    yield "pierced", pierced(reference)
    yield "diagonal", diagonal(0.85)
    _, _, face = list(od.layouts())[-1]
    yield "medium", od.windows(best.sheet.design, face, 0.5)
    yield "wide", od.windows(best.sheet.design, face, 1.6, width=0.075)


def refine(point: Point, reference: ml.Design, n: int, side: int) -> Point | None:
    """Recheck the topology, budget, moduli and flow on the finer grids."""
    result = trial(point.name, point.design.sheet.design, reference, n, side)
    if result is None or screen(result.design.sheet) != screen(point.design.sheet):
        return None
    return result


def intermediate(tight: Point, end: np.ndarray, side: int, budget: float) -> np.ndarray:
    """Bisect window size to fill a gap on a logarithmic permeability axis.

    Use the weakest axial flow to place the next trial. Its acceptance still
    compares all three independently, after refitting the actual solid mesh.
    """
    start = tight.design.sheet.design
    reference = raster(start, side)
    wide = raster(end, side)
    # The upper endpoint can fail mechanics. Only its flow sets the
    # search interval, and it never enters the feasible set on that basis.
    upper_flow = permeability(wide > np.quantile(wide, budget))
    goal = np.sqrt(min(tight.objectives[1:]) * min(np.diag(upper_flow)))
    delta = wide - reference
    lower, upper = 0.0, 1.0
    for _ in range(5):
        fraction = (lower + upper) / 2
        samples = reference + fraction * delta
        void = samples > np.quantile(samples, tight.design.sheet.volume)
        if not open_pores(void) or np.min(np.diag(permeability(void))) < goal:
            lower = fraction
        else:
            upper = fraction
    return start + (lower + upper) / 2 * (end - start)


def reshape(point: Point, reference: ml.Design, n: int, side: int) -> Iterator[Point]:
    """Keep the passage open while redistributing material around it.

    Yields:
        Each accepted shape with three new pressure-gradient solves.

    """
    movable = od.movable_controls(point.design.sheet.design, PASSAGE[None, :])
    for step, design in enumerate(
        ml.iterate(
            reference,
            n,
            3,
            start=point.design,
            geometry=ml.Geometry(connected_porosity, movable),
        ),
        start=1,
    ):
        updated = measure(f"reshape-{step}", design, reference, side)
        if updated is not None:
            yield updated


def optimize(reference: ml.Design, n: int, side: int) -> list[Point]:
    """Grow a discrete Pareto set and resample between open FCC designs."""
    best = od.optimize(reference, n, 3)
    tight = measure("tight", best, reference, side)
    if tight is None:
        msg = "No feasible starting wall cell"
        raise ValueError(msg)
    pool = [tight]
    for name, field in candidates(reference, best):
        point = trial(name, field, reference, n, side)
        if point is not None:
            pool.append(point)
            if name == "pierced":
                pool.extend(reshape(point, reference, n, side))
        if name == "wide":
            previous = next((p for p in pool if p.name == "medium"), tight)
            mid = trial(
                "intermediate",
                intermediate(previous, field, side, reference.sheet.volume),
                reference,
                n,
                side,
            )
            if mid is not None:
                pool.append(mid)
    return frontier(pool)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--flow-grid", type=int, default=48)
    parser.add_argument("--verify-cells", type=int, default=24)
    parser.add_argument("--verify-flow", type=int, default=96)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    fd.ModelingSpace("3D")
    original = ml.remesh(initial(), args.cells, 0.39, ml.WITH_SHEAR)
    coarse = optimize(original, args.cells, args.flow_grid)
    fine = ml.remesh(initial(), args.verify_cells, 0.39, ml.WITH_SHEAR)
    baseline = Point(
        "gyroid", fine, permeability(raster(fine.sheet.design, args.verify_flow) > 0)
    )
    finalists = frontier(
        verified
        for point in coarse
        if (verified := refine(point, fine, args.verify_cells, args.verify_flow))
        is not None
    )
    if not finalists:
        parser.error("No verified feasible cell")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    for result in [baseline, *finalists]:
        LOGGER.info(
            "%s relative to gyroid [stress, Kxx, Kyy, Kzz] %s",
            result.name,
            result.objectives / baseline.objectives,
        )
        if args.output:
            result.save(args.output / f"{result.name}.npz")
