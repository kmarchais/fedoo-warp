"""Join the two gyroid pore networks, then redistribute the remaining wall."""

import logging

import fedoo as fd
import numpy as np
from scipy.ndimage import gaussian_filter

from examples import multiload as ml
from examples.coupled_design import PASSAGE_WIDTH, pierced
from examples.nucleation import DIAMETER, screen
from examples.periodic_topology import fit, initial
from examples.porosity import connected_porosity

LOGGER = logging.getLogger(__name__)


def nucleate(reference: ml.Design, n: int) -> tuple[np.ndarray, ml.Design]:
    """Try up to five wall centres in order of local alignment with the adjoint."""
    original = screen(reference.sheet)
    field = reference.sheet.design
    direction = ml.constrained_direction(reference, reference)
    scores = gaussian_filter(direction, len(field) * PASSAGE_WIDTH, mode="wrap")
    sites = np.argwhere(field <= field.min())
    for site in sorted(sites, key=lambda i: -scores[tuple(i)])[:5]:
        center = site / len(field)
        trial = pierced(reference, center=center)
        sheet = fit(trial, n, reference.sheet.volume, DIAMETER)
        if sheet is None:
            continue
        try:
            characteristic = screen(sheet)
        except ValueError:
            continue
        if characteristic == original or not connected_porosity(sheet):
            continue
        candidate = ml.evaluate(sheet, reference.protected)
        if candidate.feasible(reference):
            return center, candidate
    msg = "No connected opening passed the volume and stiffness checks"
    raise ValueError(msg)


def optimize() -> tuple[np.ndarray, list[ml.Design]]:
    """Keep the disconnected reference for the stiffness floors and volume cap."""
    n = 16
    reference = ml.remesh(initial(), n, 0.39, ml.WITH_SHEAR)
    if connected_porosity(reference.sheet):
        msg = "Expected separate gyroid pore networks"
        raise ValueError(msg)
    center, opened = nucleate(reference, n)
    LOGGER.info("Passage centre %s", center)
    # Pin the core of the opening, including its copies across periodic seams.
    field = opened.sheet.design
    offset = np.indices(field.shape) / len(field) - center[:, None, None, None]
    movable = np.sum((offset - np.round(offset)) ** 2, axis=0) > 2 / len(field) ** 2
    geometry = ml.Geometry(connected_porosity, movable)
    updates = ml.iterate(reference, n, 4, start=opened, geometry=geometry)
    return center, [reference, opened, *updates]


def verify(history: list[ml.Design]) -> None:
    """Refit both connected designs against the finer gyroid's own budget."""
    n = 24
    reference = ml.remesh(initial(), n, 0.39, ml.WITH_SHEAR)
    ml.report("Fine reference", reference)
    for label, design in (("Opening", history[1]), ("Final", history[-1])):
        fine = ml.remesh(design.sheet.design, n, reference.sheet.volume, ml.WITH_SHEAR)
        if not fine.feasible(reference) or not connected_porosity(fine.sheet):
            msg = f"{label} failed the finer constraint checks"
            raise ValueError(msg)
        ml.report(label, fine)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fd.ModelingSpace("3D")
    _, designs = optimize()
    for index, state in enumerate(designs):
        ml.report(f"Design {index}", state)
    verify(designs)
