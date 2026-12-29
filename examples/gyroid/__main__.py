"""Optimize a connected gyroid and save each accepted design."""

import argparse
import logging
from pathlib import Path

import fedoo as fd
import numpy as np

from examples import multiload, periodic_topology
from examples.flow_design import improve
from examples.loaded_design import Measurement, Study
from examples.pore_assembly import WarpPores
from examples.pore_gpu import WarpMinres

LOGGER = logging.getLogger(__name__)


def optimize(output: Path, steps: int = 2, *, full_space: bool = False) -> None:
    """Rebuild the reference and the connected starting geometry from scratch."""
    fd.ModelingSpace("3D")
    cells = 24
    reference = multiload.remesh(
        periodic_topology.initial(), cells, 0.39, multiload.WITH_SHEAR
    )
    study = Study(
        reference,
        cells,
        fluid_cells=16,
        verify_cells=28,
        solve=WarpMinres(),
        pore_model=WarpPores,
        retain_fields=steps > 0,
    )
    with np.load(Path(__file__).with_name("data") / "start.npz") as seed:
        sheet = periodic_topology.mesh_field(seed["field"], cells)
    start = study.measure(sheet)
    if start is None:
        msg = "The starting sheet failed a geometry or stiffness check"
        raise ValueError(msg)

    def save(index: int, result: Measurement) -> None:
        trial = result.trial
        result.save(output / f"step-{index}.npz")
        LOGGER.info(
            "Step %d   %.4f MPa   min K/L² %.7g   retained %.5f%%",
            index,
            trial.stress,
            trial.flow.capacity.min(),
            100 * trial.flow.worst,
        )

    output.mkdir(parents=True, exist_ok=False)
    save(0, start)
    for index, result in enumerate(
        improve(study, start, steps, full_space=full_space), start=1
    ):
        save(index, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2, help="Maximum accepted moves")
    parser.add_argument("--output", type=Path, default=Path("gyroid-results"))
    parser.add_argument(
        "--full-space",
        action="store_true",
        help="Search all spline controls with a predicted stiffness reserve",
    )
    args = parser.parse_args()
    if args.steps < 0 or args.output.exists():
        parser.error("Use a nonnegative step count and a new output directory")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    optimize(args.output, args.steps, full_space=args.full_space)
