"""Optimize a connected gyroid and save each accepted design."""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

import fedoo as fd
import numpy as np

from examples import multiload, periodic_topology
from examples.flow_design import improve
from examples.gyroid.compare import DATA
from examples.loaded_design import Measurement, Study
from examples.mesh_jobs import mesh_pool
from examples.pore_assembly import WarpPores
from examples.pore_gpu import WarpMinres

LOGGER = logging.getLogger(__name__)


def optimize(  # ruff: ignore[too-many-parameters] - Keep each independent CLI option explicit.
    output: Path,
    steps: int = 2,
    *,
    full_space: bool = False,
    large: bool = False,
    reuse_wall: bool = False,
    reuse_tets: bool = False,
    pool: ProcessPoolExecutor | None = None,
    stiffness_margin: float | None = None,
) -> None:
    """Rebuild the reference and the connected starting geometry from scratch."""
    fd.ModelingSpace("3D")
    if large:
        cells, verify_cells, fluid_cells = 32, 36, 24
    else:
        cells, verify_cells, fluid_cells = 24, 28, 16
    if large or stiffness_margin is not None:
        # Compare with the same physical sheet used by the independent checks.
        with np.load(DATA / "reference.npz") as seed:
            sheet = periodic_topology.mesh_field(seed["field"], cells)
        reference = multiload.evaluate(sheet, multiload.WITH_SHEAR)
    else:
        reference = multiload.remesh(
            periodic_topology.initial(), cells, 0.39, multiload.WITH_SHEAR
        )
    LOGGER.info(
        "Subdivisions per axis   solid %d   verification %d   fluid %d",
        cells,
        verify_cells,
        fluid_cells,
    )
    study = Study(
        reference,
        cells,
        fluid_cells=fluid_cells,
        verify_cells=verify_cells,
        solve=WarpMinres(),
        pore_model=WarpPores,
        retain_fields=steps > 0 or large,
        mesh_pool=pool,
        reuse_tets=reuse_tets,
        stiffness_margin=stiffness_margin,
    )
    with np.load(DATA / "start.npz") as seed:
        field = seed["field"]
    started = perf_counter()
    start = study.measure(field)
    if start is None or not study.verify(start):
        msg = "The starting sheet failed a geometry or stiffness check"
        raise ValueError(msg)
    LOGGER.info(
        "Starting cell including meshing   %.3f s   %d solid tetrahedra",
        perf_counter() - started,
        start.sheet.mesh.n_elements,
    )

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
    accepted = 0
    for index, result in enumerate(
        improve(study, start, steps, full_space=full_space, reuse_wall=reuse_wall),
        start=1,
    ):
        save(index, result)
        accepted = index
    if accepted < steps:
        LOGGER.info("No further step passed the constraints and improvement checks.")
    LOGGER.info(
        "Accepted %d of %d requested steps. Results in %s", accepted, steps, output
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2, help="Maximum accepted moves")
    parser.add_argument("--output", type=Path, default=Path("gyroid-results"))
    parser.add_argument(
        "--large",
        action="store_true",
        help="Refine the saved reference and start on 32/36 solid and 24 fluid grids",
    )
    parser.add_argument(
        "--full-space",
        action="store_true",
        help="Search all spline controls with a predicted stiffness reserve",
    )
    parser.add_argument(
        "--reuse-wall",
        action="store_true",
        help="Estimate the volume correction on the previous wall before remeshing",
    )
    parser.add_argument(
        "--reuse-tets",
        action="store_true",
        help="Reuse tetrahedra on backtracking and remesh before acceptance",
    )
    parser.add_argument(
        "--parallel-mesh",
        action="store_true",
        help="Build verification and fluid meshes in two additional CPU processes",
    )
    parser.add_argument(
        "--stiffness-margin",
        type=float,
        metavar="PERCENT",
        help="Verify all five floors with quadratic elements. Add this percentage "
        "to each floor (0 enables verification alone).",
    )
    args = parser.parse_args()
    if args.stiffness_margin is not None:
        if not np.isfinite(args.stiffness_margin) or args.stiffness_margin < 0:
            parser.error("--stiffness-margin must be finite and nonnegative")
        if find_spec("skfem") is None:
            parser.error("--stiffness-margin needs scikit-fem (see the example README)")
        args.stiffness_margin /= 100
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output directory.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("skfem").setLevel(logging.WARNING)
    LOGGER.info("Preparing reference cell and stiffness limits")
    with mesh_pool() if args.parallel_mesh else nullcontext() as workers:
        optimize(
            args.output,
            args.steps,
            full_space=args.full_space,
            large=args.large,
            reuse_wall=args.reuse_wall,
            reuse_tets=args.reuse_tets,
            pool=workers,
            stiffness_margin=args.stiffness_margin,
        )
