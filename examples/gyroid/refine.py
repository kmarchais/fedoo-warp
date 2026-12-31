"""Recompute the same three spline fields on independent solid and pore meshes."""

import argparse
import csv
import logging
from pathlib import Path

import fedoo as fd
import numpy as np

from examples import loaded_design as ld
from examples import multiload as ml
from examples import periodic_topology as pt
from examples.design import Limits, moduli
from examples.gyroid.compare import DATA, DESIGNS
from examples.pore_assembly import WarpPores
from examples.pore_fem import TetGrid
from examples.pore_gpu import WarpMinres
from examples.pore_motion import Motion

LOGGER = logging.getLogger(__name__)
GRIDS = ((24, 16), (28, 24), (32, 28), (36, 32))


def measure(field: np.ndarray, solid: int, fluid: int) -> ld.Measurement:
    """Hold the geometry fixed, even when a mesh puts it outside a constraint."""
    sheet = pt.mesh_field(field, solid)
    elastic = ml.ElasticFields(sheet.mesh)
    stress, path = ld.mechanics(sheet.mesh, elastic)
    pores = ld.pores(field, fluid, WarpPores)
    motion = Motion(TetGrid(sheet.mesh.nodes, np.asarray(sheet.mesh.elements)), pores)
    flow, closure = ld.track(motion, path, WarpMinres())
    return ld.Measurement(
        sheet, elastic.tensor, stress, flow, closure, solid, fluid, motion, path
    )


def metrics(result: ld.Measurement, limits: Limits) -> dict[str, float | int]:
    """Report each constraint alongside the scores, including failed cases."""
    trial = result.trial
    networks = result.motion.fluid.networks
    ratios = moduli(result.tensor) / moduli(limits.tensor)
    geometry = networks == 1 and ld.checked_euler(result.sheet) is not None
    return {
        "solid_tets": result.sheet.mesh.n_elements,
        "fluid_tets": len(result.motion.fluid.cells),
        "stress_mpa": trial.stress,
        "min_k_over_l2": float(trial.flow.capacity.min()),
        "retention": trial.flow.worst,
        "volume_fraction": result.sheet.volume,
        "volume_ratio": result.sheet.volume / limits.volume,
        "Ex_ratio": ratios[0],
        "Ey_ratio": ratios[1],
        "Gxy_ratio": ratios[3],
        "Gxz_ratio": ratios[4],
        "Gyz_ratio": ratios[5],
        "networks": networks,
        "geometry_ok": geometry,
        "limits_ok": limits.accepts(result.sheet.volume, result.tensor),
        "max_closure_drift": float(np.max(np.abs(result.closure))),
    }


def fields(candidate: Path | None) -> dict[str, np.ndarray]:
    """Read only the coefficients so each grid starts with the same geometry."""
    paths = {name: DATA / f"{name}.npz" for name in DESIGNS}
    if candidate is not None:
        del paths["step-2"]
        paths["candidate"] = candidate
    designs = {}
    for name, path in paths.items():
        with np.load(path) as data:
            field = data["field"]
        if field.shape != (pt.SIZE,) * 3 or not np.isfinite(field).all():
            msg = f"Expected finite {pt.SIZE}³ spline coefficients in {path}"
            raise ValueError(msg)
        designs[name] = field
    return designs


def refine(
    output: Path, grids: list[tuple[int, int]], candidate: Path | None = None
) -> None:
    """Save raw fields and one CSV row per grid and design."""
    designs = fields(candidate)
    output.mkdir(parents=True, exist_ok=False)
    fd.ModelingSpace("3D")
    with (output / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = None
        for solid, fluid in grids:
            folder = output / f"{solid}-{fluid}"
            folder.mkdir()
            limits = None
            for name, field in designs.items():
                LOGGER.info("Measuring %s on grid %d/%d", name, solid, fluid)
                result = measure(field, solid, fluid)
                if limits is None:
                    limits = Limits(result.sheet.volume, result.tensor, ml.WITH_SHEAR)
                result.save(folder / f"{name}.npz")
                row = {
                    "solid": solid,
                    "fluid": fluid,
                    "design": name,
                    **metrics(result, limits),
                }
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                del result
    LOGGER.info("Saved %s", output / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid",
        nargs=2,
        type=int,
        action="append",
        metavar=("SOLID", "FLUID"),
        help="Subdivisions per axis. Repeat for multiple pairs.",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        help="Remeasure this NPZ instead of the bundled second update",
    )
    parser.add_argument("--output", type=Path, default=Path("gyroid-refinement"))
    args = parser.parse_args()
    pairs = [(s, f) for s, f in args.grid or GRIDS]
    if min(min(pair) for pair in pairs) < 1 or len(set(pairs)) != len(pairs):
        parser.error("Use positive grid sizes and specify each pair once")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output directory.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.candidate is not None and not args.candidate.is_file():
        parser.error(f"Cannot read candidate {args.candidate}")
    refine(args.output, pairs, args.candidate)
