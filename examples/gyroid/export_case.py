"""Save the exact meshes and Warp results for an independent solver."""

import argparse
import logging
from pathlib import Path

import fedoo as fd
import numpy as np

from examples.gyroid.refine import fields, measure
from examples.multiload import DEPTHS
from examples.nucleation import stiffness
from examples.periodic_topology import mesh_field

LOGGER = logging.getLogger(__name__)


def export(
    path: Path,
    design: str,
    solid: int,
    fluid: int | None,
    *,
    candidate: Path | None = None,
) -> None:
    """Keep the geometry, loading and reference outputs in separate arrays."""
    fd.ModelingSpace("3D")
    if candidate is not None:
        design = "candidate"
    field = fields(candidate)[design]
    if fluid is None:
        mesh = mesh_field(field, solid).mesh
        with path.open("xb") as stream:
            np.savez(
                stream,
                design=design,
                solid_nodes=mesh.nodes,
                solid_cells=mesh.elements,
                stiffness=stiffness(mesh),
            )
        LOGGER.info("Saved %d solid tetrahedra to %s", mesh.n_elements, path)
        return
    result = measure(field, solid, fluid)
    motion = result.motion
    grid = motion.fluid.grid
    # Export positions so the flow comparison isolates the Stokes solve.
    scale = 1 - np.eye(3)[:, None, :] * DEPTHS[None, :, None]
    positions = grid.nodes * scale[:, :, None, :] + motion.lift(result.fluctuation)
    with path.open("xb") as stream:
        np.savez(
            stream,
            design=design,
            solid_nodes=motion.solid.nodes,
            solid_cells=motion.solid.cells,
            pore_nodes=grid.nodes,
            pore_cells=grid.cells,
            deformed=positions,
            compression=DEPTHS,
            stiffness=result.tensor,
            stress=result.stress,
            unloaded=result.flow.unloaded,
            loaded=result.flow.loaded,
        )
    LOGGER.info(
        "Saved %d solid and %d fluid tetrahedra to %s",
        len(motion.solid.cells),
        len(grid.cells),
        path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--design", choices=("start", "step-2", "reference"), default="step-2"
    )
    source.add_argument(
        "--candidate", type=Path, help="Rebuild the spline field from a saved step"
    )
    parser.add_argument("--solid", type=int, default=24)
    pore = parser.add_mutually_exclusive_group()
    pore.add_argument("--fluid", type=int, default=16)
    pore.add_argument("--solid-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new file in an existing directory")
    if min(args.solid, args.fluid) <= 0:
        parser.error("Use positive grid sizes")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.design == "reference" and not args.solid_only:
        parser.error("Use --solid-only for the reference with two pore networks")
    export(
        args.output,
        args.design,
        args.solid,
        None if args.solid_only else args.fluid,
        candidate=args.candidate,
    )
