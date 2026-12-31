"""Compare saved gyroid measurements with NumPy alone."""

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np

from examples.design import load_trials

LOGGER = logging.getLogger(__name__)
DATA = Path(__file__).with_name("data")
DESIGNS = ("reference", "start", "step-2")
COUPLED = ("start", "reserve-1", "reserve")


def measurements(paths: list[Path]) -> list[Path]:
    """Accept individual files, a search directory or one refinement grid."""
    if not paths:
        paths = [DATA]
    if len(paths) == 1 and paths[0].is_dir():
        folder = paths[0]
        if (folder / "reference.npz").is_file():
            names = (
                ("reference", "start", "candidate")
                if (folder / "candidate.npz").is_file()
                else DESIGNS
            )
            if (folder / "reserve.npz").is_file():
                names = (*names, "reserve")
            return [folder / f"{name}.npz" for name in names]
        steps = [
            p
            for p in folder.glob("step-*.npz")
            if p.stem.removeprefix("step-").isdigit()
        ]
        if not steps:
            msg = f"No steps in {folder}. For refinement, select one grid subdirectory."
            raise ValueError(msg)
        return sorted(steps, key=lambda p: int(p.stem.removeprefix("step-")))
    return paths


def compare(paths: list[Path], *, as_csv: bool = False) -> None:
    """Compare only measurements with matching grids and loading histories."""
    files = measurements(paths)
    trials = load_trials(files)
    with np.load(files[0]) as data:
        solid, fluid = int(data["solid_cells"]), int(data["fluid_cells"])
    if as_csv:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow([
            "design",
            "solid",
            "fluid",
            "stress_mpa",
            "min_k_over_l2",
            "retention",
        ])
        for path, trial in zip(files, trials, strict=True):
            writer.writerow([
                path.stem,
                solid,
                fluid,
                trial.stress,
                trial.flow.capacity.min(),
                trial.flow.worst,
            ])
        return
    LOGGER.info("Subdivisions per axis   solid %d   fluid %d", solid, fluid)
    LOGGER.info(
        "%-16s %12s %14s %12s", "Design", "Stress (MPa)", "Min K/L²", "Retained"
    )
    for path, trial in zip(files, trials, strict=True):
        LOGGER.info(
            "%-16s %12.4f %14.8f %11.5f%%",
            path.stem,
            trial.stress,
            trial.flow.capacity.min(),
            100 * trial.flow.worst,
        )
        with np.load(path) as data:
            if "quadratic_ratios" in data:
                protected = data["quadratic_ratios"][[0, 1, 3, 4, 5]]
                name = ("Ex", "Ey", "Gxy", "Gxz", "Gyz")[protected.argmin()]
                LOGGER.info(
                    "  Smallest quadratic margin   %s %+.5f%%",
                    name,
                    100 * (protected.min() - 1),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="A run directory or NPZ files. Defaults to the bundled designs.",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Write CSV to stdout with retention as a fraction",
    )
    parser.add_argument(
        "--coupled",
        action="store_true",
        help="Show both accepted updates from the connected start with reserve",
    )
    args = parser.parse_args()
    if args.coupled:
        if args.paths:
            parser.error("--coupled selects the archived steps and takes no paths")
        args.paths = [DATA / f"{name}.npz" for name in COUPLED]
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        compare(args.paths, as_csv=args.csv)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
