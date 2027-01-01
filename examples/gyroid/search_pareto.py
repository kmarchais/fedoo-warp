"""Explore trade-offs between stress, permeability and retention."""

import argparse
import logging
from pathlib import Path

import fedoo as fd
import numpy as np

from examples import multiload as ml
from examples import periodic_topology as pt
from examples.design import Limits, moduli
from examples.flow_design import Coupled, NoAscentError, filtered_maximin
from examples.gyroid.compare import DATA
from examples.gyroid.pareto import ARCHIVE, MARGIN, PROTECTED, objectives, report
from examples.gyroid.refine import measure, metrics
from examples.loaded_design import Measurement, Study, quadratic_moduli
from examples.mesh_jobs import mesh_pool
from examples.pore_assembly import WarpPores
from examples.pore_gpu import WarpMinres

LOGGER = logging.getLogger(__name__)
GOALS = ("compression", "permeability", "retention")
MOVES = ((0.036, 0.0038), (0.020, 0.0025), (0.010, 0.0019))


def linearize(
    study: Study, current: Measurement, goal: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect five modulus slopes and only the active objective's slopes."""
    solid = ml.evaluate(
        current.sheet,
        ml.WITH_SHEAR,
        fluctuation=current.fluctuation,
        elastic=current.elastic,
    )
    scale = np.r_[solid.objective, solid.moduli[list(ml.WITH_SHEAR)]]
    mechanics = solid.gradients / scale[:, None, None]
    # The LP expects stiffness constraints first and objective rows last.
    with_stress = np.roll(mechanics, -1, axis=0)
    if goal == "compression":
        loads, volume = pt.control_gradients(current.sheet, with_stress)
        gaps = np.zeros(1)
    else:
        coupled = Coupled(current.sheet, current.motion, study.solve)
        response = coupled.critical(
            current.flow, current.fluctuation, replay=current.replay
        )
        if goal in {"permeability", "joint"}:
            gradient = np.stack([r.loaded_gradient for r in response])
            values = current.flow.capacity
        else:
            gradient = np.stack([r.retention_gradient for r in response])
            values = current.flow.retention.min(axis=(0, 1))
        gaps = np.log(values / values.min())
        mechanical_rows = mechanics[1:]
        if goal == "joint":
            # Maximize the smaller predicted relative gain in stress and K.
            mechanical_rows = with_stress
            gaps = np.r_[0.0, gaps]
        loads, volume = pt.control_gradients(
            current.sheet, mechanical_rows, spline_gradients=gradient
        )
    return loads, volume, gaps


def advance(study: Study, current: Measurement, goal: str) -> Measurement | None:
    """Trade unselected scores freely while preserving mechanical screens."""
    slopes, volume, gaps = linearize(study, current, goal)
    selected = [0, 1] if goal == "joint" else [GOALS.index(goal)]
    rate = np.r_[np.zeros(len(ml.WITH_SHEAR)), np.ones(len(gaps))]
    # A reserve compensates for remeshing and Tet4 bias during exploration.
    # Finalists must pass both independent quadratic checks.
    slack = current.stiffness_slack(study.limits)
    for size, reserve in MOVES:
        try:
            change = filtered_maximin(
                slopes, volume, np.r_[(slack - reserve) / 2, gaps], rate, size
            )
        except NoAscentError:
            continue
        proposal = study.evaluate(current.sheet.design + change, anchor=current)
        if proposal is None:
            LOGGER.info("Rejected by screen at %.3f", size)
            continue
        if np.all(
            objectives(proposal.trial)[selected] > objectives(current.trial)[selected]
        ):
            return proposal
    return None


def branch(
    study: Study, anchor: Measurement, goal: str, steps: int, folder: Path
) -> np.ndarray | None:
    """Save each successful move and return the final spline."""
    current = anchor
    for index in range(1, steps + 1):
        LOGGER.info("Step %s %d", goal, index)
        candidate = advance(study, current, goal)
        if candidate is None:
            break
        candidate.save(folder / f"{goal}-{index}.npz")
        LOGGER.info("Stress, min K/L², retention %s", objectives(candidate.trial))
        current = candidate
    return None if current is anchor else current.sheet.design


def search(output: Path, steps: int) -> None:
    """Run independent branches from iteration eight, then remesh a midpoint."""
    LOGGER.info("Step reference and iteration eight")
    with np.load(DATA / "reference.npz") as reference:
        sheet = pt.mesh_field(reference["field"], 24)
    original = ml.evaluate(sheet, ml.WITH_SHEAR)
    with mesh_pool() as pool:
        study = Study(
            original,
            24,
            16,
            verify_cells=28,
            solve=WarpMinres(),
            pore_model=WarpPores,
            mesh_pool=pool,
            stiffness_margin=MARGIN,
        )
        with np.load(ARCHIVE / "seed.npz") as seed:
            anchor = study.measure(seed["field"])
            if anchor is None:
                msg = "Iteration eight failed the mechanical or geometry screen"
                raise ValueError(msg)
            np.testing.assert_allclose(anchor.stress, seed["stress"], rtol=1e-8)
            np.testing.assert_allclose(
                anchor.flow.loaded, seed["loaded"], atol=1e-11, rtol=1e-8
            )
            anchor.quadratic_ratios = seed["quadratic_ratios"]
        ends = {
            goal: branch(study, anchor, goal, steps, output)
            for goal in (*GOALS, "joint")
        }
        strong, joint = ends["compression"], ends["joint"]
        if strong is not None and joint is not None:
            midpoint = study.evaluate((strong + joint) / 2, anchor=anchor)
            if midpoint is not None:
                midpoint.save(output / "blend-1.npz")
                LOGGER.info(
                    "Midpoint stress, min K/L², retention %s",
                    objectives(midpoint.trial),
                )


def verify(path: Path, folder: Path, limits: Limits) -> Path | None:
    """Check both quadratic meshes and recompute the fine-grid objectives."""
    with np.load(path) as saved:
        field = saved["field"]
    LOGGER.info("Step fine measurement %s", path.stem)
    fine = measure(field, 28, 24)
    summary = metrics(fine, limits)
    if not (summary["limits_ok"] and summary["geometry_ok"]):
        return None
    ratios = {}
    with np.load(ARCHIVE / "reference.npz") as original:
        for key, sheet in (("q24", pt.mesh_field(field, 24)), ("q28", fine.sheet)):
            LOGGER.info("Step quadratic check %s on %s", path.stem, key)
            ratios[key] = quadratic_moduli(sheet) / moduli(original[key])
            if not np.all(ratios[key][PROTECTED] >= 1 + MARGIN):
                return None
    target = folder / f"{path.stem}.npz"
    fine.save(target)
    with np.load(target) as saved:
        results = dict(saved)
    np.savez_compressed(target, **results, **ratios)
    return target


def check(paths: list[Path], folder: Path) -> None:
    """Reject failed candidates before ranking against the fine baseline."""
    with np.load(DATA / "reference.npz") as original:
        limits = Limits(
            float(original["volume"]), original["tensor"], ml.WITH_SHEAR, MARGIN
        )
    accepted = [ARCHIVE / "baseline.npz"]
    if len({path.stem for path in [*accepted, *paths]}) != len(paths) + 1:
        msg = "Give each candidate a unique name distinct from baseline"
        raise ValueError(msg)
    for path in paths:
        result = verify(path, folder, limits)
        if result is None:
            LOGGER.info("Rejected %s", path.stem)
        else:
            accepted.append(result)
    report(accepted)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("skfem").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New results directory"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--steps", type=int, default=4, help="Maximum moves per branch")
    mode.add_argument("--verify", nargs="+", type=Path, help="Recheck saved candidates")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    fd.ModelingSpace("3D")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.verify:
        check(args.verify, args.output)
    else:
        search(args.output, args.steps)
