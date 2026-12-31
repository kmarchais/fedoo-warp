"""Compare CPU, batch-only and resident Fedoo runs on the same Hex8 mesh."""

import argparse
import gc
import logging
from statistics import median
from time import perf_counter

import fedoo as fd
import numpy as np
import simcoon_warp as sw
import warp as wp
from fedoo.core.increment import IncrementAssembly

from examples.simcoon_chaboche import PROPS as CHABOCHE
from examples.simcoon_j2 import cube
from examples.simcoon_linear import MATERIALS

PROPERTIES = {**MATERIALS, "EPCHA": CHABOCHE}
MAX_FIELD_ERROR = 1e-6


def solve(name: str, cells: int, mode: str) -> tuple[float, list[np.ndarray]]:
    """Time the solve through the final field downloads, excluding meshing."""
    gc.collect()
    fd.Assembly.delete_memory()
    resident = mode in {"resident", "combined"}
    batch = mode in {"batch", "combined"}
    law = fd.constitutivelaw.Simcoon(
        name, PROPERTIES[name], tangent_mode=2, umat=sw.umat if batch else None
    )
    problem = (
        cube(law, cells + 1, load=(0.02, 0.01, 0.0))
        if name == "EPCHA"
        else cube(law, cells + 1)
    )
    return time_solve(problem, resident=resident)


def time_solve(
    problem: fd.problem.NonLinear, *, resident: bool, steps: int = 4
) -> tuple[float, list[np.ndarray]]:
    """Include the final field downloads and check that all loads were applied."""
    problem.set_nr_criterion("Force")
    wp.synchronize()
    start = perf_counter()
    problem.nlsolve(
        dt=1.0 / steps,
        tmax=1.0,
        tol_nr=1e-8,
        max_subiter=30,
        update_dt=False,
        print_info=0,
        increment_solver="wp_newton" if resident else None,
    )
    fields = problem.assembly.sv
    outputs = [
        np.array(value)
        for value in (
            problem.get_disp(),
            fields["Stress"],
            fields["Statev"],
            fields["Wm"],
            problem.get_ext_forces(),
        )
    ]
    wp.synchronize()
    elapsed = perf_counter() - start
    if isinstance(problem.assembly, IncrementAssembly) != resident or problem.time < 1:
        msg = "Unexpected solver or incomplete load history"
        raise RuntimeError(msg)
    return elapsed, outputs


def compare(name: str, cells: int, *, include_batch: bool) -> None:
    """Rotate execution order and compare every final field to CPU Simcoon."""
    logger = logging.getLogger(__name__)
    modes = ["cpu", "resident", "combined"]
    if include_batch:
        modes.append("batch")
    times: dict[str, list[float]] = {mode: [] for mode in modes}
    errors = dict.fromkeys(modes, 0.0)
    for mode in modes:
        solve(name, 3, mode)
    reference = None
    for offset in range(len(modes)):
        for mode in modes[offset:] + modes[:offset]:
            seconds, fields = solve(name, cells, mode)
            times[mode].append(seconds)
            if reference is None:
                reference = fields
            for value, expected in zip(fields, reference, strict=True):
                scale = max(float(np.max(abs(expected))), 1e-12)
                difference = float(np.max(abs(value - expected))) / scale
                if not np.isfinite(difference) or difference > MAX_FIELD_ERROR:
                    msg = f"{mode} field error {difference}"
                    raise ValueError(msg)
                errors[mode] = max(errors[mode], difference)
            logger.info(
                "%s %s %.6f s, max error %.3e", name, mode, seconds, errors[mode]
            )
    for mode, samples in times.items():
        logger.info(
            "%s %s median %.6f s, %.2fx, max error %.3e",
            name,
            mode,
            median(samples),
            median(times["cpu"]) / median(samples),
            errors[mode],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16, help="Hex8 cells per edge")
    parser.add_argument("--material", choices=PROPERTIES)
    parser.add_argument("--include-batch", action="store_true")
    args = parser.parse_args()
    for material in [args.material] if args.material else MATERIALS:
        compare(material, args.cells, include_batch=args.include_batch)
