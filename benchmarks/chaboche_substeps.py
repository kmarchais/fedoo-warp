"""Compare strain substeps and global refinement on the 3D shear reversal."""

import argparse
import gc
import logging
from statistics import median

import fedoo as fd
import numpy as np
import simcoon_warp as sw

from benchmarks.simcoon_linear import time_solve
from examples.simcoon_chaboche import PROPS, reversal

# Keep all four corners of the loading path.
CASES: tuple[tuple[int, float | None], ...] = (
    (4, None),
    (4, 0.008),
    (4, 0.004),
    (4, 0.002),
    (8, None),
    (16, None),
    (8, 0.004),
)


def solve(
    cells: int, steps: int, limit: float | None
) -> tuple[float, list[np.ndarray]]:
    """Return displacement, stress, equivalent plastic strain, dissipation and force."""
    gc.collect()
    fd.Assembly.delete_memory()
    update = sw.umat if limit is None else sw.SubsteppedChaboche(limit)
    law = fd.constitutivelaw.Simcoon("EPCHA", PROPS, tangent_mode=2, umat=update)
    seconds, fields = time_solve(reversal(law, cells + 1), resident=True, steps=steps)
    displacement, stress, state, work, force = fields
    return seconds, [displacement, stress, state[1], work[3], force]


def errors(fields: list[np.ndarray], reference: list[np.ndarray]) -> np.ndarray:
    """Normalize each final peak absolute difference by that field's reference peak."""
    result = np.array([
        np.max(abs(value - exact)) / np.max(abs(exact))
        for value, exact in zip(fields, reference, strict=True)
    ])
    if not np.isfinite(result).all():
        msg = "Invalid field or zero reference peak"
        raise ValueError(msg)
    return result


def compare(cells: int, repeats: int) -> None:
    """Rotate case order after warm-up and report worst field errors across repeats."""
    logger = logging.getLogger(__name__)
    solve(3, 4, None)
    solve(3, 4, 0.004)
    _, reference = solve(cells, 128, None)
    logger.info("Peak relative errors vs 128 steps (u, stress, p, dissipation, force)")
    logger.info("64 steps %s", errors(solve(cells, 64, None)[1], reference))
    samples: dict[tuple[int, float | None], list[float]] = {case: [] for case in CASES}
    worst = {case: np.zeros(len(reference)) for case in CASES}
    for repeat in range(repeats):
        offset = repeat % len(CASES)
        for case in CASES[offset:] + CASES[:offset]:
            seconds, fields = solve(cells, *case)
            samples[case].append(seconds)
            worst[case] = np.maximum(worst[case], errors(fields, reference))
    for case, times in samples.items():
        logger.info(
            "%d steps, limit %s, median %.4f s, errors %s",
            *case,
            median(times),
            worst[case],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16, help="Hex8 cells per edge")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.cells <= 0 or args.repeats <= 0:
        parser.error("cells and repeats must be positive")
    compare(args.cells, args.repeats)
