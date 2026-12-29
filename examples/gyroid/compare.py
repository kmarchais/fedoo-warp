"""Compare saved measurements with NumPy alone."""

import logging
import sys
from pathlib import Path

from examples.design import load_trials

LOGGER = logging.getLogger(__name__)
DATA = Path(__file__).with_name("data")


def compare(paths: list[Path]) -> None:
    """Print the weighted stress and the worst loaded permeability and retention."""
    trials = load_trials(paths)
    LOGGER.info(
        "%-16s %12s %14s %12s", "Design", "Stress (MPa)", "Min K/L²", "Retained"
    )
    for path, trial in zip(paths, trials, strict=True):
        LOGGER.info(
            "%-16s %12.4f %14.8f %11.5f%%",
            path.stem,
            trial.stress,
            trial.flow.capacity.min(),
            100 * trial.flow.worst,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = [Path(name) for name in sys.argv[1:]]
    compare(
        files or [DATA / f"{name}.npz" for name in ("reference", "start", "step-2")]
    )
