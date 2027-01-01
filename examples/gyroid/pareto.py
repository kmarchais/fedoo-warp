"""Rank the measured gyroids without loading a solver or requiring a GPU."""

import logging
from pathlib import Path

import numpy as np

from examples.design import Trial, frontier, load_trials
from examples.gyroid.compare import DATA

ARCHIVE = DATA / "pareto"
BASELINE = "baseline"
NAMES = (
    BASELINE,
    "retention-3",
    "retention-4",
    "permeability-3",
    "joint-3",
    "compression-4",
    "blend-1",
)
PROTECTED = [0, 1, 3, 4, 5]  # Ex, Ey, Gxy, Gxz, Gyz
MARGIN = 0.0005
LOGGER = logging.getLogger(__name__)


def objectives(trial: Trial) -> np.ndarray:
    """Maximize weighted stress, worst loaded permeability and worst retention."""
    return np.array([trial.stress, trial.flow.capacity.min(), trial.flow.worst])


def verified(path: Path) -> bool:
    """Require the quadratic stiffness floor on both solid grids."""
    with np.load(path) as data:
        return all(
            grid in data
            and np.isfinite(data[grid][PROTECTED]).all()
            and np.all(data[grid][PROTECTED] >= 1 + MARGIN)
            for grid in ("q24", "q28")
        )


def finalists(paths: list[Path]) -> dict[str, Trial]:
    """Filter the remeasured candidates before testing for dominance."""
    if len({path.stem for path in paths}) != len(paths):
        msg = "Each design needs a unique name"
        raise ValueError(msg)
    valid = [path for path in paths if verified(path)]
    trials = dict(zip([p.stem for p in valid], load_trials(valid), strict=True))
    names = frontier(trials, lambda name: objectives(trials[name]))
    return {name: trials[name] for name in names}


def changes(trial: Trial, baseline: Trial) -> np.ndarray:
    """Return relative gains in percent and retention change in percentage points."""
    stress, permeability, retention = objectives(trial)
    original, minimum, retained = objectives(baseline)
    return 100 * np.array([
        stress / original - 1,
        permeability / minimum - 1,
        retention - retained,
    ])


def report(paths: list[Path]) -> None:
    """Report the local Pareto front relative to iteration eight."""
    baseline = load_trials(paths[:1])[0]
    LOGGER.info("Design            Stress     Min K    Retention   Improved K")
    for name, trial in finalists(paths).items():
        stress, permeability, retention = changes(trial, baseline)
        improved = np.count_nonzero(trial.flow.axial > baseline.flow.axial)
        LOGGER.info(
            "%-15s %+7.3f%%  %+7.3f%%   %+7.4f pp     %2d/%d",
            name,
            stress,
            permeability,
            retention,
            improved,
            trial.flow.axial.size,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report([ARCHIVE / f"{name}.npz" for name in NAMES])
