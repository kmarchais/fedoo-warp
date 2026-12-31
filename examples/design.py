"""NumPy-only design rules for periodic cells.

The evaluator owns the geometry, material and solvers. It returns a Trial
only after checking the refitted geometry and mechanical limits. Search and
selection can also run on saved measurements without those dependencies.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np

T = TypeVar("T")
AXES = 3
HISTORY_RANK = 4
VOIGT_SIZE = 6


def moduli(tensor: np.ndarray) -> np.ndarray:
    """Young and shear moduli in xx, yy, zz, xy, xz, yz engineering order."""
    if tensor.shape != (VOIGT_SIZE, VOIGT_SIZE) or not np.isfinite(tensor).all():
        msg = "Expected a finite 6 by 6 stiffness tensor"
        raise ValueError(msg)
    return 1 / np.diag(np.linalg.inv(tensor))


@dataclass(frozen=True)
class Limits:
    """Solid budget and individual modulus floors for the selected directions."""

    volume: float
    tensor: np.ndarray
    protected: tuple[int, ...]
    margin: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.margin) or self.margin < 0:
            msg = "The stiffness margin must be finite and nonnegative"
            raise ValueError(msg)

    def accepts(self, volume: float, tensor: np.ndarray) -> bool:
        """Check each floor separately against its reference modulus."""
        selected = list(self.protected)
        return bool(
            0 < volume <= self.volume
            and np.all(
                moduli(tensor)[selected]
                >= (1 + self.margin) * moduli(self.tensor)[selected]
            )
        )


def frontier(items: Iterable[T], score: Callable[[T], np.ndarray]) -> list[T]:
    """Keep the non-dominated items, maximizing every column independently."""
    points = list(items)
    if not points:
        return []
    scores = np.stack([score(p) for p in points])
    if not np.all(np.isfinite(scores)):
        msg = "Nonfinite objective"
        raise ValueError(msg)
    result = []
    for item, row in zip(points, scores, strict=True):
        dominated = np.all(scores >= row, axis=1) & np.any(scores > row, axis=1)
        if not dominated.any():
            result.append(item)
    return result


@dataclass
class Transport:
    """Full permeability tensors, indexed by load axis, then strain step.

    All tensors use the same physical units and the current total cell volume.
    Retention is relative to each design's own unloaded tensor.
    """

    unloaded: np.ndarray
    loaded: np.ndarray

    def __post_init__(self) -> None:
        matrix = (AXES, AXES)
        if (
            self.unloaded.shape != matrix
            or self.loaded.ndim != HISTORY_RANK
            or self.loaded.shape[0] != AXES
            or not self.loaded.shape[1]
            or self.loaded.shape[2:] != matrix
        ):
            msg = "Expected (3,3) and (3,steps,3,3) permeability tensors"
            raise ValueError(msg)
        for k in (self.unloaded, self.loaded):
            if not np.isfinite(k).all() or not np.allclose(
                k, k.swapaxes(-1, -2), rtol=1.0e-6, atol=1.0e-11
            ):
                msg = "Expected finite, reciprocal permeability"
                raise ValueError(msg)
            np.linalg.cholesky((k + k.swapaxes(-1, -2)) / 2)

    @property
    def axial(self) -> np.ndarray:
        """Axial permeability for every load, step and flow direction."""
        return np.diagonal(self.loaded, axis1=-2, axis2=-1)

    @property
    def retention(self) -> np.ndarray:
        """Ratio to the pre-load value in the same flow direction."""
        return self.axial / np.diag(self.unloaded)

    @property
    def worst(self) -> float:
        """Minimum over every load, step and flow direction."""
        return float(self.retention.min())

    @property
    def capacity(self) -> np.ndarray:
        """Lowest absolute permeability in each direction during the tests."""
        return self.axial.min(axis=(0, 1))


@dataclass
class Trial:
    """A mechanically admissible field and measurements in one common load program."""

    field: np.ndarray
    stress: float
    flow: Transport

    def __post_init__(self) -> None:
        if not np.isfinite(self.stress) or not np.isfinite(self.field).all():
            msg = "Expected finite field and stress"
            raise ValueError(msg)

    @property
    def objectives(self) -> np.ndarray:
        """Compression, worst retention and the three minimum absolute flows."""
        return np.r_[self.stress, self.flow.worst, self.flow.capacity]


def load_trials(paths: Iterable[Path]) -> list[Trial]:
    """Re-rank accepted measurements from one discretization and load program."""
    trials = []
    program = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            depths, weights = data["compression"], data["weights"]
            stress = data["stress"]
            flow = Transport(data["darcy"], data["loaded"])
            if (
                depths.shape != (flow.loaded.shape[1],)
                or weights.shape != (AXES,)
                or stress.shape != flow.loaded.shape[:2]
            ):
                msg = "Inconsistent flow and stress histories"
                raise ValueError(msg)
            if (
                not np.isfinite(stress).all()
                or not np.isfinite(depths).all()
                or not np.all(np.diff(np.r_[0, depths]) > 0)
                or not np.all(weights >= 0)
                or not np.isclose(weights.sum(), 1)
            ):
                msg = "Invalid compression program"
                raise ValueError(msg)
            key = (
                tuple(depths),
                tuple(weights),
                int(data["solid_cells"]),
                int(data["fluid_cells"]),
            )
            if program is not None and key != program:
                msg = "Different loading or mesh resolutions"
                raise ValueError(msg)
            program = key
            trials.append(Trial(data["field"], float(weights @ stress[:, -1]), flow))
    return trials


def strongest_retention(trials: Iterable[Trial], minimum: float) -> Trial:
    """Maximize worst retention subject to a weighted compression floor."""
    feasible = [t for t in trials if t.stress >= minimum]
    if not feasible:
        msg = "No design reaches the requested compression"
        raise ValueError(msg)
    if len({t.flow.loaded.shape for t in feasible}) > 1:
        msg = "Mismatched load histories"
        raise ValueError(msg)
    return max(feasible, key=lambda t: (t.flow.worst, min(t.flow.capacity), t.stress))


def search(
    strong: Trial,
    open_cell: Trial,
    minimum: float,
    evaluate: Callable[[np.ndarray], Trial | None],
    steps: int,
) -> list[Trial]:
    """Test blends between two compatible level sets around a stress limit.

    The callback refits the solid volume, rejects infeasible geometries and
    measures both physics. Interpolation only selects a new trial. Stop if
    the other end cannot improve the worst retention. This local search
    makes no guarantee of monotonicity or global optimality.
    """
    if not open_cell.stress < minimum <= strong.stress:
        msg = "The endpoint stresses must bracket the compression floor"
        raise ValueError(msg)
    if strong.flow.loaded.shape != open_cell.flow.loaded.shape:
        msg = "Mismatched load histories"
        raise ValueError(msg)
    if strong.field.shape != open_cell.field.shape or steps < 0:
        msg = "Expected matching control lattices and a nonnegative step count"
        raise ValueError(msg)
    trials = [strong, open_cell]
    for _ in range(steps):
        if open_cell.flow.worst <= strongest_retention(trials, minimum).flow.worst:
            break
        # Back off the predicted crossing to leave room for remeshing.
        blend = 0.9 * (strong.stress - minimum) / (strong.stress - open_cell.stress)
        if blend <= 0:
            break
        field = strong.field + blend * (open_cell.field - strong.field)
        trial = evaluate(field)
        if trial is None:
            break
        if (
            trial.field.shape != field.shape
            or trial.flow.loaded.shape != strong.flow.loaded.shape
        ):
            msg = "Incompatible evaluator result"
            raise ValueError(msg)
        trials.append(trial)
        if trial.stress >= minimum:
            strong = trial
        else:
            open_cell = trial
    return trials
