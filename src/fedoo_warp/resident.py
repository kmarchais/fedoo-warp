"""An external static assembly using Fedoo's ordinary increment and output hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from fedoo.core.increment import FieldLoader, IncrementAssembly

from ._typing import override
from .backend import WarpPlaneExecutionBackend, _VerifiedTrial, verified_solver

if TYPE_CHECKING:
    import numpy as np


class _ResidentAssembly(IncrementAssembly):
    """Expose device forces and history to Fedoo's checked increment solver."""

    def __init__(self, trial: _VerifiedTrial) -> None:
        self.trial = trial
        super().__init__(trial.backend.problem)

    @override
    def solve_trial(
        self, pb: Any, limit: int, tolerance: float
    ) -> tuple[np.ndarray | None, int]:
        """Advance the Warp trial without committing it."""
        return self.trial(pb, limit, tolerance)

    @override
    def internal_force(self) -> np.ndarray:
        """Return the trial force for the independent Fedoo residual check."""
        return self.trial.backend.internal_force()

    @override
    def accept(self, pb: Any) -> dict[str, FieldLoader]:
        """Publish accepted fields, retaining only user-held plane state views."""
        backend = self.trial.backend
        plane = isinstance(backend, WarpPlaneExecutionBackend)
        fields = {
            key: FieldLoader(load, cache=not (plane and key == "Statev"))
            for key, load in backend.output_fields().items()
        }
        self.trial.commit(pb)
        return fields

    @override
    def rollback(self, pb: Any) -> None:
        """Discard the device trial and restore the last internal force."""
        self.trial.rollback(pb)
        super().rollback(pb)

    @override
    def reset(self) -> None:
        """Detach retained state before releasing the solver."""
        self.trial.backend.detach_views()
        super().reset()


def resident_solver(
    problem: Any,
    *,
    device: str = "cuda:0",
    fallback: Literal["raise", "cpu"] = "raise",
    mixed_precision: bool = False,
) -> _ResidentAssembly | None:
    """Install a Warp assembly on a fresh problem and return its increment solver.

    Fedoo checks the displacement constraints and projected force residual using
    Warp's internal forces. Use verified_solver for independent CPU material checks.
    Reset the problem before switching back to ordinary CPU assembly.
    """
    trial = verified_solver(
        problem, device=device, fallback=fallback, mixed_precision=mixed_precision
    )
    if trial is None:
        return None
    assembly = _ResidentAssembly(trial)
    problem.change_assembly(assembly, update=False)
    return assembly


def newton_solver(
    problem: Any,
    *,
    device: str = "cuda:0",
    verify: Literal["device", "cpu"] = "device",
    fallback: Literal["raise", "cpu"] = "raise",
    mixed_precision: bool = False,
) -> _ResidentAssembly | _VerifiedTrial | None:
    """Build wp_newton using device internal forces or a CPU material check."""
    if verify == "device":
        return resident_solver(
            problem, device=device, fallback=fallback, mixed_precision=mixed_precision
        )
    if verify == "cpu":
        return verified_solver(
            problem, device=device, fallback=fallback, mixed_precision=mixed_precision
        )
    msg = "verify must be 'device' or 'cpu'"
    raise ValueError(msg)
