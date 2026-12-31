"""An external static assembly using Fedoo's ordinary increment and output hooks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

from fedoo.core.increment import FieldLoader, IncrementAssembly

from ._typing import override
from .backend import WarpPlaneExecutionBackend, _VerifiedTrial, verified_solver

if TYPE_CHECKING:
    import numpy as np


# Older Fedoo releases require the plugin to install and commit its own assembly.
_HOST_FINALIZES = hasattr(IncrementAssembly, "finalize_accept")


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
        if not _HOST_FINALIZES:
            self.trial.commit(pb)
        return fields

    @override
    def finalize_accept(self, pb: Any) -> None:
        """Promote device history only after Fedoo publishes all fields."""
        self.trial.commit(pb)

    def validate_reuse(self, problem: Any) -> None:
        """Check mesh and material dependencies before a new load stage."""
        self.trial.validate_reuse(problem)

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
    aggregate_size: float | None = None,
) -> _ResidentAssembly | None:
    """Install a Warp assembly on a fresh problem and return its increment solver.

    Fedoo checks the displacement constraints and projected force residual using
    Warp's internal forces. Use verified_solver for independent CPU material checks.
    Set aggregate_size in mesh units for two-level mixed Tet4 preconditioning.
    Reset the problem before switching back to ordinary CPU assembly.
    """
    assembly = _build_resident(
        problem,
        device=device,
        fallback=fallback,
        mixed_precision=mixed_precision,
        aggregate_size=aggregate_size,
    )
    if assembly is not None:
        problem.change_assembly(assembly, update=False)
    return assembly


def _build_resident(
    problem: Any,
    *,
    device: str,
    fallback: Literal["raise", "cpu"],
    mixed_precision: bool,
    aggregate_size: float | None,
) -> _ResidentAssembly | None:
    if aggregate_size is not None and (
        not mixed_precision
        or not math.isfinite(aggregate_size)
        or aggregate_size <= 0
        or problem.assembly.mesh.elm_type != "tet4"
    ):
        msg = "aggregate_size requires a positive length and mixed Tet4"
        raise ValueError(msg)
    trial = verified_solver(
        problem, device=device, fallback=fallback, mixed_precision=mixed_precision
    )
    if trial is None:
        return None
    if aggregate_size is not None:
        if isinstance(trial.backend, WarpPlaneExecutionBackend):
            msg = "Aggregate preconditioning requires a solid"
            raise ValueError(msg)
        trial.backend.engine.aggregation = (trial.backend.mesh.nodes, aggregate_size)
    return _ResidentAssembly(trial)


def newton_solver(  # ruff: ignore[too-many-parameters] - Fedoo forwards named solver options.
    problem: Any,
    *,
    device: str = "cuda:0",
    verify: Literal["device", "cpu"] = "device",
    fallback: Literal["raise", "cpu"] = "raise",
    mixed_precision: bool = False,
    aggregate_size: float | None = None,
) -> _ResidentAssembly | _VerifiedTrial | None:
    """Build wp_newton using device internal forces or a CPU material check."""
    if aggregate_size is not None and verify != "device":
        msg = "aggregate_size requires device verification"
        raise ValueError(msg)
    if verify == "device":
        build = _build_resident if _HOST_FINALIZES else resident_solver
        return build(
            problem,
            device=device,
            fallback=fallback,
            mixed_precision=mixed_precision,
            aggregate_size=aggregate_size,
        )
    if verify == "cpu":
        return verified_solver(
            problem, device=device, fallback=fallback, mixed_precision=mixed_precision
        )
    msg = "verify must be 'device' or 'cpu'"
    raise ValueError(msg)
