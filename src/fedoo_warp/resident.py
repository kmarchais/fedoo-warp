"""An external static assembly using Fedoo's ordinary increment and output hooks."""

from __future__ import annotations

from collections import UserDict
from functools import partial
from typing import Any, Literal, Never, Self, cast
from weakref import WeakSet

import numpy as np
from fedoo.core.base import AssemblyBase
from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

from ._typing import override
from .backend import (
    DeviceStatev,
    WarpPlaneExecutionBackend,
    _VerifiedTrial,
    verified_solver,
)


class _Fields(UserDict[str, object]):
    """Live output fields. Only load quantities requested by Fedoo or Python."""

    @override
    def __getitem__(self, key: str) -> object:
        value = self.data[key]
        if isinstance(value, partial):
            value = value()
            # A temporary Statev[1] view should not force all eight rows to
            # be copied at the next increment. Retained views detach instead.
            if not isinstance(value, DeviceStatev):
                self.data[key] = value
        return value

    @override
    def copy(self) -> Self:
        """Resolve lazy fields before copying the mapping."""
        return type(self)(dict(self))


class _ResidentAssembly(AssemblyBase):
    """Provide internal forces to Fedoo without assembling a tangent on the host."""

    def __init__(self, trial: _VerifiedTrial) -> None:
        self.trial = trial
        self.source = trial.backend.assembly
        super().__init__(space=self.source.space)
        self.mesh = self.source.mesh
        self.committed = np.zeros(trial.backend.problem.n_dof)
        self.global_vector = self.committed
        self.pending = False
        self.views = WeakSet()

    def __getattr__(self, name: str) -> object:
        # Fedoo output reads the original mesh, field labels and interpolation.
        return getattr(self.source, name)

    @override
    def initialize(self, pb: Any) -> None:
        """Clear the load history and constraints for a new solve."""
        assembly = self.source
        assembly.weakform.initialize(assembly, pb)
        # A zero placeholder would give incorrect output after a nonzero step.
        assembly.sv.pop("DispGradient", None)
        assembly.sv = _Fields(assembly.sv)
        for label, component in getattr(
            assembly.weakform.constitutivelaw, "statev_label", {}
        ).items():
            assembly.sv_component[label] = ("Statev", component)
        assembly.sv_start = _Fields(assembly.sv.data)

    @override
    def assemble_global_mat(self, compute: str = "all") -> Never:  # ruff: ignore[unused-self]  # Fedoo callback.
        msg = "The resident solver has no assembled host stiffness"
        raise RuntimeError(msg)

    def __call__(
        self, problem: Any, limit: int, tolerance: float
    ) -> tuple[np.ndarray | None, int]:
        if problem.assembly is not self:
            msg = "Resident assembly is no longer active"
            raise ValueError(msg)
        for view in self.views:
            view.detach()
        self.views.clear()
        displacement, count = self.trial(problem, limit, tolerance)
        self.pending = displacement is not None
        return displacement, count

    @override
    def update(self, pb: Any, compute: str = "all") -> None:
        """Update stress and tangent from the current strain field."""
        if not self.pending or compute != "vector":
            msg = "Resident updates require a trial and vector-only assembly"
            raise RuntimeError(msg)
        backend = self.trial.backend
        forces = (
            backend.engine.download_fint()
            if isinstance(backend, WarpPlaneExecutionBackend)
            else backend.engine.download_fint_flat()
        )
        if forces.shape != self.committed.shape or not np.isfinite(forces).all():
            msg = "Invalid trial internal forces"
            raise ValueError(msg)
        self.global_vector = -forces

    def _stress(self) -> StressTensorList:
        backend = self.trial.backend
        if isinstance(backend, WarpPlaneExecutionBackend):
            stress = np.empty((6, backend.n_elem))
            backend.engine.download_stress6_into(stress)
        else:
            stress = backend.engine.download_stress()
        return StressTensorList(stress)

    def _strain(self) -> StrainTensorList:
        backend = self.trial.backend
        return StrainTensorList(
            backend.engine.download_strain6()
            if isinstance(backend, WarpPlaneExecutionBackend)
            else backend.engine.download_strain()
        )

    def _state(self) -> DeviceStatev:
        backend = self.trial.backend
        if not isinstance(backend, WarpPlaneExecutionBackend):
            msg = "Only plane elements expose a lazy plastic state"
            raise TypeError(msg)
        engine = backend.engine
        view = DeviceStatev(backend.n_elem, engine.download_p, engine.download_state5)
        self.views.add(view)
        return view

    def _pk2(self) -> StressTensorList:
        return cast(
            "StressTensorList",
            self.source.sv["Stress"].cauchy_to_pk2(self.source.sv["F"]),
        )

    def commit(self, problem: Any) -> None:
        """Accept the current trial as the starting state for the next increment."""
        if not self.pending or self.global_vector is None:
            msg = "No resident trial to commit"
            raise RuntimeError(msg)
        backend = self.trial.backend
        engine = backend.engine
        fields = {"Stress": partial(self._stress), "Strain": partial(self._strain)}
        if isinstance(backend, WarpPlaneExecutionBackend):
            if not backend.is_eliso:
                fields["Statev"] = partial(self._state)
        else:
            # Simcoon exposes one state row and four work rows even for ELISO.
            fields["Statev"] = partial(engine.download_statev)
            if backend.law_name == "NEOHC":
                fields["F"] = partial(engine.download_F)
                fields["PK2"] = partial(self._pk2)
        if "Statev" in fields:
            fields["Wm"] = partial(engine.download_wm)
        self.trial.commit(problem)
        self.source.sv.update(fields)
        self.source.sv_start.update(fields)
        self.committed = self.global_vector
        self.pending = False

    @override
    def to_start(self, pb: Any) -> None:
        self.global_vector = self.committed

    def rollback(self, problem: Any) -> None:
        """Discard the trial and retain the last converged state."""
        self.trial.rollback(problem)
        self.pending = False
        self.to_start(problem)

    @override
    def reset(self) -> None:
        for view in self.views:
            view.detach()
        self.source.reset()
        self.trial.backend.problem.change_assembly(self.source, update=False)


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
