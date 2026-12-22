"""An external static assembly using Fedoo's ordinary increment and output hooks."""

from collections import UserDict
from functools import partial
from typing import Any, Literal
from weakref import WeakSet

import numpy as np
from fedoo.core.base import AssemblyBase
from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

from .backend import DeviceStatev, WarpPlaneExecutionBackend, verified_solver


class _Fields(UserDict):
    """Live output fields. Only load quantities requested by Fedoo or Python."""

    def __getitem__(self, key):
        value = self.data[key]
        if isinstance(value, partial):
            value = value()
            # A temporary Statev[1] view should not force all eight rows to
            # be copied at the next increment. Retained views detach instead.
            if not isinstance(value, DeviceStatev):
                self.data[key] = value
        return value

    def copy(self):
        return dict(self)


class _ResidentAssembly(AssemblyBase):
    """Provide internal forces to Fedoo without assembling a tangent on the host."""

    def __init__(self, trial):
        self.trial = trial
        self.source = trial.backend.assembly
        super().__init__(space=self.source.space)
        self.mesh = self.source.mesh
        self.plane = isinstance(trial.backend, WarpPlaneExecutionBackend)
        self.committed = np.zeros(trial.backend.problem.n_dof)
        self.global_vector = self.committed
        self.pending = False
        self.views = WeakSet()

    def __getattr__(self, name):
        # Fedoo output reads the original mesh, field labels and interpolation.
        return getattr(self.source, name)

    def initialize(self, pb):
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

    def assemble_global_mat(self, compute="all"):
        raise RuntimeError("The resident solver has no assembled host stiffness")

    def __call__(self, problem, limit, tolerance):
        if problem.assembly is not self:
            raise ValueError("Resident assembly is no longer active")
        for view in self.views:
            view.detach()
        self.views.clear()
        displacement, count = self.trial(problem, limit, tolerance)
        self.pending = displacement is not None
        return displacement, count

    def update(self, pb, compute="all"):
        if not self.pending or compute != "vector":
            raise RuntimeError(
                "Resident updates require a trial and vector-only assembly"
            )
        engine = self.trial.backend.engine
        forces = engine.download_fint() if self.plane else engine.download_fint_flat()
        if forces.shape != self.committed.shape or not np.isfinite(forces).all():
            raise ValueError("Invalid trial internal forces")
        self.global_vector = -forces

    def _stress(self):
        backend = self.trial.backend
        if self.plane:
            stress = np.empty((6, backend.n_elem))
            backend.engine.download_stress6_into(stress)
        else:
            stress = backend.engine.download_stress()
        return StressTensorList(stress)

    def _strain(self):
        engine = self.trial.backend.engine
        return StrainTensorList(
            engine.download_strain6() if self.plane else engine.download_strain()
        )

    def _state(self):
        backend = self.trial.backend
        engine = backend.engine
        view = DeviceStatev(backend.n_elem, engine.download_p, engine.download_state5)
        self.views.add(view)
        return view

    def _pk2(self):
        return self.source.sv["Stress"].cauchy_to_pk2(self.source.sv["F"])

    def commit(self, problem):
        if not self.pending or self.global_vector is None:
            raise RuntimeError("No resident trial to commit")
        backend = self.trial.backend
        engine = backend.engine
        fields = {"Stress": partial(self._stress), "Strain": partial(self._strain)}
        if self.plane:
            if not backend.is_eliso:
                fields["Statev"] = partial(self._state)
        else:
            if backend.law_name != "ELISO":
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

    def to_start(self, pb):
        self.global_vector = self.committed

    def rollback(self, problem):
        self.trial.rollback(problem)
        self.pending = False
        self.to_start(problem)

    def reset(self):
        for view in self.views:
            view.detach()
        self.source.reset()
        self.trial.backend.problem.change_assembly(self.source, update=False)


def resident_solver(
    problem: Any,
    *,
    device: str = "cuda:0",
    fallback: Literal["raise", "cpu"] = "raise",
):
    """Install a Warp assembly on a fresh problem and return its increment solver.

    Fedoo checks the displacement constraints and projected force residual using
    Warp's internal forces. Use verified_solver for independent CPU material checks.
    Reset the problem before switching back to ordinary CPU assembly.
    """
    trial = verified_solver(problem, device=device, fallback=fallback)
    if trial is None:
        return None
    assembly = _ResidentAssembly(trial)
    problem.change_assembly(assembly, update=False)
    return assembly
