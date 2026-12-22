"""Prepare a cantilever for explicit time integration."""

from __future__ import annotations

from typing import Any

import numpy as np

from benchmarks.experiments.explicit import Explicit
from benchmarks.experiments.mesh import rectangle_tri3


def case(n: int, device: str, load: float = 500.0) -> tuple[Any, Explicit]:
    """Return a mesh and an explicit solver for the prescribed load."""
    mesh = rectangle_tri3(n, n)
    force = np.zeros((2, len(mesh.nodes)))
    fixed = np.zeros_like(force, dtype=bool)
    fixed[:, mesh.node_sets["left"]] = True
    force[0, mesh.node_sets["right"]] = load / n
    dt = 0.0004 / (n - 1)
    solver = Explicit(
        mesh,
        force,
        fixed,
        young=210000.0,
        poisson=0.3,
        density=1.0,
        dt=dt,
        yield_stress=250.0,
        hardening=1000.0,
        device=device,
    )
    return mesh, solver
