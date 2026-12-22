"""Reference problems for solver tests."""

from __future__ import annotations

import fedoo as fd


def plate(n: int) -> fd.problem.Linear:
    """Build the clamped plate with the requested mesh resolution."""
    fd.ModelingSpace("2Dstress")
    mesh = fd.mesh.rectangle_mesh(n, n)
    law = fd.constitutivelaw.ElasticIsotrop(210000.0, 0.3)
    wf = fd.weakform.StressEquilibrium(law)
    problem = fd.problem.Linear(fd.Assembly.create(wf, mesh))
    problem.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0)
    problem.bc.add("Neumann", mesh.node_sets["right"], "DispY", -1.0 / n)
    return problem
