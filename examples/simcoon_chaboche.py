"""Reverse the shear direction on a Hex8 cube with Chaboche hardening."""

import logging

import fedoo as fd
import numpy as np
import simcoon_warp as sw

# E, nu, thermal expansion, yield stress, Voce Q and b, two (C, D) pairs.
PROPS = [70000.0, 0.3, 0.0, 200.0, 100.0, 10.0, 5000.0, 50.0, 2000.0, 20.0]


def reversal(law: fd.constitutivelaw.Simcoon, nodes: int = 5) -> fd.problem.NonLinear:
    """Shear the top face along x, turn towards y and reverse."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=nodes, ny=nodes, nz=nodes, elm_type="hex8")
    weak_form = fd.weakform.StressEquilibrium(law)
    problem = fd.problem.NonLinear(fd.Assembly.create(weak_form, mesh))
    problem.bc.add("Dirichlet", mesh.node_sets["bottom"], "Disp", 0.0)
    top = mesh.node_sets["top"]
    times = [0.0, 0.25, 0.5, 0.75, 1.0]
    problem.bc.add(
        "Dirichlet",
        top,
        "DispX",
        0.012,
        time_func=lambda t: np.interp(t, times, [0, 1, 1, -1, 0]),
    )
    problem.bc.add(
        "Dirichlet",
        top,
        "DispY",
        0.008,
        time_func=lambda t: np.interp(t, times, [0, 0, 1, 0, -1]),
    )
    problem.bc.add("Dirichlet", top, "DispZ", 0.0)
    return problem


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    law = fd.constitutivelaw.Simcoon("EPCHA", PROPS, tangent_mode=2, umat=sw.umat)
    problem = reversal(law)
    problem.set_nr_criterion("Force")
    problem.nlsolve(
        dt=0.25,
        tmax=1.0,
        tol_nr=1e-8,
        max_subiter=30,
        update_dt=False,
        increment_solver="wp_newton",
    )
    plastic_strain = np.asarray(problem.assembly.sv["Statev"])[1]
    logging.getLogger(__name__).info(
        "Peak equivalent plastic strain %.6f", plastic_strain.max()
    )
