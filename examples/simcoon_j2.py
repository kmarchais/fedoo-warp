"""Run two Fedoo problems with a Warp material batch and resident Newton solver."""

import logging

import fedoo as fd
import numpy as np
import simcoon_warp as sw


def plate(law: fd.constitutivelaw.Simcoon) -> fd.problem.NonLinear:
    """Stretch a plane-strain Tri3 plate with linear hardening."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(33, 33, elm_type="tri3")
    weak_form = fd.weakform.StressEquilibrium(law)
    problem = fd.problem.NonLinear(fd.Assembly.create(weak_form, mesh, n_elm_gp=1))
    problem.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    problem.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.0015)
    return problem


def cube(
    law: fd.constitutivelaw.Simcoon,
    nodes: int = 5,
    *,
    load: tuple[float, float, float] = (0.006, 0.002, 0.0),
) -> fd.problem.NonLinear:
    """Shear a Hex8 cube with the supplied material."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=nodes, ny=nodes, nz=nodes, elm_type="hex8")
    weak_form = fd.weakform.StressEquilibrium(law)
    problem = fd.problem.NonLinear(fd.Assembly.create(weak_form, mesh))
    problem.bc.add("Dirichlet", mesh.node_sets["bottom"], "Disp", 0.0)
    problem.bc.add("Dirichlet", mesh.node_sets["top"], "Disp", list(load))
    return problem


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    for model, exponent in ((plate, 1.0), (cube, 0.5)):
        props = [210000.0, 0.3, 0.0, 250.0, 1000.0, exponent]
        law = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2, umat=sw.umat)
        problem = model(law)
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
            "%s peak equivalent plastic strain %.6f",
            model.__name__,
            plastic_strain.max(),
        )
