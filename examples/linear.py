"""Check uniaxial tension against Hooke's law on a unit square of unit thickness."""

import argparse
import logging

import fedoo as fd
import numpy as np

import fedoo_warp as fw


def tension(*, device: str, reuse: bool = False) -> list[float]:
    """Compare two tractions on the same plane-stress stiffness matrix."""
    fd.ModelingSpace("2Dstress")
    mesh = fd.mesh.rectangle_mesh(21, 21, elm_type="quad4")
    young, poisson = 210000.0, 0.3  # MPa, dimensionless
    law = fd.constitutivelaw.ElasticIsotrop(young, poisson)
    form = fd.weakform.StressEquilibrium(law)
    problem = fd.problem.Linear(fd.Assembly.create(form, mesh))
    problem.bc.add("Dirichlet", mesh.node_sets["left"], "DispX", 0.0)
    problem.bc.add("Dirichlet", mesh.node_sets["bottom"], "DispY", 0.0)

    # A corner receives half the load of an interior edge node.
    right = mesh.node_sets["right"]
    weights = np.full(len(right), 1.0 / (len(right) - 1))
    weights[[0, -1]] *= 0.5
    load = problem.bc.add("Neumann", right, "DispX", weights)

    if reuse:
        # The integration branch uploads the reduced matrix once for both loads.
        problem.set_solver("wp_cg", device=device)
        problem.set_reuse_factorization(True)
    else:
        problem.set_solver(fw.solve, device=device)

    x, y = mesh.nodes.T
    extensions = []
    for stress in (100.0, 200.0):
        load.change_value(stress * weights)
        problem.solve()
        displacement = problem.get_disp()
        exact = stress / young * np.array([x, -poisson * y])
        np.testing.assert_allclose(displacement, exact, rtol=1e-8, atol=1e-12)
        extension = float(displacement[0, right].mean())
        extensions.append(extension)
        logging.getLogger(__name__).info(
            "%.0f MPa, extension %.8f mm", stress, extension
        )
    return extensions


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda:0", help="Warp device, e.g. cpu or cuda:0"
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Requires Fedoo solver discovery and prepared solvers",
    )
    args = parser.parse_args()
    tension(device=args.device, reuse=args.reuse)
