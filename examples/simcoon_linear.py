"""Shear the same cube with an elastic spring and two viscoelastic models."""

import logging

import fedoo as fd
import numpy as np
import simcoon_warp as sw

from examples.simcoon_j2 import cube

SPRING = [3000.0, 0.3, 0.0]  # Young's modulus (MPa), Poisson ratio, thermal expansion
BRANCH = [1000.0, 0.25, 200.0, 100.0]  # E, nu, bulk and shear viscosities (MPa s)
MATERIALS = {
    "ELISO": SPRING,
    "ZENER_closed": [*SPRING, *BRANCH],
    "PRONK_closed": [*SPRING, 2.0, *BRANCH, 500.0, 0.2, 400.0, 250.0],
}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    for name, props in MATERIALS.items():
        law = fd.constitutivelaw.Simcoon(name, props, tangent_mode=2, umat=sw.umat)
        problem = cube(law)
        problem.set_nr_criterion("Force")
        problem.nlsolve(
            dt=0.25,
            tmax=1.0,
            update_dt=False,
            tol_nr=1e-8,
            increment_solver="wp_newton",
        )
        stress = np.asarray(problem.assembly.sv["Stress"])
        logging.getLogger(__name__).info(
            "%s peak absolute xz shear stress %.6f MPa", name, np.abs(stress[4]).max()
        )
