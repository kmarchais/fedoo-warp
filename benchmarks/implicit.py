import numpy as np

from fedoo_warp.implicit import Implicit
from fedoo_warp.mesh import rectangle_tri3


def plate(n, device="cuda:0", preconditioner=None, **options):
    mesh = rectangle_tri3(n, n)
    force = np.zeros((2, n * n))
    fixed = np.zeros_like(force, dtype=bool)
    fixed[:, mesh.node_sets["left"]] = True
    force[0, mesh.node_sets["right"]] = 275.0 / (n - 1)
    force[0, [n - 1, -1]] *= 0.5
    return mesh, Implicit(
        mesh,
        force,
        fixed,
        young=210000.0,
        poisson=0.3,
        yield_stress=250.0,
        hardening=1000.0,
        device=device,
        preconditioner=preconditioner,
        **options,
    )
