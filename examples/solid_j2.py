"""Run with uv run -m examples.solid_j2 on the combined Fedoo and Simcoon PRs."""

import logging
from collections.abc import Callable
from typing import cast

import warp as wp
from simcoon_warp.plasticity import VoigtVector, epicp_3d_point

import fedoo_warp as fw
from examples.plane_j2 import raised_yield_batch


# Warp infers multiple return values. Keep the 3D EPICP function signature.
@wp.func
# ruff: ignore[missing-return-annotation-for-public-function, too-many-parameters, too-many-positional-parameters, boolean-annotated-positional-parameter]
def raised_yield_3d(
    strain: VoigtVector,
    previous_strain: VoigtVector,
    previous_stress: VoigtVector,
    equivalent: wp.float64,
    plastic_strain: VoigtVector,
    bulk: wp.float64,
    shear: wp.float64,
    strength: wp.float64,
    hardening: wp.float64,
    root: bool,
):
    """Raise yield by 25% and keep the return, tangent and work consistent."""
    return epicp_3d_point(
        strain,
        previous_strain,
        previous_stress,
        equivalent,
        plastic_strain,
        bulk,
        shear,
        wp.float64(1.25) * strength,
        hardening,
        root,
    )


def experiment(evaluate: Callable[..., object]) -> fw.SolidJ2:
    """Pair the 3D device function and matching Simcoon-format batch."""
    return fw.SolidJ2(raised_yield_batch(evaluate), raised_yield_3d)


if __name__ == "__main__":
    import fedoo as fd
    import simcoon as sim

    logging.basicConfig(level=logging.INFO)
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=9, ny=9, nz=9, elm_type="hex8")
    if not hasattr(sim, "get_umat"):
        msg = "This example requires Simcoon #186 and Fedoo #123, #127 and #128"
        raise RuntimeError(msg)
    material = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    law = material(
        "EPICP",
        [210000.0, 0.3, 0.0, 200.0, 1000.0, 0.5],
        tangent_mode=2,
        umat=experiment(sim.get_umat("wp_umat")),
    )
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh)
    problem = fd.problem.NonLinear(assembly)
    problem.bc.add("Dirichlet", mesh.node_sets["bottom"], "Disp", 0.0)
    problem.bc.add("Dirichlet", mesh.node_sets["top"], "Disp", [0.006, 0.002, 0.0])
    problem.set_nr_criterion("Force")
    solve = cast("Callable[..., None]", problem.nlsolve)
    solve(
        dt=0.25,
        tmax=1.0,
        tol_nr=1e-8,
        max_subiter=30,
        update_dt=False,
        increment_solver="wp_newton",
    )
    logging.getLogger(__name__).info(
        "Maximum equivalent plastic strain %g", assembly.sv["Statev"][1].max()
    )
