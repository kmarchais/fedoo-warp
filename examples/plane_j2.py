"""An EPICP experiment with the same change in a batch and a Warp point."""

import logging
from collections.abc import Callable
from typing import cast

import numpy as np
import simcoon_warp as sw
import warp as wp
from simcoon_warp.plasticity import epicp_plane_point

import fedoo_warp as fw


# Warp infers multiple return values and the solver passes scalar registers.
@wp.func
# ruff: ignore[missing-return-annotation-for-public-function, too-many-parameters, too-many-positional-parameters]
def raised_yield(
    shear: wp.float64,
    bulk: wp.float64,
    strength: wp.float64,
    hardening: wp.float64,
    strain_xx: wp.float64,
    strain_yy: wp.float64,
    shear_strain: wp.float64,
    equivalent: wp.float64,
    plastic_xx: wp.float64,
    plastic_yy: wp.float64,
    plastic_zz: wp.float64,
    plastic_xy: wp.float64,
    elastic: int,
):
    """Raise the yield stress by a quarter and reuse the consistent J2 return."""
    return epicp_plane_point(
        shear,
        bulk,
        wp.float64(1.25) * strength,
        hardening,
        strain_xx,
        strain_yy,
        shear_strain,
        equivalent,
        plastic_xx,
        plastic_yy,
        plastic_zz,
        plastic_xy,
        elastic,
    )


def experiment(evaluate: Callable[..., object]) -> fw.PlaneJ2:
    """Pair the reference batch with the matching resident function."""
    return fw.PlaneJ2(raised_yield_batch(evaluate), raised_yield)


def raised_yield_batch(evaluate: Callable[..., object]) -> Callable[..., object]:
    """Raise the nominal yield stress by a quarter for either J2 example."""

    # Keep Simcoon's argument names and positional calling convention.
    # ruff: ignore[too-many-parameters, too-many-positional-parameters, non-lowercase-parameter-name]
    def batch(
        umat_name: str,
        etot: np.ndarray,
        Detot: np.ndarray,
        F0: np.ndarray,
        F1: np.ndarray,
        sigma: np.ndarray,
        DR: np.ndarray,
        props: np.ndarray,
        *args: object,
        **kwargs: object,
    ) -> object:
        adjusted = np.array(props, dtype=float, copy=True)
        adjusted[3] *= 1.25
        return evaluate(
            umat_name, etot, Detot, F0, F1, sigma, DR, adjusted, *args, **kwargs
        )

    vars(batch)["configuration_fingerprint"] = lambda: (
        id(evaluate) if evaluate is sw.umat else evaluate
    )
    return batch


if __name__ == "__main__":
    import fedoo as fd
    import simcoon as sim

    logging.basicConfig(level=logging.INFO)
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(33, 33, elm_type="tri3")
    # Released Fedoo versions lack both optional keywords.
    material = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    if not hasattr(sim, "get_umat"):
        msg = "This example requires Simcoon #186 and Fedoo #123, #127 and #128"
        raise RuntimeError(msg)
    law = material(
        "EPICP",
        [210000.0, 0.3, 0.0, 200.0, 1000.0, 1.0],
        tangent_mode=2,
        umat=experiment(sim.get_umat("wp_umat")),
    )
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    problem = fd.problem.NonLinear(assembly)
    problem.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    problem.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.0015)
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
