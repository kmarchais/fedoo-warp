"""Prototype a 3D Voce J2 plasticity law from a single Warp @wp.func.

Run with `uv run -m examples.solid_voce` on the combined Fedoo and Simcoon PRs.
`fw.SolidJ2.from_point` generates both the MechanicalUMAT batch callable (used
by ordinary CPU Fedoo) and the fused GPU kernel (used by `wp_newton`) from the
same function, with no duplicate implementation.
"""

import logging
from typing import TYPE_CHECKING, Any, cast

import warp as wp
from fedoo.core.mechanical3d import MechanicalUMAT
from simcoon_warp.plasticity import VoigtMatrix, VoigtVector

import fedoo_warp as fw

if TYPE_CHECKING:
    from collections.abc import Callable

Float64: Any = wp.float64
_NORMAL_COMPONENTS = 3


# Warp infers multiple returns. Keep the scalar return map and tangent in
# one device function so the kernel can reuse intermediate quantities.
@wp.func
# ruff: ignore[missing-return-annotation-for-public-function, too-many-parameters, too-many-positional-parameters, too-many-locals, too-many-statements]
def voce_j2_3d(
    strain: VoigtVector,
    previous_strain: VoigtVector,
    previous_stress: VoigtVector,
    previous_equivalent_strain: wp.float64,
    previous_plastic_strain: VoigtVector,
    props: wp.array[wp.float64],
):
    r"""Return 3D Voce J2 stress, history, consistent tangent and work increments.

    Pass ``[E, nu, alpha, sigma_y, Q, b]``. The flow stress
    saturates exponentially as :math:`\sigma_y + Q(1 - e^{-b p})`.
    """
    young = props[0]
    poisson = props[1]
    yield_stress = props[3]
    saturation_stress = props[4]
    saturation_rate = props[5]

    two = Float64(2.0)
    three = Float64(3.0)
    bulk = young / (three * (Float64(1.0) - two * poisson))
    shear = young / (two * (Float64(1.0) + poisson))
    three_shear = three * shear

    mean_strain = (strain[0] + strain[1] + strain[2]) / three
    trial_deviator = VoigtVector(Float64(0.0))
    dev_norm_sq = Float64(0.0)
    for j in range(3):
        normal_stress = (
            two * shear * (strain[j] - previous_plastic_strain[j] - mean_strain)
        )
        shear_stress = shear * (strain[j + 3] - previous_plastic_strain[j + 3])
        trial_deviator[j] = normal_stress
        trial_deviator[j + 3] = shear_stress
        dev_norm_sq += normal_stress * normal_stress + two * shear_stress * shear_stress
    mises = wp.sqrt(Float64(1.5) * dev_norm_sq)

    exp_old = wp.exp(-saturation_rate * previous_equivalent_strain)
    hardening_old = saturation_stress * (Float64(1.0) - exp_old)
    yield_value = mises - yield_stress - hardening_old

    delta_p = Float64(0.0)
    eqp = previous_equivalent_strain
    plastic_strain = previous_plastic_strain
    radial_scale = Float64(1.0)
    tangent_scale = Float64(0.0)
    hardening_new = hardening_old

    if yield_value > Float64(0.0):
        # Monotone scalar Newton return for Voce saturation hardening.
        for _ in range(16):
            p_cur = previous_equivalent_strain + delta_p
            exp_cur = wp.exp(-saturation_rate * p_cur)
            r_cur = saturation_stress * (Float64(1.0) - exp_cur)
            slope = saturation_stress * saturation_rate * exp_cur
            res = mises - three_shear * delta_p - yield_stress - r_cur
            if wp.abs(res) <= Float64(1e-13) * max(yield_stress, Float64(1.0)):
                break
            delta_p += res / (three_shear + slope)
        eqp = previous_equivalent_strain + delta_p
        exp_new = wp.exp(-saturation_rate * eqp)
        hardening_new = saturation_stress * (Float64(1.0) - exp_new)
        hardening_slope = saturation_stress * saturation_rate * exp_new
        flow_scale = three * delta_p / mises
        radial_scale = Float64(1.0) - shear * flow_scale
        tangent_scale = Float64(1.0) / (
            Float64(1.0) + hardening_slope / three_shear
        ) - (Float64(1.0) - radial_scale)
        for j in range(3):
            plastic_strain[j] = (
                previous_plastic_strain[j]
                + Float64(0.5) * flow_scale * trial_deviator[j]
            )
            plastic_strain[j + 3] = (
                previous_plastic_strain[j + 3] + flow_scale * trial_deviator[j + 3]
            )

    stress = VoigtVector(Float64(0.0))
    for j in range(3):
        stress[j] = radial_scale * trial_deviator[j] + three * bulk * mean_strain
        stress[j + 3] = radial_scale * trial_deviator[j + 3]

    effective_shear = shear * radial_scale
    lame_lambda = bulk - two * effective_shear / three
    rank_coefficient = (
        (three_shear * tangent_scale / (mises * mises))
        if yield_value > Float64(0.0)
        else Float64(0.0)
    )
    tangent = VoigtMatrix(Float64(0.0))
    for i in range(6):
        for j in range(6):
            entry = (
                lame_lambda
                if (i < _NORMAL_COMPONENTS and j < _NORMAL_COMPONENTS)
                else Float64(0.0)
            ) + (
                (two * effective_shear if i < _NORMAL_COMPONENTS else effective_shear)
                if i == j
                else Float64(0.0)
            )
            entry -= rank_coefficient * trial_deviator[i] * trial_deviator[j]
            tangent[i, j] = entry

    total_work = Float64(0.0)
    plastic_work = Float64(0.0)
    for k in range(6):
        average_stress = Float64(0.5) * (previous_stress[k] + stress[k])
        total_work += average_stress * (strain[k] - previous_strain[k])
        plastic_work += average_stress * (
            plastic_strain[k] - previous_plastic_strain[k]
        )
    stored_work = Float64(0.5) * (hardening_old + hardening_new) * delta_p
    return (
        stress,
        eqp,
        plastic_strain,
        tangent,
        total_work,
        total_work - plastic_work,
        stored_work,
        plastic_work - stored_work,
    )


def voce_law(device: str = "cuda:0") -> fw.SolidJ2:
    """Build both the Simcoon-format batch and resident GPU law from `voce_j2_3d`."""
    return fw.SolidJ2.from_point(voce_j2_3d, device=device, property_count=6)


def voce_material(device: str = "cuda:0") -> MechanicalUMAT:
    """Define Voce hardening with its own properties and J2 history."""
    return MechanicalUMAT(
        name="Voce",
        umat=fw.SolidJ2.from_point(
            voce_j2_3d, device=device, property_count=6, mechanical=True
        ),
        props=[210000.0, 0.3, 0.0, 250.0, 150.0, 20.0],
        props_label={"E": 0, "nu": 1, "alpha": 2, "sigmaY": 3, "Q": 4, "b": 5},
        n_statev=8,
        statev_label={"T": 0, "P": 1, "EP": slice(2, 8)},
        is_isotropic=True,
        tangent_mode=2,
    )


if __name__ == "__main__":
    import fedoo as fd

    logging.basicConfig(level=logging.INFO)
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=9, ny=9, nz=9, elm_type="hex8")
    law = voce_material()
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
        "Voce 3D max equivalent plastic strain %g", assembly.sv["Statev"][1].max()
    )
