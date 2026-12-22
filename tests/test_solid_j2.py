"""Check a three-dimensional point law against native Simcoon at every increment."""

import inspect
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import fedoo as fd
import numpy as np
import pytest
import simcoon_warp as sw
import warp as wp

import fedoo_warp as fw
from examples.plane_j2 import experiment as plane
from examples.solid_j2 import experiment as solid
from fedoo_warp.backend import _extract_plane_material, _extract_solid_material
from fedoo_warp.solid_kernels import WarpSolidEngine

if TYPE_CHECKING:
    from collections.abc import Callable


def test_paired_updates_are_dimension_specific() -> None:
    law = SimpleNamespace(
        umat_name="EPICP",
        umat=plane(sw.umat),
        tangent_mode=2,
        props=[210000.0, 0.3, 0.0, 200.0, 1000.0, 1.0],
    )
    assert _extract_solid_material(law, nlgeom=False) is None
    law.umat = solid(sw.umat)
    assert _extract_plane_material(law) is None
    assert _extract_solid_material(law, nlgeom=False) is not None
    assert _extract_solid_material(law, nlgeom="TL") is None
    law.tangent_mode = 1
    assert _extract_solid_material(law, nlgeom=False) is None
    with pytest.raises(TypeError, match="SolidJ2"):
        fw.SolidJ2(sw.umat, np.sum)


def _history(
    strength: float,
    exponent: float,
    *,
    custom: bool = False,
    resident: bool = False,
    reverse: bool = False,
) -> list[tuple[np.ndarray, ...]]:
    fd.Assembly.delete_memory()
    fd.ModelingSpace("3D")
    side = 9 if reverse else 5
    mesh = fd.mesh.box_mesh(nx=side, ny=side, nz=side, elm_type="hex8")
    if not reverse:
        # Break the symmetry of the regular grid without moving either support.
        mesh.nodes[62, 0] += 0.025
    make_law = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    law = make_law(
        "EPICP",
        [210000.0, 0.3, 0.0, strength, 1000.0, exponent],
        tangent_mode=2,
        **({"umat": solid(sw.umat)} if custom else {}),
    )
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh)
    problem = fd.problem.NonLinear(assembly)
    problem.bc.add("Dirichlet", mesh.node_sets["bottom"], "Disp", 0.0)

    def loading(time: float) -> float:
        return 2 * time if time <= 0.5 else 1 - 3 * (time - 0.5)

    problem.bc.add(
        "Dirichlet",
        mesh.node_sets["top"],
        "Disp",
        [0.006, 0.002, 0.0],
        time_func=loading if reverse else None,
    )
    problem.set_nr_criterion("Force")
    solver = fw.resident_solver(problem) if resident else None
    if resident:
        assert solver is not None
        assert isinstance(law.umat, fw.SolidJ2)
        assert solver.trial.backend.engine.epicp_point is law.umat.point
    frames = []

    def save(pb: fd.problem.NonLinear) -> None:
        frames.append((
            pb.get_disp().copy(),
            np.array(assembly.sv["Stress"]),
            np.array(assembly.sv["Statev"]),
            np.array(assembly.sv["Wm"]),
            np.array(pb.get_ext_forces()),
        ))

    solve = cast("Callable[..., None]", problem.nlsolve)
    solve(
        dt=0.25,
        tmax=1.0,
        tol_nr=1e-8,
        max_subiter=30,
        update_dt=False,
        **({"increment_solver": solver} if resident else {}),
        callback=save,
        print_info=0,
    )
    return frames


@pytest.mark.skipif(
    "umat" not in inspect.signature(fd.constitutivelaw.Simcoon).parameters
    or not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires both Fedoo hooks and CUDA",
)
@pytest.mark.parametrize("exponent", [0.5, 1.0])
def test_solid_yield_on_distorted_hexes(exponent: float) -> None:
    reference = _history(250.0, exponent)
    control = _history(200.0, exponent)
    assert len(reference) == 4
    assert reference[-1][2][1].max() > 0
    assert not np.allclose(reference[-1][2][1], control[-1][2][1])
    for resident in (False, True):
        frames = _history(200.0, exponent, custom=True, resident=resident)
        for actual, expected in zip(frames, reference, strict=True):
            for value, ref in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
                )


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_plastic_predictor_survives_rejected_trial() -> None:
    """A zero-increment tangent at yield fails on the last reverse step."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=9, ny=9, nz=9, elm_type="hex8")
    top = mesh.node_sets["top"]
    mask = np.zeros((3, mesh.n_nodes), dtype=bool)
    mask[:, top] = True
    mask[:, mesh.node_sets["bottom"]] = True
    engine = WarpSolidEngine(
        mesh.nodes,
        mesh.elements,
        "hex8",
        "EPICP",
        np.array([210000.0, 0.3, 0.0, 200.0, 1000.0, 1.0]),
        epicp_point=solid(sw.umat).point,
    )
    prescribed = np.zeros_like(mask, dtype=float)

    def advance(limit: int) -> bool:
        ok, _, _ = engine.advance(
            fixed_dof=mask.ravel(),
            u_bc_flat=prescribed.ravel(),
            ext_force_flat=np.zeros(mask.size),
            dt=0.25,
            tol_nr=1e-8,
            max_subiter=limit,
        )
        return ok

    reference = _history(250.0, 1.0, reverse=True)
    for factor, expected in zip((0.5, 1.0, 0.25, -0.5), reference, strict=True):
        prescribed[:, top] = np.array([[0.006], [0.002], [0.0]]) * factor
        if factor < 0:
            previous = engine.download_statev().copy()
            assert not advance(1)
            engine.rollback()
            np.testing.assert_array_equal(engine.download_statev(), previous)
        assert advance(30)
        engine.commit()
        actual = (
            engine.download_u_flat(),
            engine.download_stress(),
            engine.download_statev(),
            engine.download_wm(),
            engine.download_fint_flat(),
        )
        for field, ref in zip(actual, expected, strict=True):
            np.testing.assert_allclose(
                field.ravel(),
                ref.ravel(),
                rtol=0,
                atol=max(1e-12, 1e-8 * np.max(abs(ref))),
            )
