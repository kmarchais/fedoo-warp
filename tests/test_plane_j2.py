"""An external Simcoon evaluator must never be replaced by name alone."""

import inspect
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import fedoo as fd
import numpy as np
import pytest
import simcoon as sim
import warp as wp
from fedoo.core.increment import UnsupportedModelError

import fedoo_warp as fw
from benchmarks.upstream import upstream
from examples.plane_j2 import experiment, raised_yield
from fedoo_warp.backend import (
    WarpPlaneExecutionBackend,
    _extract_plane_material,
    _extract_solid_material,
)

if TYPE_CHECKING:
    from collections.abc import Callable

HAS_BOTH = "umat" in inspect.signature(
    fd.constitutivelaw.Simcoon
).parameters and hasattr(fd.problem.NonLinear, "check_increment_solver")


def test_unknown_callback_is_not_a_builtin_law() -> None:
    law = SimpleNamespace(umat_name="EPICP", umat=object(), tangent_mode=2)
    assert _extract_plane_material(law) is None
    assert _extract_solid_material(law, nlgeom=False) is None


@pytest.mark.skipif(not HAS_BOTH, reason="requires both Fedoo hooks")
def test_unknown_callback_stays_with_fedoo() -> None:
    problem, assembly = upstream(5)
    material = assembly.weakform.constitutivelaw
    material.umat = np.sum
    with pytest.raises(UnsupportedModelError, match="2D plane constitutive law"):
        fw.resident_solver(problem)
    with pytest.warns(RuntimeWarning, match="CPU solver"):
        assert fw.resident_solver(problem, fallback="cpu") is None
    assert problem.assembly is assembly
    assert material.umat is np.sum


def _solve(
    strength: float,
    *,
    custom: bool,
    resident: bool,
    irregular_side: int | None = None,
    mixed: bool = False,
) -> list[tuple[np.ndarray, ...]]:
    fd.Assembly.delete_memory()
    fd.ModelingSpace("2Dplane")
    side = irregular_side or 9
    mesh = fd.mesh.rectangle_mesh(side, side, elm_type="tri3")
    if irregular_side is not None:
        mesh.nodes[side**2 // 2, 0] += 0.16 / (side - 1)
    # The test runs only on Fedoo builds with both optional keyword arguments.
    make_law = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    law = make_law(
        "EPICP",
        [210000.0, 0.3, 0.0, strength, 1000.0, 1.0],
        tangent_mode=2,
        umat=experiment(vars(sim)["umat"]) if custom else None,
    )
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    problem = fd.problem.NonLinear(assembly)
    problem.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    problem.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.0015)
    problem.set_nr_criterion("Force")
    solver = fw.resident_solver(problem, mixed_precision=mixed) if resident else None
    if resident:
        assert solver is not None
        assert isinstance(solver.trial.backend, WarpPlaneExecutionBackend)
        assert solver.trial.backend.structured == (irregular_side is None)
        if mixed:
            engine = solver.trial.backend.engine
            assert engine.packed_blocks.dtype == wp.mat22f
            assert engine.residual.dtype == wp.float32
            assert engine.trial_u.dtype == wp.float64
            assert engine.trial_stress.dtype == wp.float64
            assert (engine.grid is not None) == (side == 33)
    frames = []

    def save(pb: fd.problem.NonLinear) -> None:
        frames.append((
            pb.get_disp().copy(),
            np.array(assembly.sv["Stress"]),
            np.array(assembly.sv["Statev"]),
            np.array(assembly.sv["Wm"]),
        ))

    solve = cast("Callable[..., None]", problem.nlsolve)
    solve(
        dt=0.25,
        tmax=1.0,
        tol_nr=1e-8,
        max_subiter=30,
        update_dt=False,
        increment_solver=solver,
        callback=save,
        print_info=0,
    )
    return frames


@pytest.mark.skipif(
    not HAS_BOTH or not wp.is_cuda_available(), reason="requires both hooks and CUDA"
)
@pytest.mark.parametrize("side", [9, 33])
def test_irregular_mixed_cg_matches_simcoon_history(side: int) -> None:
    reference = _solve(250.0, custom=False, resident=False, irregular_side=side)
    mixed = _solve(250.0, custom=False, resident=True, irregular_side=side, mixed=True)
    assert len(reference) == 4
    assert reference[-1][2][1].max() > 0
    for fields, expected in zip(mixed, reference, strict=True):
        for field, ref in zip(fields, expected, strict=True):
            np.testing.assert_allclose(
                field, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
            )


@pytest.mark.skipif(
    not HAS_BOTH or not wp.is_cuda_available(), reason="requires both hooks and CUDA"
)
@pytest.mark.parametrize("irregular_side", [None, 9])
def test_experimental_yield_is_used_on_every_step(irregular_side: int | None) -> None:
    reference = _solve(
        250.0, custom=False, resident=False, irregular_side=irregular_side
    )
    control = _solve(200.0, custom=False, resident=False, irregular_side=irregular_side)
    assert len(reference) == 4
    assert reference[-1][2][1].max() > 0
    assert not np.allclose(reference[-1][2][1], control[-1][2][1])
    for resident in (False, True):
        frames = _solve(
            200.0, custom=True, resident=resident, irregular_side=irregular_side
        )
        for actual, expected in zip(frames, reference, strict=True):
            for value, ref in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
                )


@pytest.mark.skipif(
    not HAS_BOTH or not wp.is_cuda_available(), reason="requires both hooks and CUDA"
)
def test_plane_from_point_matches_native_simcoon() -> None:
    reference = _solve(250.0, custom=False, resident=False)
    paired = fw.PlaneJ2.from_point(raised_yield)
    make_law = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    for resident in (False, True):
        fd.Assembly.delete_memory()
        fd.ModelingSpace("2Dplane")
        mesh = fd.mesh.rectangle_mesh(9, 9, elm_type="tri3")
        law = make_law(
            "EPICP",
            [210000.0, 0.3, 0.0, 200.0, 1000.0, 1.0],
            tangent_mode=2,
            umat=paired,
        )
        assembly = fd.Assembly.create(
            fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1
        )
        problem = fd.problem.NonLinear(assembly)
        problem.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        problem.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.0015)
        problem.set_nr_criterion("Force")
        solver = fw.resident_solver(problem) if resident else None
        frames = []

        def save(
            pb: fd.problem.NonLinear,
            assemb: fd.Assembly = assembly,
            out: list[tuple[np.ndarray, ...]] = frames,
        ) -> None:
            out.append((
                pb.get_disp().copy(),
                np.array(assemb.sv["Stress"]),
                np.array(assemb.sv["Statev"]),
                np.array(assemb.sv["Wm"]),
            ))

        solve = cast("Callable[..., None]", problem.nlsolve)
        solve(
            dt=0.25,
            tmax=1.0,
            tol_nr=1e-8,
            max_subiter=30,
            update_dt=False,
            increment_solver=solver,
            callback=save,
            print_info=0,
        )
        for actual, expected in zip(frames, reference, strict=True):
            for value, ref in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
                )


@pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires Fedoo increment hook and CUDA",
)
@pytest.mark.parametrize("irregular", [False, True])
def test_plane_linear_hardening_reversal(*, irregular: bool) -> None:
    """Compare CPU energy search and Warp on a shear reversal."""

    def run_reversal(*, resident: bool) -> list[tuple[np.ndarray, ...]]:
        fd.Assembly.delete_memory()
        fd.ModelingSpace("2Dplane")
        mesh = fd.mesh.rectangle_mesh(65, 65, elm_type="tri3")
        if irregular:
            mesh.nodes[32 * 65 + 32, 0] += 1e-4
        law = fd.constitutivelaw.Simcoon(
            "EPICP", [210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0], tangent_mode=2
        )
        assembly = fd.Assembly.create(
            fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1
        )
        problem = fd.problem.NonLinear(assembly)
        problem.bc.add("Dirichlet", mesh.node_sets["bottom"], "Disp", 0.0)
        problem.bc.add(
            "Dirichlet",
            mesh.node_sets["top"],
            "Disp",
            [0.006, 0.002],
            time_func=lambda t: 2 * t if t <= 0.5 else 1 - 3 * (t - 0.5),
        )
        problem.set_nr_criterion("Force")
        if not resident:
            problem.add_line_search(mode="minimize", method="Energy")
        solver = fw.resident_solver(problem) if resident else None
        if resident:
            assert solver is not None
            assert isinstance(solver.trial.backend, WarpPlaneExecutionBackend)
            assert solver.trial.backend.structured == (not irregular)
        frames = []

        def save(pb: fd.problem.NonLinear) -> None:
            frames.append((
                pb.get_disp().copy(),
                np.array(assembly.sv["Stress"]),
                np.array(assembly.sv["Statev"]),
                np.array(assembly.sv["Wm"]),
            ))

        solve = cast("Callable[..., None]", problem.nlsolve)
        solve(
            dt=0.25,
            tmax=1.0,
            tol_nr=1e-8,
            max_subiter=30,
            update_dt=False,
            increment_solver=solver,
            callback=save,
            print_info=0,
        )
        return frames

    reference = run_reversal(resident=False)
    gpu = run_reversal(resident=True)
    assert len(gpu) == 4
    assert gpu[-1][2][1].max() > 0.04
    for actual, expected in zip(gpu, reference, strict=True):
        for value, ref in zip(actual, expected, strict=True):
            np.testing.assert_allclose(
                value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
            )
