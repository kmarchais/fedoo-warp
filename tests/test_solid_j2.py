"""Check a three-dimensional point law against native Simcoon at every increment."""

import inspect
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import fedoo as fd
import numpy as np
import pytest
import simcoon_warp as sw
import warp as wp

import fedoo_warp as fw
from examples.plane_j2 import experiment as plane
from examples.solid_j2 import experiment as solid
from examples.solid_j2 import raised_yield_3d
from examples.solid_voce import voce_law
from fedoo_warp.backend import _extract_plane_material, _extract_solid_material
from fedoo_warp.solid_kernels import WarpSolidEngine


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


def _irregular_mesh(element: str, side: int) -> fd.Mesh:
    box = fd.mesh.box_mesh(
        nx=side, ny=side, nz=side, elm_type="hex20" if element == "hex20" else "hex8"
    )
    interior = np.all((box.nodes > 0) & (box.nodes < 1), axis=1)
    box.nodes[interior, 0] += 0.015
    if element.startswith("hex"):
        return cast("fd.Mesh", box)
    ring = np.array([1, 2, 3, 7, 4, 5])
    cells = box.elements[
        :, [[i, j, 0, 6] for i, j in zip(ring, np.roll(ring, -1), strict=True)]
    ].reshape(-1, 4)
    nodes = box.nodes
    if element == "tet10":
        edges = cells[:, [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]]
        pairs, indices = np.unique(
            np.sort(edges.reshape(-1, 2)), axis=0, return_inverse=True
        )
        cells = np.column_stack((cells, len(nodes) + indices.reshape(-1, 6)))
        nodes = np.vstack((nodes, nodes[pairs].mean(axis=1)))
    sets = {
        "top": np.flatnonzero(np.isclose(nodes[:, 2], 1.0)),
        "bottom": np.flatnonzero(np.isclose(nodes[:, 2], 0.0)),
    }
    return fd.Mesh(nodes, cells, element, node_sets=sets)


def _run_solid_case(
    law: fd.constitutivelaw.Simcoon,
    side: int | Callable[[], fd.Mesh],
    *,
    resident: bool,
    reverse: bool = False,
    nlgeom: bool | str = False,
) -> list[tuple[np.ndarray, ...]]:
    fd.Assembly.delete_memory()
    fd.ModelingSpace("3D")
    mesh = (
        fd.mesh.box_mesh(nx=side, ny=side, nz=side, elm_type="hex8")
        if isinstance(side, int)
        else side()
    )
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(law, nlgeom=nlgeom), mesh
    )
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
    if not resident and reverse:
        problem.add_line_search(mode="minimize", method="Energy")
    solver = fw.resident_solver(problem, mixed_precision=True) if resident else None
    if resident:
        assert solver is not None
        engine = solver.trial.backend.engine
        assert (engine.stencil is not None) == isinstance(side, int)
        assert (engine.sparse_cg is not None) == callable(side)
    frames = []

    def save(pb: fd.problem.NonLinear) -> None:
        state = np.array(assembly.sv["Statev"])
        frames.append((
            pb.get_disp().copy(),
            np.array(assembly.sv["Stress"]),
            state[:8],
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
def test_solid_from_point_and_voce_match_native_simcoon() -> None:
    make_law = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    # 10-arg epicp_3d_point signature via from_point
    ref_epicp = _run_solid_case(
        make_law("EPICP", [210000.0, 0.3, 0.0, 250.0, 1000.0, 0.5], tangent_mode=2),
        side=9,
        resident=False,
    )
    paired_epicp = fw.SolidJ2.from_point(raised_yield_3d)
    assert not paired_epicp.pass_props
    for resident in (False, True):
        frames = _run_solid_case(
            make_law(
                "EPICP",
                [210000.0, 0.3, 0.0, 200.0, 1000.0, 0.5],
                tangent_mode=2,
                umat=paired_epicp,
            ),
            side=9,
            resident=resident,
        )
        for actual, expected in zip(frames, ref_epicp, strict=True):
            for value, ref in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
                )

    # Voce hardening matches native EPCHA with both backstresses disabled.
    ref_voce = _run_solid_case(
        make_law(
            "EPCHA",
            [210000.0, 0.3, 0.0, 250.0, 150.0, 20.0, 0.0, 0.0, 0.0, 0.0],
            tangent_mode=2,
        ),
        side=9,
        resident=False,
        reverse=True,
    )
    paired_voce = voce_law()
    assert paired_voce.pass_props
    for resident in (False, True):
        frames = _run_solid_case(
            make_law(
                "EPICP",
                [210000.0, 0.3, 0.0, 250.0, 150.0, 20.0],
                tangent_mode=2,
                umat=paired_voce,
            ),
            side=9,
            resident=resident,
            reverse=True,
        )
        for actual, expected in zip(frames, ref_voce, strict=True):
            for value, ref in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
                )


@pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires Fedoo increment hook and CUDA",
)
def test_linear_hardening_reversal_converges_on_4096_hex8() -> None:
    """Reproduce and verify the previously failing 4,096-Hex8 linear reversal."""
    make_law = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    ref_energy = _run_solid_case(
        make_law("EPICP", [210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0], tangent_mode=2),
        side=17,
        resident=False,
        reverse=True,
    )
    gpu_frames = _run_solid_case(
        make_law("EPICP", [210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0], tangent_mode=2),
        side=17,
        resident=True,
        reverse=True,
    )
    assert len(gpu_frames) == 4
    assert gpu_frames[-1][2][1].max() > 0.02
    for actual, expected in zip(gpu_frames, ref_energy, strict=True):
        for value, ref in zip(actual, expected, strict=True):
            np.testing.assert_allclose(
                value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
            )


@pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires Fedoo increment hook and CUDA",
)
@pytest.mark.parametrize(
    ("name", "props", "nlgeom"),
    [
        ("ELISO", [210000.0, 0.3, 0.0], False),
        ("NEOHC", [80000.0, 175000.0], "TL"),
        (
            "EPCHA",
            [210000.0, 0.3, 0.0, 250.0, 100.0, 10.0, 2000.0, 5.0, 0.0, 0.0],
            False,
        ),
        ("ZENER_closed", [3000.0, 0.3, 0.0, 1000.0, 0.25, 200.0, 100.0], False),
    ],
)
def test_structured_solid_cg_matches_cpu_across_laws(
    name: str, props: list[float], *, nlgeom: bool | str
) -> None:
    make_law = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    ref = _run_solid_case(
        make_law(name, props, tangent_mode=2),
        side=9,
        resident=False,
        nlgeom=nlgeom,
    )
    gpu = _run_solid_case(
        make_law(name, props, tangent_mode=2),
        side=9,
        resident=True,
        nlgeom=nlgeom,
    )
    for actual, expected in zip(gpu, ref, strict=True):
        for value, target in zip(actual, expected, strict=True):
            np.testing.assert_allclose(
                value, target, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(target)))
            )


def test_material_batch_rejects_malformed_history_before_launch() -> None:
    law = voce_law()
    strain = np.zeros((6, 2))
    empty = np.empty(0)
    rotation = np.repeat(np.eye(3)[:, :, None], 2, axis=2)
    args = ("EPICP", strain, strain, empty, empty, strain, rotation)
    props = np.array([210000.0, 0.3, 0.0, 250.0, 150.0, 20.0])
    material = SimpleNamespace(umat_name="EPICP", umat=law, tangent_mode=2, props=props)
    assert _extract_solid_material(material, nlgeom=False) is not None
    material.props = props[:-1]
    assert _extract_solid_material(material, nlgeom=False) is None
    state = np.zeros((8, 2))
    work = np.zeros((4, 2))
    with pytest.raises(ValueError, match="material field"):
        law(*args, props, state[:7], 0.0, 0.0, work)
    with pytest.raises(ValueError, match="6 properties"):
        law(*args, props[:-1], state, 0.0, 0.0, work)
    with pytest.raises(NotImplementedError, match="integrator"):
        law(*args, props, state, 0.0, 0.0, work, integrator="unknown")


@pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires Fedoo increment hook and CUDA",
)
@pytest.mark.parametrize(
    ("element", "name", "side"),
    [
        ("tet4", "EPICP", 5),
        ("hex8", "EPICP", 9),
        ("tet10", "NEOHC", 3),
        ("hex20", "ELISO", 5),
    ],
)
def test_unstructured_mixed_solid_history(element: str, name: str, side: int) -> None:
    make_law = cast(
        "Callable[..., fd.constitutivelaw.Simcoon]", fd.constitutivelaw.Simcoon
    )
    props = {
        "EPICP": [210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0],
        "NEOHC": [80000.0, 175000.0],
        "ELISO": [210000.0, 0.3, 0.0],
    }[name]

    def run(*, resident: bool) -> list[tuple[np.ndarray, ...]]:
        return _run_solid_case(
            make_law(name, props, tangent_mode=2),
            lambda: _irregular_mesh(element, side),
            resident=resident,
            reverse=name == "EPICP",
            nlgeom="TL" if name == "NEOHC" else False,
        )

    reference = run(resident=False)
    actual = run(resident=True)
    for frame, expected in zip(actual, reference, strict=True):
        for value, ref in zip(frame, expected, strict=True):
            np.testing.assert_allclose(
                value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
            )


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_sparse_cg_releases_constrained_nodes_in_affine_shear() -> None:
    """Changing constraints must reactivate blocks that initially summed to zero."""
    fd.ModelingSpace("3D")
    mesh = _irregular_mesh("tet4", 5)
    order = np.random.default_rng(42).permutation(mesh.n_nodes)
    nodes = mesh.nodes[order]
    elements = np.argsort(order)[mesh.elements]
    young, poisson = 210000.0, 0.3
    engine = WarpSolidEngine(
        nodes,
        elements,
        "tet4",
        "ELISO",
        np.array([young, poisson]),
        mixed_precision=True,
    )
    boundary = np.isclose(nodes, 0) | np.isclose(nodes, 1)
    # u_x = gamma z gives zero traction on the y faces, so they can be released.
    for gamma, fixed in (
        (0.002, boundary.any(axis=1)),
        (0.004, boundary[:, 0] | boundary[:, 2]),
    ):
        displacement = np.zeros((3, mesh.n_nodes))
        displacement[0] = gamma * nodes[:, 2]
        prescribed = np.where(fixed, displacement, 0.0)
        ok, _, _ = engine.advance(
            fixed_dof=np.tile(fixed, 3),
            u_bc_flat=prescribed.ravel(),
            ext_force_flat=np.zeros(displacement.size),
            dt=0.25,
            tol_nr=1e-8,
            max_subiter=30,
        )
        assert ok
        engine.commit()
        np.testing.assert_allclose(
            engine.download_u_flat(), displacement.ravel(), rtol=0, atol=1e-10
        )
        stress = engine.download_stress()
        expected = np.zeros_like(stress)
        expected[4] = young * gamma / (2 * (1 + poisson))
        np.testing.assert_allclose(stress, expected, rtol=0, atol=1e-5)
