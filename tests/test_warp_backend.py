"""Check 2D and 3D Warp solves, custom laws and adaptive increments."""

from __future__ import annotations

from typing import Any, Literal

import fedoo as fd
import numpy as np
import pytest
import warp as wp
from fedoo.core.mechanical3d import Mechanical3D
from fedoo.util.voigt_tensors import StressTensorList

import fedoo_warp as fw
from fedoo_warp._typing import override

pytestmark = pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "set_execution_backend")
    or not wp.is_cuda_available(),
    reason="requires the Fedoo execution fork and CUDA",
)


@pytest.mark.parametrize("mode", ["resident", "hybrid"])
def test_reduced_quadrature_is_not_silently_replaced(
    mode: Literal["resident", "hybrid", "auto"],
) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    law = fd.constitutivelaw.ElasticIsotrop(1000.0, 0.3)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    problem = fd.problem.NonLinear(assembly)
    with pytest.raises(ValueError, match="8 Gauss points per hex8"):
        fw.attach(problem, mode=mode)


class _PythonNonlinearElastic2D(Mechanical3D):
    """Pure-Python cubic hardening law for 2D prototyping tests."""

    def __init__(
        self, young: float = 1000.0, nu: float = 0.3, beta: float = 5000.0
    ) -> None:
        super().__init__(name="PyNL2D")
        self.young = float(young)
        self.nu = float(nu)
        self.beta = float(beta)
        self.lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self.mu = young / (2.0 * (1.0 + nu))
        self.c0 = np.array(
            [
                [self.lam + 2 * self.mu, self.lam, self.lam, 0, 0, 0],
                [self.lam, self.lam + 2 * self.mu, self.lam, 0, 0, 0],
                [self.lam, self.lam, self.lam + 2 * self.mu, 0, 0, 0],
                [0, 0, 0, self.mu, 0, 0],
                [0, 0, 0, 0, self.mu, 0],
                [0, 0, 0, 0, 0, self.mu],
            ],
            dtype=np.float64,
        )

    @override
    def initialize(self, assembly: fd.Assembly, pb: object) -> None:
        assembly.sv["TangentMatrix"] = np.broadcast_to(
            self.c0[:, :, None], (6, 6, assembly.n_gauss_points)
        )

    @override
    def update(self, assembly: fd.Assembly, pb: object) -> None:
        e = np.asarray(assembly.sv["Strain"], dtype=np.float64)
        n = e.shape[1]
        s = self.c0 @ e
        ex = e[0]
        s[0] += self.beta * ex**3
        assembly.sv["Stress"] = StressTensorList(s)
        c = np.broadcast_to(self.c0[:, :, None], (6, 6, n)).copy()
        c[0, 0, :] += 3.0 * self.beta * ex**2
        assembly.sv["TangentMatrix"] = c


def _compare_histories(
    ref_hist: list[np.ndarray],
    act_hist: list[np.ndarray],
    rtol: float = 1e-6,
    atol_scale: float = 1e-7,
) -> None:
    assert len(ref_hist) == len(act_hist)
    for r, a in zip(ref_hist, act_hist, strict=True):
        peak = max(float(np.max(np.abs(r))), 1e-10)
        np.testing.assert_allclose(a, r, rtol=rtol, atol=max(1e-9, peak * atol_scale))


@pytest.mark.parametrize(
    ("mode", "verify"), [("auto", "backend"), ("auto", "cpu"), ("hybrid", "backend")]
)
def test_structured_plate_epicp_matches_fedoo(
    mode: Literal["resident", "hybrid", "auto"], verify: Literal["backend", "cpu"]
) -> None:
    def run(*, use_warp: bool) -> list[np.ndarray]:
        fd.ModelingSpace("2Dplane")
        mesh = fd.mesh.rectangle_mesh(9, 9, x_max=2.0, y_max=1.5, elm_type="tri3")
        law = fd.constitutivelaw.Simcoon(
            "EPICP", np.array([120000.0, 0.28, 0.0, 180.0, 1500.0, 1.0]), tangent_mode=2
        )
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
        p: Any = fd.problem.NonLinear(a)
        p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        p.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.008)
        p.set_nr_criterion("Force")
        if use_warp:
            fw.attach(p, mode=mode, verify=verify)
        else:
            p.set_solver("direct_scipy")
        out = []

        def cb(pb: fd.problem.NonLinear) -> None:
            out.extend([
                pb.get_disp().copy(),
                np.asarray(a.sv["Stress"]).copy(),
                a.sv["Statev"][1].copy(),
                np.asarray(a.sv["Wm"]).copy(),
                pb.get_ext_forces().copy(),
            ])

        p.nlsolve(
            dt=0.25, tmax=1.0, update_dt=False, tol_nr=1e-8, print_info=0, callback=cb
        )
        return out

    ref = run(use_warp=False)
    act = run(use_warp=True)
    _compare_histories(ref, act, rtol=1e-6, atol_scale=1e-6)


def test_adaptive_dt_max_increment_rollback() -> None:
    def run(*, use_warp: bool) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        fd.ModelingSpace("2Dplane")
        mesh = fd.mesh.rectangle_mesh(9, 9, elm_type="tri3")
        law = fd.constitutivelaw.Simcoon(
            "EPICP", np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0]), tangent_mode=2
        )
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
        p: Any = fd.problem.NonLinear(a)
        p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        p.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.004)
        p.set_nr_criterion("Force")
        if use_warp:
            fw.attach(p)
        else:
            p.set_solver("direct_scipy")
        steps = []
        p.nlsolve(
            dt=0.5,
            tmax=1.0,
            update_dt=True,
            max_increment={"Disp": 0.0008},
            tol_nr=1e-8,
            print_info=0,
            exec_callback_at_each_iter=True,
            callback=lambda pb: steps.append(pb.time),
        )
        return (
            len(steps),
            p.get_disp().copy(),
            np.asarray(a.sv["Stress"]).copy(),
            a.sv["Statev"][1].copy(),
        )

    n_ref, u_ref, s_ref, p_ref = run(use_warp=False)
    n_act, u_act, s_act, p_act = run(use_warp=True)
    assert n_ref > 2
    assert n_act == n_ref
    _compare_histories([u_ref, s_ref, p_ref], [u_act, s_act, p_act])


@pytest.mark.parametrize("side", [9, 17])
def test_unstructured_hole_plate_epicp(side: int) -> None:
    def run(*, use_warp: bool) -> list[np.ndarray]:
        fd.ModelingSpace("2Dplane")
        mesh = fd.mesh.hole_plate_mesh(
            nr=side, nt=side, length=1.0, height=1.0, radius=0.2, elm_type="tri3"
        )
        law = fd.constitutivelaw.Simcoon(
            "EPICP", np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0]), tangent_mode=2
        )
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
        p = fd.problem.NonLinear(a)
        p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        p.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.002)
        p.set_nr_criterion("Force")
        if use_warp:
            be = fw.attach(p)
            assert isinstance(be, fw.WarpPlaneExecutionBackend)
            assert (be.engine.grid is not None) == (side == 17)
        else:
            p.set_solver("direct_scipy")
        p.nlsolve(dt=0.25, tmax=1.0, update_dt=False, tol_nr=1e-8, print_info=0)
        return [
            p.get_disp().copy(),
            np.asarray(a.sv["Stress"]).copy(),
            a.sv["Statev"][1].copy(),
        ]

    _compare_histories(run(use_warp=False), run(use_warp=True))


@pytest.mark.parametrize("structured", [True, False])
def test_custom_python_law_2d_hybrid(*, structured: bool) -> None:
    def run(*, use_warp: bool) -> list[np.ndarray]:
        fd.ModelingSpace("2Dplane")
        mesh = (
            fd.mesh.rectangle_mesh(9, 9, elm_type="tri3")
            if structured
            else fd.mesh.hole_plate_mesh(
                nr=7, nt=7, length=1.0, height=1.0, radius=0.2, elm_type="tri3"
            )
        )
        law = _PythonNonlinearElastic2D()
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
        p = fd.problem.NonLinear(a)
        p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        p.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.05)
        p.set_nr_criterion("Force")
        if use_warp:
            fw.attach(p)
        else:
            p.set_solver("direct_scipy")
        p.nlsolve(dt=0.25, tmax=1.0, update_dt=False, tol_nr=1e-8, print_info=0)
        assert np.max(np.abs(a.sv["Stress"])) > 1.0
        return [p.get_disp().copy(), np.asarray(a.sv["Stress"]).copy()]

    _compare_histories(
        run(use_warp=False), run(use_warp=True), rtol=1e-8, atol_scale=1e-8
    )


@pytest.mark.parametrize(
    ("law_name", "props", "elm_type", "nlgeom", "disp"),
    [
        ("ELISO", np.array([210000.0, 0.3]), "hex8", False, [0.01, 0.005, 0.0]),
        (
            "EPICP",
            np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 0.5]),
            "hex8",
            False,
            [0.006, 0.002, 0.0],
        ),
        (
            "EPICP",
            np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0]),
            "hex8",
            False,
            [0.015, 0.005, 0.0],
        ),
        (
            "EPCHA",
            np.array([
                70000.0,
                0.3,
                0.0,
                200.0,
                100.0,
                10.0,
                5000.0,
                50.0,
                2000.0,
                20.0,
            ]),
            "hex8",
            False,
            [0.02, 0.01, 0.0],
        ),
        ("NEOHC", np.array([3.0, 150.0]), "hex8", "TL", [0.15, 0.05, -0.05]),
        ("NEOHC", np.array([3.0, 150.0]), "hex20", "TL", [0.12, 0.04, 0.0]),
        (
            "ZENER_closed",
            np.array([3000.0, 0.3, 0.0, 1000.0, 0.25, 200.0, 100.0]),
            "hex8",
            False,
            [0.01, 0.005, 0.0],
        ),
        (
            "PRONK_closed",
            np.array([
                3000.0,
                0.3,
                0.0,
                2.0,
                1000.0,
                0.25,
                200.0,
                100.0,
                500.0,
                0.2,
                400.0,
                250.0,
            ]),
            "tet4",
            False,
            [0.01, 0.0, 0.005],
        ),
    ],
)
def test_3d_solids_all_laws_and_elements(
    law_name: str,
    props: np.ndarray,
    elm_type: str,
    *,
    nlgeom: bool | str,
    disp: np.ndarray,
) -> None:
    def run(*, use_warp: bool) -> list[np.ndarray]:
        fd.ModelingSpace("3D")
        if elm_type == "tet4":
            box = fd.mesh.box_mesh(nx=4, ny=4, nz=4, elm_type="hex8")
            ring = np.array([1, 2, 3, 7, 4, 5])
            c = box.elements[
                :, [[i, j, 0, 6] for i, j in zip(ring, np.roll(ring, -1), strict=True)]
            ].reshape(-1, 4)
            mesh = fd.Mesh(box.nodes, c.astype(int), "tet4", node_sets=box.node_sets)
        else:
            mesh = fd.mesh.box_mesh(nx=4, ny=4, nz=4, elm_type=elm_type)
        if law_name == "ELISO":
            law = fd.constitutivelaw.ElasticIsotrop(float(props[0]), float(props[1]))
        else:
            law = fd.constitutivelaw.Simcoon(law_name, props, tangent_mode=2)
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law, nlgeom=nlgeom), mesh)
        p = fd.problem.NonLinear(a, nlgeom=nlgeom)
        p.bc.add("Dirichlet", mesh.node_sets["bottom"], "Disp", 0.0)
        p.bc.add("Dirichlet", mesh.node_sets["top"], "Disp", disp)
        p.set_nr_criterion("Force")
        if use_warp:
            fw.attach(p)
        else:
            p.set_solver("direct_scipy")
        p.nlsolve(dt=0.25, tmax=1.0, update_dt=False, tol_nr=1e-8, print_info=0)
        fields = [p.get_disp().copy(), np.asarray(a.sv["Stress"]).copy(), pb_ext(p)]
        if law_name != "ELISO":
            fields.append(np.asarray(a.sv["Wm"]).copy())
        if law_name in {"EPICP", "EPCHA", "ZENER_closed", "PRONK_closed"}:
            fields.append(np.asarray(a.sv["Statev"]).copy())
        if law_name == "NEOHC":
            fields.extend((
                np.asarray(a.sv["F"]).copy(),
                np.asarray(a.sv["PK2"]).copy(),
            ))
        return fields

    def pb_ext(p: fd.problem.NonLinear) -> np.ndarray:
        return p.get_ext_forces().copy()

    _compare_histories(
        run(use_warp=False), run(use_warp=True), rtol=1e-5, atol_scale=1e-5
    )


def test_3d_custom_python_law_hybrid() -> None:
    def run(*, use_warp: bool) -> list[np.ndarray]:
        fd.ModelingSpace("3D")
        mesh = fd.mesh.box_mesh(nx=4, ny=4, nz=4, elm_type="hex8")
        law = _PythonNonlinearElastic2D(young=1000.0, nu=0.3, beta=2000.0)
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh)
        p = fd.problem.NonLinear(a)
        p.bc.add("Dirichlet", mesh.node_sets["bottom"], "Disp", 0.0)
        p.bc.add("Dirichlet", mesh.node_sets["top"], "DispX", 0.05)
        p.set_nr_criterion("Force")
        if use_warp:
            fw.attach(p)
        else:
            p.set_solver("direct_scipy")
        p.nlsolve(dt=0.25, tmax=1.0, update_dt=False, tol_nr=1e-8, print_info=0)
        assert np.max(np.abs(a.sv["Stress"])) > 1.0
        return [p.get_disp().copy(), np.asarray(a.sv["Stress"]).copy()]

    _compare_histories(
        run(use_warp=False), run(use_warp=True), rtol=1e-7, atol_scale=1e-7
    )


def test_hybrid_solid_transpose_uses_the_adjoint_tangent() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    law = fd.constitutivelaw.ElasticIsotrop(1000.0, 0.3)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh)
    problem = fd.problem.NonLinear(assembly)
    backend = fw.attach(problem, mode="hybrid")
    assert isinstance(backend, fw.WarpHybridSolidBackend)
    rng = np.random.default_rng(42)
    assembly.sv["TangentMatrix"] = rng.normal(size=(6, 6, assembly.n_gauss_points))
    operator = backend.operator(assembly)
    assert operator is not None
    left, right = rng.normal(size=(2, problem.n_dof))
    forward = left @ (operator @ right)
    reverse = operator.rmatvec(left) @ right
    assert forward == pytest.approx(reverse, rel=1e-11, abs=1e-12)
    assert not np.isclose(forward, (operator @ left) @ right)


def test_lazy_statev_row1_and_user_proxy_auto_detach() -> None:
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(9, 9, elm_type="tri3")
    law = fd.constitutivelaw.Simcoon(
        "EPICP", np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0]), tangent_mode=2
    )
    a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    p: Any = fd.problem.NonLinear(a)
    p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    p.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.002)
    p.set_nr_criterion("Force")
    fw.attach(p)
    held = []
    p_snaps = []

    def cb(_pb: object) -> None:
        sv = a.sv["Statev"]
        assert isinstance(sv, fw.DeviceStatev)
        p_val = sv[1].copy()
        assert sv._full is None
        p_snaps.append(p_val)
        held.append(sv)

    p.nlsolve(
        dt=0.25, tmax=1.0, update_dt=False, tol_nr=1e-8, print_info=0, callback=cb
    )
    assert len(held) == 4
    assert np.max(p_snaps[0]) == 0.0
    assert np.max(p_snaps[-1]) > 0.0
    for proxy, exp_p in zip(held, p_snaps, strict=True):
        np.testing.assert_allclose(np.asarray(proxy)[1], exp_p, atol=1e-15)


def test_cyclic_unloading_reloading_2d() -> None:
    def run(*, use_warp: bool) -> list[np.ndarray]:
        fd.ModelingSpace("2Dplane")
        mesh = fd.mesh.rectangle_mesh(9, 9, elm_type="tri3")
        law = fd.constitutivelaw.Simcoon(
            "EPICP", np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0]), tangent_mode=2
        )
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
        p: Any = fd.problem.NonLinear(a)
        p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        p.bc.add(
            "Dirichlet",
            mesh.node_sets["right"],
            "DispX",
            0.0018,
            time_func=lambda t: np.sin(np.pi * t),
        )
        p.set_nr_criterion("Force")
        if use_warp:
            fw.attach(p)
        else:
            p.set_solver("direct_scipy")
        snaps = []
        p.nlsolve(
            dt=0.2,
            tmax=1.0,
            update_dt=False,
            tol_nr=1e-8,
            print_info=0,
            callback=lambda pb: snaps.extend([
                pb.get_disp().copy(),
                np.asarray(a.sv["Stress"]).copy(),
                a.sv["Statev"][1].copy(),
            ]),
        )
        return snaps

    _compare_histories(
        run(use_warp=False), run(use_warp=True), rtol=1e-6, atol_scale=1e-6
    )


def _make_tet10_box(n: int = 3) -> fd.Mesh:
    box = fd.mesh.box_mesh(nx=n, ny=n, nz=n, elm_type="hex8")
    ring = np.array([1, 2, 3, 7, 4, 5])
    tet4 = box.elements[
        :, [[i, j, 0, 6] for i, j in zip(ring, np.roll(ring, -1), strict=True)]
    ].reshape(-1, 4)
    # Fedoo Tet10 edge order (0,1), (1,2), (2,0), (0,3), (1,3), (2,3)
    pairs = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    edges = np.stack([tet4[:, list(p)] for p in pairs], axis=1)
    sorted_e = np.sort(edges, axis=-1).reshape(-1, 2)
    uniq_e, inv = np.unique(sorted_e, axis=0, return_inverse=True)
    mids = 0.5 * (box.nodes[uniq_e[:, 0]] + box.nodes[uniq_e[:, 1]])
    nodes = np.vstack([box.nodes, mids])
    tet10 = np.hstack([tet4, len(box.nodes) + inv.reshape(-1, 6)])
    nsets = {
        "bottom": np.where(np.isclose(nodes[:, 2], 0.0))[0],
        "top": np.where(np.isclose(nodes[:, 2], 1.0))[0],
    }
    return fd.Mesh(nodes, tet10.astype(int), "tet10", node_sets=nsets)


def test_3d_tet10_neohc_matches_fedoo() -> None:
    def run(*, use_warp: bool) -> list[np.ndarray]:
        fd.ModelingSpace("3D")
        mesh = _make_tet10_box(3)
        law = fd.constitutivelaw.Simcoon(
            "NEOHC", np.array([3.0, 150.0]), tangent_mode=2
        )
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law, nlgeom="TL"), mesh)
        p = fd.problem.NonLinear(a, nlgeom="TL")
        p.bc.add("Dirichlet", mesh.node_sets["bottom"], "Disp", 0.0)
        p.bc.add("Dirichlet", mesh.node_sets["top"], "Disp", [0.1, 0.04, 0.0])
        p.set_nr_criterion("Force")
        if use_warp:
            be = fw.attach(p)
            assert isinstance(be, fw.WarpSolidExecutionBackend)
        else:
            p.set_solver("direct_scipy")
        p.nlsolve(dt=0.5, tmax=1.0, update_dt=False, tol_nr=1e-8, print_info=0)
        return [
            p.get_disp().copy(),
            np.asarray(a.sv["Stress"]).copy(),
            np.asarray(a.sv["F"]).copy(),
        ]

    _compare_histories(
        run(use_warp=False), run(use_warp=True), rtol=1e-6, atol_scale=1e-6
    )


def test_mpc_problem_falls_back_cleanly_to_hybrid() -> None:
    def run(*, use_warp: bool) -> list[np.ndarray]:
        fd.ModelingSpace("2Dplane")
        mesh = fd.mesh.rectangle_mesh(9, 9, elm_type="tri3")
        law = fd.constitutivelaw.ElasticIsotrop(210000.0, 0.3)
        a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
        p = fd.problem.NonLinear(a)
        left = mesh.node_sets["left"]
        right = mesh.node_sets["right"]
        p.bc.add("Dirichlet", left, "Disp", 0.0)
        p.bc.add("Dirichlet", [int(right[0])], "DispX", 0.01)
        # Tie horizontal motion on the right edge to the first node.
        slaves = [int(nd) for nd in right[1:]]
        masters = [int(right[0])] * len(slaves)
        ones = np.ones(len(slaves))
        p.bc.mpc([slaves, masters], ["DispX", "DispX"], [ones, -ones])
        p.set_nr_criterion("Force")
        if use_warp:
            be = fw.attach(p)
            assert isinstance(be, fw.WarpHybridPlaneBackend)
        else:
            p.set_solver("direct_scipy")
        p.nlsolve(dt=0.5, tmax=1.0, update_dt=False, tol_nr=1e-8, print_info=0)
        return [p.get_disp().copy(), np.asarray(a.sv["Stress"]).copy()]

    _compare_histories(
        run(use_warp=False), run(use_warp=True), rtol=1e-8, atol_scale=1e-8
    )


def test_periodic_linear_laminate_matches_analytical() -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=5, ny=5, nz=5, elm_type="hex8")
    phases_mat = np.array([[100.0, 40.0], [250.0, 120.0]])
    z_mid = mesh.nodes[mesh.elements, 2].mean(axis=1)
    mat = phases_mat[(z_mid > 0.5).astype(int)]

    def iso_c(k: float, g: float) -> np.ndarray:
        c = np.diag([2.0 * g] * 3 + [g] * 3)
        c[:3, :3] += k - 2.0 * g / 3.0
        return c

    c0, c1 = iso_c(*phases_mat[0]), iso_c(*phases_mat[1])
    idx = [2, 4, 5]
    jump = np.linalg.solve((c0 + c1)[np.ix_(idx, idx)], (c1 - c0)[idx])
    c_exact = 0.5 * (c0 + c1 + (c0 - c1)[:, idx] @ jump)

    c_diag = fw.periodic_effective_stiffness(mesh, mat, multigrid=False)
    c_mg = fw.periodic_effective_stiffness(mesh, mat, multigrid=True)
    np.testing.assert_allclose(c_diag, c_exact, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(c_mg, c_exact, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("law_name", ["NEOHC", "EPCHA", "PRONK_closed"])
def test_periodic_nonlinear_rve_multigrid_matches_diag(law_name: str) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=5, ny=5, nz=5, elm_type="hex8")
    centers = mesh.nodes[mesh.elements].mean(axis=1)
    phases = (np.linalg.norm(centers - 0.5, axis=1) < 0.31).astype(np.int32)
    if law_name == "NEOHC":
        p0 = np.array([3.0, 150.0])
        p1 = p0 * 1.8
        hist = np.array([[[0, 0, 0.05 * s], [0, 0, 0], [0, 0, 0]] for s in (1, 2)])
    elif law_name == "EPCHA":
        p0 = np.array([
            70000.0,
            0.3,
            0.0,
            200.0,
            100.0,
            10.0,
            5000.0,
            50.0,
            2000.0,
            20.0,
        ])
        p1 = p0.copy()
        p1[[0, 3, 4, 6, 8]] *= 1.6
        hist = np.array([[[0, 0, 0.008 * s], [0, 0, 0], [0, 0, 0]] for s in (1, 2)])
    else:
        p0 = np.array([
            3000.0,
            0.3,
            0.0,
            2.0,
            1000.0,
            0.25,
            200.0,
            100.0,
            500.0,
            0.2,
            400.0,
            250.0,
        ])
        p1 = p0.copy()
        p1[[0, 4, 6, 7, 8, 10, 11]] *= 2.0
        hist = np.array([[[0, 0, 0.01 * s], [0, 0, 0], [0, 0, 0]] for s in (1, 2)])

    r_diag = fw.periodic_rve_solve(
        mesh, law_name, np.stack([p0, p1]), phases, hist, multigrid=False
    )
    r_mg = fw.periodic_rve_solve(
        mesh, law_name, np.stack([p0, p1]), phases, hist, multigrid=True
    )
    np.testing.assert_allclose(
        r_mg["macro_stress"], r_diag["macro_stress"], rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(
        r_mg["fluctuation"], r_diag["fluctuation"], rtol=1e-7, atol=1e-7
    )


@pytest.mark.parametrize("p", [2e-7, 1e-6, 3e-4])
def test_periodic_root_j2_matches_prescribed_plastic_strain(p: float) -> None:
    """Choose a pure shear so the scalar return equation has a known solution."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 0.5])
    shear = props[0] / (2 * (1 + props[1]))
    hardening = np.sqrt(p) if p >= 1e-6 else 1500 * p - 5e8 * p**2
    yield_strength = props[3] + props[4] * hardening
    history = np.zeros((1, 3, 3))
    history[0, 0, 1] = (yield_strength + 3 * shear * p) / (np.sqrt(3) * shear)
    out = fw.periodic_rve_solve(
        mesh, "EPICP", props, np.zeros(mesh.n_elements, dtype=np.int32), history
    )
    expected = np.zeros(6)
    expected[3] = yield_strength / np.sqrt(3)
    np.testing.assert_allclose(out["macro_stress"][0], expected, atol=1e-10, rtol=1e-12)
