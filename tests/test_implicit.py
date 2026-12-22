from __future__ import annotations

from copy import copy

import fedoo as fd
import numpy as np
import pytest

from benchmarks.implicit import plate
from benchmarks.reference import Reference
from benchmarks.upstream import FACTORS, run


def test_newton(device: str) -> None:
    mesh, s = plate(7, device)
    fd.ModelingSpace("2Dplane")
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(fd.constitutivelaw.ElasticIsotrop(210000.0, 0.3)),
        mesh,
    )
    fd.problem.Linear(assembly)
    k = assembly.get_global_matrix()
    free = s.free.numpy().astype(bool)
    force = s.external.numpy().ravel()[free]
    t = mesh.elements
    basis = np.concatenate([np.ones((*t.shape, 1)), mesh.nodes[t]], axis=2)
    grad = np.linalg.inv(basis)[:, 1:, :]
    area = abs(np.linalg.det(basis)) / 2
    b = np.zeros((len(t), 6, 2 * s.n))
    for i, nodes in enumerate(t):
        dx, dy = grad[i]
        b[i, 0, nodes] = dx
        b[i, 1, nodes + s.n] = dy
        b[i, 3, nodes] = dy
        b[i, 3, nodes + s.n] = dx
    b = b[:, :, free]
    ref = Reference(len(t))
    u = np.zeros_like(force)
    for factor in (0.5, 0.85, 1.0, 0.5, 0.0):
        for iteration in range(15):
            trial = copy(ref)
            stress = trial.update((b @ u).T)
            residual = factor * force - np.einsum("eij,ie,e->j", b, stress, area)
            if np.linalg.norm(residual) < 1e-10:
                ref = trial
                break
            tangent = trial.tangent.transpose(2, 0, 1)
            stiffness = (
                k.toarray()[free][:, free]
                if not iteration
                else (b.transpose(0, 2, 1) @ tangent @ b * area[:, None, None]).sum(
                    axis=0
                )
            )
            u += np.linalg.solve(stiffness, residual)
        else:
            pytest.fail("reference Newton failed")
        history = s.solve(factor)
        assert history[-1] < 1e-6
        np.testing.assert_allclose(s.u.numpy().ravel()[free], u, atol=1e-11)
        np.testing.assert_allclose(s.material.state.numpy(), ref.state, atol=1e-10)
        np.testing.assert_allclose(s.material.stress.numpy(), ref.s, atol=1e-6)
    assert ref.state[1].max() > 0


def test_failed_step_preserves_state(device: str) -> None:
    _, s = plate(9, device)
    s.solve(0.5)
    fields = (s.u, s.material.state, s.material.stress, s.strain, s.internal)
    saved = [a.numpy().copy() for a in fields]
    with pytest.raises(RuntimeError, match="Newton failed"):
        s.solve(1.0, maxiter=1)
    assert s.factor == 0.5
    for a, b in zip(fields, saved, strict=True):
        np.testing.assert_array_equal(a.numpy(), b)
    s.solve(0.85)


def test_bpx_upstream(device: str) -> None:

    reference, _ = run(9, "fedoo")
    _, s = plate(9, device, preconditioner="bpx")
    for factor, (u, stress, p) in zip(FACTORS, reference, strict=True):
        s.solve(factor)
        assert s.cg_iterations
        np.testing.assert_allclose(s.u.numpy(), u, atol=1e-11, rtol=1e-8)
        np.testing.assert_allclose(
            s.material.stress.numpy(), stress, atol=2e-6, rtol=1e-8
        )
        np.testing.assert_allclose(
            s.material.state.numpy()[1], p, atol=1e-10, rtol=1e-8
        )


def test_bpx_grid_rejected(device: str) -> None:
    with pytest.raises(ValueError, match="nodes per side"):
        plate(8, device, preconditioner="bpx")


def test_bpx_reduces_iterations(device: str) -> None:
    _, plain = plate(17, device)
    _, multi = plate(17, device, preconditioner="bpx")
    for solver in (plain, multi):
        solver.solve(0.5)
    assert sum(multi.cg_iterations) < sum(plain.cg_iterations)
    np.testing.assert_allclose(plain.u.numpy(), multi.u.numpy(), rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("precision", ["float64", "mixed"])
def test_graph_precision_history(device: str, precision: str) -> None:

    _, reference = plate(9, device, "bpx")
    _, solver = plate(9, device, "bpx", precision=precision, graph_cg=True)
    assert solver.u.numpy().dtype == np.float64
    assert solver.linear_grad.numpy().dtype == (
        np.float32 if precision == "mixed" else np.float64
    )
    for factor in FACTORS:
        reference.solve(factor)
        residual = solver.solve(factor)[-1]
        assert residual <= max(1e-11, 1e-8 * solver.scale * factor)
        np.testing.assert_allclose(
            solver.u.numpy(), reference.u.numpy(), atol=1e-10, rtol=1e-7
        )
        np.testing.assert_allclose(
            solver.material.stress.numpy(),
            reference.material.stress.numpy(),
            atol=1e-5,
            rtol=1e-7,
        )
        np.testing.assert_allclose(
            solver.material.state.numpy(),
            reference.material.state.numpy(),
            atol=1e-9,
            rtol=1e-7,
        )


def test_single_precision_opt_in(device: str) -> None:
    _, solver = plate(9, device, "bpx", precision="float32")
    assert solver.u.numpy().dtype == np.float32
    assert solver.material.stress.numpy().dtype == np.float32
    assert solver.solve(0.5, atol=0.02)[-1] <= 0.02
    with pytest.raises(ValueError, match="invalid precision"):
        plate(9, device, precision="half")
    with pytest.raises(ValueError, match="invalid inner tolerance"):
        plate(9, device, linear_rtol=0.0)
