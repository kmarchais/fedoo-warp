from __future__ import annotations

import fedoo as fd
import numpy as np

from benchmarks.dynamics import case
from benchmarks.experiments.mesh import rectangle_tri3
from benchmarks.reference import Reference


def test_fedoo_stiffness(device: str) -> None:
    fd.ModelingSpace("2Dplane")
    mesh, s = case(9, device, 1.0)
    a = fd.Assembly.create(
        fd.weakform.StressEquilibrium(fd.constitutivelaw.ElasticIsotrop(210000.0, 0.3)),
        mesh,
    )
    fd.problem.Linear(a)
    k = a.get_global_matrix()
    s.run(25)
    np.testing.assert_allclose(
        s.internal.numpy().ravel(), k @ s.u.numpy().ravel(), atol=1e-14
    )
    assert s.steps == 25
    assert not s.u.numpy()[:, mesh.node_sets["left"]].any()


def test_plastic_dynamics(device: str) -> None:
    mesh, s = case(8, device)
    t = mesh.elements
    ref = Reference(len(t))
    x = mesh.nodes[t]
    basis = np.concatenate([np.ones((*t.shape, 1)), x], axis=2)
    grad = np.linalg.inv(basis)[:, 1:, :]
    area = abs(np.linalg.det(basis)) / 2
    mass = np.bincount(t.ravel(), np.repeat(area / 3, 3))
    u = np.zeros_like(mesh.nodes)
    v = u.copy()
    internal = u.copy()
    dt = 0.0004 / 7
    external = s.external.numpy().T
    for i in range(33):
        v += (external - internal) / mass[:, None] * dt * (0.5 if i == 0 else 1.0)
        v[mesh.node_sets["left"]] = 0
        u += dt * v
        du = grad @ u[t]
        e = np.zeros((6, len(t)))
        e[0], e[1], e[3] = du[:, 0, 0], du[:, 1, 1], du[:, 0, 1] + du[:, 1, 0]
        stress = ref.update(e)
        tensor = stress[[0, 3, 3, 1]].T.reshape(-1, 2, 2)
        internal.fill(0.0)
        np.add.at(internal, t, (grad.transpose(0, 2, 1) @ tensor) * area[:, None, None])
        if i % 8 == 0:
            s.run(1 if i == 0 else 8)
            np.testing.assert_allclose(s.u.numpy().T, u, atol=1e-12, rtol=1e-9)
            np.testing.assert_allclose(
                s.material.stress.numpy(), stress, atol=1e-6, rtol=1e-9
            )
    assert ref.state[1].max() > 0


def test_mesh() -> None:

    for nx, ny in [(2, 2), (4, 7), (33, 29)]:
        expected = fd.mesh.rectangle_mesh(nx, ny, -3.0, 2.0, 1.0, 6.0, elm_type="tri3")
        actual = rectangle_tri3(nx, ny, -3.0, 2.0, 1.0, 6.0)
        np.testing.assert_array_equal(actual.nodes, expected.nodes)
        np.testing.assert_array_equal(actual.elements, expected.elements)
        assert actual.node_sets == expected.node_sets
