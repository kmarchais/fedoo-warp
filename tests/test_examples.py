"""Check the first solve on released Fedoo and the optional integration hooks."""

from importlib import import_module
from unittest.mock import patch

import fedoo as fd
import numpy as np
import pytest
import warp as wp

import fedoo_warp as fw
from examples.linear import tension


def test_tension(device: str) -> None:
    tension(device=device)


@pytest.mark.skipif(
    not hasattr(fd.Problem, "constraints"), reason="requires prepared solver support"
)
def test_one_matrix_for_two_loads(device: str) -> None:
    with patch.object(fw.solve, "prepare", wraps=fw.solve.prepare) as prepare:
        tension(device=device, reuse=True)
    prepare.assert_called_once()


@pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires Fedoo increment support and CUDA",
)
@pytest.mark.parametrize("case", ["plate", "gyroid"])
def test_field_history(case: str) -> None:
    pytest.importorskip("simcoon_warp")
    if case == "gyroid":
        pytest.importorskip("meshers")
    fields = import_module("examples.fields")
    mesh = fields.plate() if case == "plate" else fields.gyroid()
    displacement, plastic = fields.solve(mesh, steps=4)
    assert displacement.shape == (5, *mesh.nodes.shape)
    assert plastic.shape == (5, mesh.n_elements)
    assert np.isfinite(displacement).all()
    assert np.isfinite(plastic).all()
    assert np.all(plastic[0] == 0)
    assert plastic[-1].max() > 0
    assert np.diff(plastic, axis=0).min() >= -1e-14
    face, axis, travel = ("right", 0, 0.3) if case == "plate" else ("top", 2, -0.006)
    np.testing.assert_allclose(
        displacement[:, mesh.node_sets[face], axis].mean(axis=1),
        np.linspace(0.0, travel, 5),
        atol=1e-12,
    )
