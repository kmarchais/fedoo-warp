"""Check the extra multilevel terms on the constrained displacement space."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from fedoo_warp.solid_grid import grid_side, solid_bpx


def coords(side: int) -> np.ndarray:
    z, y, x = np.indices((side, side, side))
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()]).astype(float)


def test_lattice_fallback() -> None:
    xyz = coords(9)
    assert grid_side(xyz) == 9
    assert grid_side(xyz[::-1]) == 0
    assert grid_side(coords(10)) == 0
    xyz[31, 1] += 0.01
    assert grid_side(xyz) == 0


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("side", [9, 13])
def test_multilevel_preconditioner_is_symmetric_positive_on_free_dofs(
    side: int,
) -> None:
    xyz = coords(side)
    fixed = np.column_stack([xyz[:, 0] == 0, xyz[:, 1] == 0, xyz[:, 2] == 0])
    fixed[42, 0] = True
    with wp.ScopedDevice("cuda:0"):
        free = (~fixed).astype(float)
        op = solid_bpx(side, wp.array(free, dtype=wp.vec3d), free)

        def apply(r: np.ndarray) -> np.ndarray:
            y = wp.zeros(side**3, dtype=wp.vec3d)
            op.matvec(wp.array(r, dtype=wp.vec3d), y, y, 1.0, 0.0)
            return y.numpy()

        x, y = np.random.default_rng(42).standard_normal((2, *fixed.shape)) * free
        bx, by = apply(x), apply(y)
        np.testing.assert_array_equal(bx[fixed], 0)
        np.testing.assert_allclose(np.vdot(x, by), np.vdot(y, bx), rtol=1.0e-12)
        assert np.vdot(x, bx) > 0
