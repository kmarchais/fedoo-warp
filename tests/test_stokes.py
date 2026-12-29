"""Verify periodic Stokes transport with independent flow solutions."""

import numpy as np
import pytest
import warp as wp

from examples import stokes


def test_parallel_plates() -> None:
    # For u=y(b-y)/2 the reflected ghost shifts samples by h²/8.
    # Midpoint quadrature contributes h²/24, giving b*h²/6 in total.
    errors = []
    for side in (12, 24):
        void = np.indices((side,) * 3)[1] < side // 2
        measured = stokes.permeability(void)
        exact = 0.5**3 / 12
        discrete = exact + 0.5 / (6 * side**2)
        np.testing.assert_allclose(
            measured, np.diag([discrete, 0.0, discrete]), atol=1.0e-11, rtol=1.0e-7
        )
        errors.append(measured[0, 0] - exact)
    np.testing.assert_allclose(errors[0] / errors[1], 4, rtol=1.0e-4)


def test_closed_chamber_crossing_seam() -> None:
    mask = np.zeros((12,) * 3, dtype=bool)
    mask[2:10, 2:10, 2:10] = True
    with wp.ScopedDevice("cpu"):
        tensor = stokes.permeability(np.roll(mask, 6, 0))
    np.testing.assert_allclose(tensor, 0, atol=1.0e-11)


def test_diagonal_flow_and_translation() -> None:
    x, y, _ = np.indices((12,) * 3)
    mask = (x - y) % 12 < 6
    tensor = stokes.permeability(mask)
    assert tensor[0, 0] > 0
    np.testing.assert_allclose(tensor[:2, :2], tensor[0, 0], atol=1.0e-11)
    np.testing.assert_allclose(
        stokes.permeability(np.roll(mask, 3, axis=1)), tensor, atol=1.0e-11
    )
    flow = stokes.Stokes(mask, 120).solve(0, keep_faces=True)
    assert flow.faces is not None
    np.testing.assert_allclose(
        flow.faces[..., 0].mean(axis=(1, 2)), tensor[0, 0], atol=1.0e-11
    )
    assert np.all(flow.faces[~mask] == 0)


def test_invalid_pore_cells() -> None:
    for void in (
        np.ones((4,) * 3, dtype=bool),
        np.zeros((4,) * 3, dtype=bool),
        np.eye(4, dtype=bool),
    ):
        with pytest.raises(ValueError, match="cubic"):
            stokes.permeability(void)
