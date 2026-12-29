"""Verify the spatial field and its transpose independently of the nonlinear solver."""

import numpy as np
import pytest

from examples.level_set import valid_width
from examples.spatial_field import direction, interpolate, weights


def test_transfer_and_transpose() -> None:
    points = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.13, 0.53, 0.9],
        [0.231, 1.0, 0.51],
        [0.0, 0.37, 0.46],
    ])
    field = np.sin(np.arange(4096)).reshape(16, 16, 16)
    values = interpolate(field, *points.T)
    matrix = weights(points, 16)
    np.testing.assert_allclose(matrix @ field.ravel(), values, atol=1.0e-14)
    np.testing.assert_allclose(matrix @ np.ones(field.size), 1.0)
    seed = np.arange(len(points))
    np.testing.assert_allclose(
        values @ seed, field.ravel() @ (matrix.T @ seed), atol=1.0e-14
    )


def test_volume_projection() -> None:
    points = np.linspace(0.01, 0.99, 300).reshape(-1, 3)
    force = np.sin(points[:, 0] * 8.0)
    volume = points[:, 1] ** 2
    step = direction(points, 16, force, volume)
    change = interpolate(step, *points.T)
    np.testing.assert_allclose(change @ volume, 0.0, atol=1.0e-12)
    assert change @ force > 0


def test_controls() -> None:
    with pytest.raises(ValueError, match="cubic"):
        valid_width(np.zeros((2, 3, 4)))
    field = np.zeros((16, 16, 16))
    assert valid_width(field)
    field[3, 5, 7] = -0.5
    assert not valid_width(field)
