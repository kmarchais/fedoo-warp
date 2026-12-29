"""Check periodic control transfer, topology counts and the wall filter."""

import numpy as np

from examples.periodic_topology import euler, initial, sample, transfer, wall


def test_seam_and_transpose() -> None:
    field = initial()
    points = np.array([
        [0.97, 0.5, 0.006],
        [0.15, 0.0, 0.66],
        [0.15, 1.0, 0.66],
        [0.3, 0.24, 0.71],
    ])
    values = sample(field, points)
    np.testing.assert_allclose(values[1], values[2])
    matrix = transfer(points, len(field))
    np.testing.assert_allclose(matrix @ field.ravel(), values, atol=1.0e-14)
    seed = np.arange(len(points))
    np.testing.assert_allclose((matrix.T @ seed) @ field.ravel(), values @ seed)


def test_periodic_opening() -> None:
    slab = np.zeros((32,) * 3, dtype=bool)
    slab[:2] = True
    assert wall(slab, 0.125) > 1.0
    slab[-3:] = True
    assert wall(slab, 0.125) <= 1.0
    assert euler(slab) == 0
    slab[:, 9:13, 9:13] = False
    assert euler(slab) == -1


def test_components() -> None:
    solid = np.zeros((20,) * 3, dtype=bool)
    solid[3:7, 3:7, 3:7] = True
    solid[12:16, 12:16, 12:16] = True
    assert euler(solid) == 2
