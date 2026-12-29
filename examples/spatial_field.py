"""Trilinear wall-width controls for implicit gyroid optimization."""

from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix

CORNERS = np.array(list(product(range(2), repeat=3)))
DIMENSION = 3
MIN_SIZE = 2


def interpolate(
    design: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Evaluate the same physical field at any meshing resolution."""
    coordinates = np.stack((x, y, z)) * (len(design) - 1)
    return map_coordinates(design, coordinates, order=1, mode="nearest")


def weights(points: np.ndarray, size: int) -> csr_matrix:
    """Construct eight control weights per point, including upper box faces."""
    if size < MIN_SIZE:
        msg = "Use at least two controls per axis"
        raise ValueError(msg)
    grid = np.clip(points, 0.0, 1.0) * (size - 1)
    lower = np.minimum(grid.astype(np.int64), size - 2)
    fraction = (grid - lower)[:, None, :]
    coefficients = np.where(CORNERS, fraction, 1 - fraction).prod(axis=2)
    indices = np.ravel_multi_index(
        (lower[:, None, :] + CORNERS).transpose(2, 0, 1), (size,) * DIMENSION
    )
    return csr_matrix(
        (
            coefficients.ravel(),
            indices.ravel(),
            np.arange(len(points) + 1) * len(CORNERS),
        ),
        shape=(len(points), size**DIMENSION),
    )


def direction(
    points: np.ndarray, size: int, force: np.ndarray, volume: np.ndarray
) -> np.ndarray:
    """Project a smoothed ascent step onto the constant-volume tangent plane."""
    matrix = weights(points, size)
    shape = (size,) * DIMENSION
    load = (matrix.T @ force).reshape(shape)
    normal = (matrix.T @ volume).reshape(shape)
    smooth = gaussian_filter(normal, 1.0)
    denominator = np.sum(smooth * normal)
    if not denominator > 0:
        msg = "No volume-changing spatial direction"
        raise ValueError(msg)
    step = gaussian_filter(load, 1.0) - smooth * (np.sum(load * smooth) / denominator)
    scale = np.max(abs(step))
    if not np.isfinite(scale) or scale <= 0:
        msg = "No feasible spatial direction"
        raise ValueError(msg)
    return step / scale
