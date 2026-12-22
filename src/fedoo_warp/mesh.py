"""Vectorized structured mesh construction compatible with Fedoo tri3 ordering."""

from __future__ import annotations

import fedoo as fd
import numpy as np


def rectangle_tri3(
    nx: int,
    ny: int,
    x_min: float = 0.0,
    x_max: float = 1.0,
    y_min: float = 0.0,
    y_max: float = 1.0,
) -> fd.Mesh:
    """Build a Fedoo mesh with nx by ny nodes."""
    if (
        min(nx, ny) < 2
        or nx * ny > np.iinfo(np.int32).max
        or not x_min < x_max
        or not y_min < y_max
    ):
        msg = "invalid rectangle dimensions"
        raise ValueError(msg)
    nodes = np.empty((ny, nx, 2))
    nodes[:, :, 0] = np.linspace(x_min, x_max, nx)
    nodes[:, :, 1] = np.linspace(y_min, y_max, ny)[:, None]
    node_ids = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
    triangles = np.empty((ny - 1, 2, nx - 1, 3), dtype=np.int32)
    triangles[:, 0, :, 0] = node_ids[:-1, :-1]
    triangles[:, 0, :, 1] = triangles[:, 1, :, 0] = node_ids[:-1, 1:]
    triangles[:, 0, :, 2] = triangles[:, 1, :, 2] = node_ids[1:, :-1]
    triangles[:, 1, :, 1] = node_ids[1:, 1:]
    node_sets = {
        "bottom": node_ids[0].tolist(),
        "top": node_ids[-1].tolist(),
        "left": node_ids[:, 0].tolist(),
        "right": node_ids[:, -1].tolist(),
    }
    return fd.Mesh(
        nodes.reshape(-1, 2), triangles.reshape(-1, 3), "tri3", node_sets=node_sets
    )
