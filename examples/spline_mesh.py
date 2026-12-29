"""Evaluate the cubic level set on the CPU where Meshers supplies its batches."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from fedoo_warp._typing import kernel  # ruff: ignore[import-private-name] - Use the project's Warp kernel decorator.

if TYPE_CHECKING:
    from typing import Any

    Scalars = Weights = Any
else:
    Scalars = wp.array[wp.float64]
    Weights = wp.vec4d

DIMENSIONS = 3
# Keep SciPy's summation order. A last-bit difference can change a meshing decision.
wp.set_module_options({"enable_backward": False, "fuse_fp": False})


@wp.func
def _weights(t: wp.float64) -> Weights:
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    three = wp.float64(3.0)
    four = wp.float64(4.0)
    six = wp.float64(6.0)
    z = one - t
    a = z * z * z / six
    b = (t * t * (t - two) * three + four) / six
    c = (z * z * (z - two) * three + four) / six
    return wp.vec4d(a, b, c, one - a - b - c)


@wp.func
def _wrap(p: wp.float64, size: int) -> wp.float64:
    x = p * wp.float64(size)
    wrapped = x - wp.floor(x / wp.float64(size)) * wp.float64(size)
    if wrapped >= wp.float64(0.0) and wrapped < wp.float64(size):
        return wp.float64(wrapped)
    return wp.float64(0.0)


@kernel
def _sample(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Consume the three coordinate arrays supplied by Meshers directly.
    coeff: Scalars, size: int, x: Scalars, y: Scalars, z: Scalars, out: Scalars
) -> None:
    idx = wp.tid()
    u = _wrap(x[idx], size)
    v = _wrap(y[idx], size)
    w = _wrap(z[idx], size)
    wx = _weights(u - wp.floor(u))
    wy = _weights(v - wp.floor(v))
    wz = _weights(w - wp.floor(w))
    # Halo padding maps the four consecutive entries to -1, 0, 1, 2.
    stride = size + 3
    base = (int(u) * stride + int(v)) * stride + int(w)
    value = wp.float64(0.0)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                value += (
                    coeff[base + (i * stride + j) * stride + k] * wx[i] * wy[j] * wz[k]
                )
    out[idx] = value


class PeriodicSpline:
    """Reuse one periodic coefficient halo across all batches of a remesh."""

    def __init__(self, field: np.ndarray) -> None:
        if (
            field.ndim != DIMENSIONS
            or min(field.shape) < 1
            or len(set(field.shape)) > 1
        ):
            msg = "Expected a cubic coefficient lattice"
            raise ValueError(msg)
        self.size = len(field)
        padded = np.pad(field, (1, 2), mode="wrap")
        self.coeff = wp.array(
            padded.ravel(), dtype=wp.float64, device="cpu", copy=False
        )

    def __call__(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Evaluate one batch on the host without any device transfers."""
        if x.ndim != 1 or x.shape != y.shape or x.shape != z.shape:
            msg = "Expected three equal-length coordinate vectors"
            raise ValueError(msg)
        result = np.empty(len(x))
        buffers = [
            wp.array(a, dtype=wp.float64, copy=False, device="cpu")
            for a in (x, y, z, result)
        ]
        wp.launch(
            _sample, len(x), inputs=[self.coeff, self.size, *buffers], device="cpu"
        )
        return result
