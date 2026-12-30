"""Evaluate the cubic level set on the CPU where Meshers supplies its batches."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import warp as wp

from fedoo_warp._typing import kernel  # ruff: ignore[import-private-name] - Use the project's Warp kernel decorator.

if TYPE_CHECKING:
    from typing import Any

    Scalars = Weights = Gradients = Position = Any
else:
    Position = wp.vec3d
    Scalars = wp.array[wp.float64]
    Weights = wp.vec4d
    Gradients = wp.array2d[wp.float64]

DIMENSIONS = 3
# Avoid fused operations at the surface where last-bit differences can affect meshing.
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
def _dweights(t: wp.float64) -> Weights:
    one = wp.float64(1.0)
    half = wp.float64(0.5)
    two = wp.float64(2.0)
    three_halves = wp.float64(1.5)
    z = one - t
    t2 = t * t
    da = -half * z * z
    db = -two * t + three_halves * t2
    dc = half + t - three_halves * t2
    return wp.vec4d(da, db, dc, half * t2)


@wp.func
def _wrap(p: wp.float64, size: int) -> wp.float64:
    x = p * wp.float64(size)
    wrapped = x - wp.floor(x / wp.float64(size)) * wp.float64(size)
    if wrapped >= wp.float64(0.0) and wrapped < wp.float64(size):
        return wp.float64(wrapped)
    return wp.float64(0.0)


@wp.func
def _row(coeff: Scalars, start: int) -> Weights:
    return wp.vec4d(coeff[start], coeff[start + 1], coeff[start + 2], coeff[start + 3])


@kernel
def _sample(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Consume the three coordinate arrays supplied by Meshers directly.
    coeff: Scalars, size: int, x: Scalars, y: Scalars, z: Scalars, out: Scalars
) -> None:
    idx = wp.tid()
    if not (wp.isfinite(x[idx]) and wp.isfinite(y[idx]) and wp.isfinite(z[idx])):
        out[idx] = wp.float64(wp.nan)
        return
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
        plane = wp.float64(0.0)
        for j in range(4):
            row = base + (i * stride + j) * stride
            line = _row(coeff, row)
            plane += wy[j] * wp.dot(line, wz)
        value += wx[i] * plane
    out[idx] = value


@kernel
def _gradient(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - Differentiate all three axes over one shared stencil.
    coeff: Scalars, size: int, x: Scalars, y: Scalars, z: Scalars, out: Gradients
) -> None:
    idx = wp.tid()
    if not (wp.isfinite(x[idx]) and wp.isfinite(y[idx]) and wp.isfinite(z[idx])):
        for axis in range(3):
            out[idx, axis] = wp.float64(wp.nan)
        return
    values = value_gradient(coeff, size, wp.vec3d(x[idx], y[idx], z[idx]))
    for axis in range(3):
        out[idx, axis] = values[axis + 1]


@wp.func
def value_gradient(  # ruff: ignore[too-many-locals] - Reuse the spline stencil for the three derivatives.
    coeff: Scalars, size: int, point: Position
) -> Weights:
    """Evaluate the spline and its gradient on a shared stencil."""
    x, y, z = point[0], point[1], point[2]
    u = _wrap(x, size)
    v = _wrap(y, size)
    w = _wrap(z, size)
    wx, dx = _weights(u - wp.floor(u)), _dweights(u - wp.floor(u))
    wy, dy = _weights(v - wp.floor(v)), _dweights(v - wp.floor(v))
    wz, dz = _weights(w - wp.floor(w)), _dweights(w - wp.floor(w))
    stride = size + 3
    base = (int(u) * stride + int(v)) * stride + int(w)
    total = wp.float64(0.0)
    gx = wp.float64(0.0)
    gy = wp.float64(0.0)
    gz = wp.float64(0.0)
    for i in range(4):
        plane = wp.float64(0.0)
        plane_y = wp.float64(0.0)
        plane_z = wp.float64(0.0)
        for j in range(4):
            line = _row(coeff, base + (i * stride + j) * stride)
            value = wp.dot(line, wz)
            plane += wy[j] * value
            plane_y += dy[j] * value
            plane_z += wy[j] * wp.dot(line, dz)
        total += wx[i] * plane
        gx += dx[i] * plane
        gy += wx[i] * plane_y
        gz += wx[i] * plane_z
    # Each unit-cell coordinate traverses size knot intervals.
    return wp.vec4d(
        total, gx * wp.float64(size), gy * wp.float64(size), gz * wp.float64(size)
    )


class PeriodicSpline:
    """Reuse CPU buffers for sequential batches of a single periodic remesh."""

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

        self._reserve(4096)  # Default Meshers batch size.

    def _reserve(self, count: int) -> None:
        # Keep CPU launches bound to the same storage across batches of a remesh.
        self._coords = np.empty((DIMENSIONS, count))
        self._values = np.empty(count)
        self._gradients = np.empty((count, DIMENSIONS))
        self._value_cmd = self._record(self._values)
        self._gradient_cmd = self._record(self._gradients)

    def _record(self, output: np.ndarray) -> wp.Launch:
        buffers = [
            wp.array(a, dtype=wp.float64, copy=False, device="cpu")
            for a in (*self._coords, output)
        ]
        op = _sample if output.ndim == 1 else _gradient
        return cast(
            "wp.Launch",
            wp.launch(
                op,
                1,
                inputs=[self.coeff, self.size, *buffers],
                device="cpu",
                record_cmd=True,
            ),
        )

    def __call__(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Evaluate the scalar field at one batch of points."""
        self._prepare(x, y, z)
        return _run(self._value_cmd, self._values, len(x))

    def gradient(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Return derivatives with respect to the three unit-cell coordinates."""
        self._prepare(x, y, z)
        return _run(self._gradient_cmd, self._gradients, len(x))

    def _prepare(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
        if x.ndim != 1 or x.shape != y.shape or x.shape != z.shape:
            msg = "Expected three equal-length coordinate vectors"
            raise ValueError(msg)
        if len(x) > len(self._values):
            self._reserve(len(x))
        self._coords[0, : len(x)] = x
        self._coords[1, : len(x)] = y
        self._coords[2, : len(x)] = z


def _run(cmd: wp.Launch, output: np.ndarray, count: int) -> np.ndarray:
    if count:
        cmd.set_dim(count)
        cmd.launch()
    return output[:count].copy()
