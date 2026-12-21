"""Unit-thickness, plane-strain tri3 dynamics with lumped mass."""

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from simcoon_warp.plasticity import EPICP, return_point

if TYPE_CHECKING:
    from typing import Protocol

    class Field(Protocol):
        """Warp kernel arrays have a callable scalar dtype."""

        dtype: type

        def __getitem__(self, key) -> Any: ...
        def __setitem__(self, key, value) -> None: ...

    Index = Vector = Field
else:
    Field = wp.array2d[Any]
    Index = wp.array2d[wp.int32]
    Vector = wp.array[Any]


@wp.kernel
def _geometry(
    tri: Index,
    x: Field,
    grad: Field,
    area: Vector,
    mass: Vector,
    limit: Vector,
    density: Any,
):
    i = wp.tid()
    a = tri[i, 0]
    b = tri[i, 1]
    c = tri[i, 2]
    det = (x[b, 0] - x[a, 0]) * (x[c, 1] - x[a, 1]) - (x[b, 1] - x[a, 1]) * (
        x[c, 0] - x[a, 0]
    )
    longest = area.dtype(0.0)
    area[i] = wp.abs(det) * area.dtype(0.5)
    if det == area.dtype(0.0) or not wp.isfinite(det):
        wp.atomic_min(limit, 0, limit.dtype(0.0))  # ty: ignore[invalid-argument-type]
        return
    for j in range(3):
        m = tri[i, (j + 1) % 3]
        n = tri[i, (j + 2) % 3]
        dx = x[m, 0] - x[n, 0]
        dy = x[m, 1] - x[n, 1]
        grad[j, i] = dy / det
        grad[j + 3, i] = -dx / det
        longest = wp.max(longest, dx * dx + dy * dy)
        wp.atomic_add(mass, tri[i, j], area[i] * density / area.dtype(3.0))  # ty: ignore[invalid-argument-type]
    wp.atomic_min(limit, 0, wp.abs(det) / wp.sqrt(longest))  # ty: ignore[invalid-argument-type]


@wp.kernel
def _supports(mass: Vector, inv: Field, limit: Vector):
    i = wp.tid()
    if mass[i] <= mass.dtype(0.0) or not wp.isfinite(mass[i]):
        wp.atomic_min(limit, 0, limit.dtype(0.0))  # ty: ignore[invalid-argument-type]
        return
    for j in range(2):
        inv[j, i] /= mass[i]


@wp.kernel
def _element(
    tri: Index,
    grad: Field,
    u: Field,
    e: Field,
    area: Vector,
    state: Field,
    s: Field,
    f: Field,
    bulk: Any,
    g: Any,
    sy: Any,
    h: Any,
):
    i = wp.tid()
    xx = area.dtype(0.0)
    yy = area.dtype(0.0)
    xy = area.dtype(0.0)
    for j in range(3):
        k = tri[i, j]
        dx = grad[j, i]
        dy = grad[j + 3, i]
        xx += dx * u[0, k]
        yy += dy * u[1, k]
        xy += dy * u[0, k] + dx * u[1, k]
    e[0, i] = xx
    e[1, i] = yy
    e[3, i] = xy

    return_point(i, e, state, s, bulk, g, sy, h)  # ty: ignore[invalid-argument-type]
    for j in range(3):
        k = tri[i, j]
        dx = area[i] * grad[j, i]
        dy = area[i] * grad[j + 3, i]
        wp.atomic_add(f, 0, k, dx * s[0, i] + dy * s[3, i])  # ty: ignore[invalid-argument-type]
        wp.atomic_add(f, 1, k, dx * s[3, i] + dy * s[1, i])  # ty: ignore[invalid-argument-type]


@wp.kernel
def _advance(
    u: Field,
    v: Field,
    external: Field,
    internal: Field,
    inv_mass: Field,
    dt: Any,
    drift: Any,
):
    i = wp.tid()
    for j in range(2):
        v[j, i] += dt * inv_mass[j, i] * (external[j, i] - internal[j, i])
        u[j, i] += drift * v[j, i]
        internal[j, i] = internal.dtype(0.0)


class _PlaneStrain:
    """Shared tri3 geometry, material and fields."""

    def _initialize(
        self,
        mesh,
        force: np.ndarray,
        fixed: np.ndarray,
        *,
        young: float,
        poisson: float,
        yield_stress: float,
        hardening: float,
        density: float,
        device: str = "cuda:0",
        dtype=wp.float64,
    ):
        x = np.asarray(mesh.nodes, dtype=np.float64)
        t = np.asarray(mesh.elements, dtype=np.int32)
        if (
            mesh.elm_type != "tri3"
            or x.shape[1] != 2
            or not len(t)
            or t.min() < 0
            or t.max() >= len(x)
        ):
            raise ValueError("expected 2D tri3 mesh")
        n = len(x)
        if (
            force.shape != (2, n)
            or fixed.shape != (2, n)
            or fixed.dtype != bool
            or not np.isfinite(force).all()
            or np.iscomplexobj(force)
        ):
            raise ValueError(
                "expected real loads and boolean supports of shape (2, nodes)"
            )
        if not np.isfinite(density) or density <= 0:
            raise ValueError("density must be positive")
        self.tri = wp.array(t, dtype=wp.int32, device=device)
        self.grad = wp.empty((6, len(t)), dtype=dtype, device=device)
        self.area = wp.empty(len(t), dtype=dtype, device=device)
        self.inv_mass = wp.array(
            (~fixed).astype(np.float64), dtype=dtype, device=device
        )
        mass = wp.zeros(n, dtype=dtype, device=device)
        limit = wp.full(1, value=float("inf"), dtype=dtype, device=device)
        nodes = wp.array(x, dtype=dtype, device=device)
        wp.launch(
            _geometry,
            len(t),
            inputs=[
                self.tri,
                nodes,
                self.grad,
                self.area,
                mass,
                limit,
                dtype(density),
            ],
            device=device,
        )
        wp.launch(_supports, n, inputs=[mass, self.inv_mass, limit], device=device)
        altitude = float(limit.numpy()[0])
        if not np.isfinite(altitude) or altitude <= 0:
            raise ValueError("degenerate element or isolated node")
        self.material = EPICP(
            len(t), young, poisson, yield_stress, hardening, device=device, dtype=dtype
        )
        self.altitude = altitude
        self.device = device
        self.n = n
        self.ne = len(t)
        self.external = wp.array(force, dtype=dtype, device=device)
        self.u = wp.zeros((2, n), dtype=dtype, device=device)
        self.internal = wp.zeros_like(self.u)
        self.strain = wp.zeros((6, len(t)), dtype=dtype, device=device)


class Explicit(_PlaneStrain):
    """Start at rest under constant nodal forces with homogeneous supports."""

    def __init__(
        self,
        mesh,
        force: np.ndarray,
        fixed: np.ndarray,
        *,
        young: float,
        poisson: float,
        yield_stress: float,
        hardening: float,
        density: float,
        dt: float,
        device: str = "cuda:0",
    ):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("time step must be positive")
        self._initialize(
            mesh,
            force,
            fixed,
            young=young,
            poisson=poisson,
            yield_stress=yield_stress,
            hardening=hardening,
            density=density,
            device=device,
        )
        self.v = wp.zeros_like(self.u)
        speed = np.sqrt(
            young * (1 - poisson) / (density * (1 + poisson) * (1 - 2 * poisson))
        )
        self.dt_limit = float(self.altitude / (2 * speed))
        if dt > self.dt_limit:
            raise ValueError(f"time step exceeds conservative limit {self.dt_limit}")
        self.dt = wp.float64(dt)
        self.graph = None
        # The first kick spans half a step because initial velocity is zero.
        self.first_dt = wp.float64(dt / 2)
        self.steps = 0

    def _kick(self, dt):
        wp.launch(
            _advance,
            self.n,
            inputs=[
                self.u,
                self.v,
                self.external,
                self.internal,
                self.inv_mass,
                dt,
                self.dt,
            ],
            device=self.device,
        )

    def _forces(self):
        wp.launch(
            _element,
            self.ne,
            inputs=[
                self.tri,
                self.grad,
                self.u,
                self.strain,
                self.area,
                self.material.state,
                self.material.stress,
                self.internal,
                *self.material.params,
            ],
            device=self.device,
        )

    def step(self):
        self._kick(self.first_dt if self.steps == 0 else self.dt)
        self._forces()
        self.steps += 1

    def run(self, count: int):
        """Advance count steps, replaying eight-step CUDA graphs for long runs."""
        if count < 0:
            raise ValueError("negative step count")
        if count and not self.steps:
            self.step()
            count -= 1
        if count >= 8 and wp.get_device(self.device).is_cuda:
            if self.graph is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    for _ in range(8):
                        self._kick(self.dt)
                        self._forces()
                self.graph = capture.graph
            for _ in range(count // 8):
                wp.capture_launch(self.graph)
                self.steps += 8
            count %= 8
        for _ in range(count):
            self.step()
