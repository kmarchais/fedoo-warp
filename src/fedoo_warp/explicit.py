"""Unit-thickness, plane-strain tri3 dynamics with lumped mass."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from simcoon_warp.plasticity import EPICP, return_point

from ._typing import kernel

if TYPE_CHECKING:
    from typing import Protocol

    from fedoo import Mesh

    class Field(Protocol):
        """Warp kernel arrays have a callable scalar dtype."""

        dtype: type

        def __getitem__(self, key: object) -> Any: ...
        def __setitem__(self, key: object, value: object) -> None: ...

    Index = Vector = Field
else:
    Field = wp.array2d[Any]
    Index = wp.array2d[wp.int32]
    Vector = wp.array[Any]


@kernel
def _geometry(
    triangles: Index,
    coordinates: Field,
    gradients: Field,
    area: Vector,
    mass: Vector,
    limit: Vector,
    density: Any,
) -> None:
    element = wp.tid()
    node_0 = triangles[element, 0]
    node_1 = triangles[element, 1]
    node_2 = triangles[element, 2]
    determinant = (coordinates[node_1, 0] - coordinates[node_0, 0]) * (
        coordinates[node_2, 1] - coordinates[node_0, 1]
    ) - (coordinates[node_1, 1] - coordinates[node_0, 1]) * (
        coordinates[node_2, 0] - coordinates[node_0, 0]
    )
    longest = area.dtype(0.0)
    area[element] = wp.abs(determinant) * area.dtype(0.5)
    if determinant == area.dtype(0.0) or not wp.isfinite(determinant):
        wp.atomic_min(limit, 0, limit.dtype(0.0))  # ty: ignore[invalid-argument-type]
        return
    for local_node in range(3):
        edge_start = triangles[element, (local_node + 1) % 3]
        edge_end = triangles[element, (local_node + 2) % 3]
        dx = coordinates[edge_start, 0] - coordinates[edge_end, 0]
        dy = coordinates[edge_start, 1] - coordinates[edge_end, 1]
        gradients[local_node, element] = dy / determinant
        gradients[local_node + 3, element] = -dx / determinant
        longest = wp.max(longest, dx * dx + dy * dy)
        wp.atomic_add(
            mass,  # ty: ignore[invalid-argument-type]  # A Warp field supports atomic updates inside a kernel.
            triangles[element, local_node],
            area[element] * density / area.dtype(3.0),
        )
    wp.atomic_min(limit, 0, wp.abs(determinant) / wp.sqrt(longest))  # ty: ignore[invalid-argument-type]


@kernel
def _supports(mass: Vector, inverse_mass: Field, limit: Vector) -> None:
    node = wp.tid()
    if mass[node] <= mass.dtype(0.0) or not wp.isfinite(mass[node]):
        wp.atomic_min(limit, 0, limit.dtype(0.0))  # ty: ignore[invalid-argument-type]
        return
    for component in range(2):
        inverse_mass[component, node] /= mass[node]


@kernel
def _element(
    triangles: Index,
    gradients: Field,
    displacement: Field,
    strain: Field,
    area: Vector,
    state: Field,
    stress: Field,
    internal_force: Field,
    bulk_modulus: Any,
    shear_modulus: Any,
    yield_stress: Any,
    hardening_modulus: Any,
) -> None:
    element = wp.tid()
    strain_xx = area.dtype(0.0)
    strain_yy = area.dtype(0.0)
    shear_strain = area.dtype(0.0)
    for local_node in range(3):
        node = triangles[element, local_node]
        dx = gradients[local_node, element]
        dy = gradients[local_node + 3, element]
        strain_xx += dx * displacement[0, node]
        strain_yy += dy * displacement[1, node]
        shear_strain += dy * displacement[0, node] + dx * displacement[1, node]
    strain[0, element] = strain_xx
    strain[1, element] = strain_yy
    strain[3, element] = shear_strain

    return_point(
        element,  # ty: ignore[invalid-argument-type]  # The launch grid is one-dimensional.
        strain,
        state,
        stress,
        bulk_modulus,
        shear_modulus,
        yield_stress,
        hardening_modulus,
    )
    for local_node in range(3):
        node = triangles[element, local_node]
        dx = area[element] * gradients[local_node, element]
        dy = area[element] * gradients[local_node + 3, element]
        wp.atomic_add(
            internal_force,  # ty: ignore[invalid-argument-type]  # A Warp field supports atomic updates inside a kernel.
            0,
            node,
            dx * stress[0, element] + dy * stress[3, element],
        )
        wp.atomic_add(
            internal_force,  # ty: ignore[invalid-argument-type]  # A Warp field supports atomic updates inside a kernel.
            1,
            node,
            dx * stress[3, element] + dy * stress[1, element],
        )


@kernel
def _advance(
    displacement: Field,
    velocity: Field,
    external: Field,
    internal: Field,
    inv_mass: Field,
    dt: Any,
    drift: Any,
) -> None:
    node = wp.tid()
    for component in range(2):
        velocity[component, node] += (
            dt
            * inv_mass[component, node]
            * (external[component, node] - internal[component, node])
        )
        displacement[component, node] += drift * velocity[component, node]
        internal[component, node] = internal.dtype(0.0)


class _PlaneStrain:
    """Shared tri3 geometry, material and fields."""

    def _initialize(
        self,
        mesh: Mesh,
        force: np.ndarray,
        fixed: np.ndarray,
        *,
        young: float,
        poisson: float,
        yield_stress: float,
        hardening: float,
        density: float,
        device: str = "cuda:0",
        dtype: type = wp.float64,
    ) -> None:
        coordinates = np.asarray(mesh.nodes, dtype=np.float64)
        triangles: np.ndarray = np.asarray(mesh.elements, dtype=np.int32)
        if (
            mesh.elm_type != "tri3"
            or coordinates.shape[1] != 2
            or not len(triangles)
            or triangles.min() < 0
            or triangles.max() >= len(coordinates)
        ):
            msg = "expected 2D tri3 mesh"
            raise ValueError(msg)
        node_count = len(coordinates)
        if (
            force.shape != (2, node_count)
            or fixed.shape != (2, node_count)
            or fixed.dtype != bool
            or not np.isfinite(force).all()
            or np.iscomplexobj(force)
        ):
            msg = "expected real loads and boolean supports of shape (2, nodes)"
            raise ValueError(msg)
        if not np.isfinite(density) or density <= 0:
            msg = "density must be positive"
            raise ValueError(msg)
        self.tri = wp.array(triangles, dtype=wp.int32, device=device)
        self.grad = wp.empty((6, len(triangles)), dtype=dtype, device=device)
        self.area = wp.empty(len(triangles), dtype=dtype, device=device)
        self.inv_mass = wp.array(
            (~fixed).astype(np.float64), dtype=dtype, device=device
        )
        mass = wp.zeros(node_count, dtype=dtype, device=device)
        limit = wp.full(1, value=float("inf"), dtype=dtype, device=device)
        nodes = wp.array(coordinates, dtype=dtype, device=device)
        wp.launch(
            _geometry,
            len(triangles),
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
        wp.launch(
            _supports, node_count, inputs=[mass, self.inv_mass, limit], device=device
        )
        altitude = float(limit.numpy()[0])
        if not np.isfinite(altitude) or altitude <= 0:
            msg = "degenerate element or isolated node"
            raise ValueError(msg)
        self.material = EPICP(
            len(triangles),
            young,
            poisson,
            yield_stress,
            hardening,
            device=device,
            dtype=dtype,
        )
        self.altitude = altitude
        self.device = device
        self.n = node_count
        self.ne = len(triangles)
        self.external = wp.array(force, dtype=dtype, device=device)
        self.u = wp.zeros((2, node_count), dtype=dtype, device=device)
        self.internal = wp.zeros_like(self.u)
        self.strain = wp.zeros((6, len(triangles)), dtype=dtype, device=device)


_GRAPH_STEPS = 8


class Explicit(_PlaneStrain):
    """Start at rest under constant nodal forces with homogeneous supports."""

    def __init__(
        self,
        mesh: Mesh,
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
    ) -> None:
        if not np.isfinite(dt) or dt <= 0:
            msg = "time step must be positive"
            raise ValueError(msg)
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
            msg = f"time step exceeds conservative limit {self.dt_limit}"
            raise ValueError(msg)
        self.dt = wp.float64(dt)
        self.graph = None
        # The first kick spans half a step because initial velocity is zero.
        self.first_dt = wp.float64(dt / 2)
        self.steps = 0

    def _kick(self, dt: wp.float64) -> None:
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

    def _forces(self) -> None:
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

    def step(self) -> None:
        """Advance one time step using the half-step kick at startup."""
        self._kick(self.first_dt if self.steps == 0 else self.dt)
        self._forces()
        self.steps += 1

    def run(self, count: int) -> None:
        """Advance count steps, replaying eight-step CUDA graphs for long runs."""
        if count < 0:
            msg = "negative step count"
            raise ValueError(msg)
        if count and not self.steps:
            self.step()
            count -= 1
        if count >= _GRAPH_STEPS and wp.get_device(self.device).is_cuda:
            if self.graph is None:
                with wp.ScopedCapture(device=self.device) as capture:
                    for _ in range(_GRAPH_STEPS):
                        self._kick(self.dt)
                        self._forces()
                self.graph = capture.graph
            for _ in range(count // _GRAPH_STEPS):
                wp.capture_launch(self.graph)
                self.steps += _GRAPH_STEPS
            count %= _GRAPH_STEPS
        for _ in range(count):
            self.step()
