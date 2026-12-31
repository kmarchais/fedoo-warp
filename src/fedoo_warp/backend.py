"""Build a Warp increment solver for a Fedoo static problem."""

from __future__ import annotations

import hashlib
import warnings
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isqrt
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from fedoo.core.increment import (
    UnsupportedModelError,
    check_displacement_problem,
    check_simcoon_material,
    displacement_data,
    force_reference,
    require_quadrature,
    stress_equilibrium,
)
from fedoo.core.mechanical3d import MechanicalUMAT
from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList

from ._typing import override
from .point_law import PlaneJ2, PlaneStrainLaw, SolidJ2

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class StepResult:
    """Result of a Warp engine trial before Fedoo checks the increment."""

    displacement: np.ndarray | None
    n_iter: int
    converged: bool
    nr_error: float
    state_published: bool
    constraints_verified: bool = False


class DeviceStatev:
    """Lazy view of an 8-row EPICP Statev array stored on the Warp device.

    Indexing ``statev[1]`` (equivalent plastic strain ``P``) downloads only that
    single row. Any other indexing or NumPy conversion materializes the full
    ``(8, n_elem)`` array once and caches it.
    """

    def __init__(
        self,
        n_elem: int,
        load_p: Callable[[], np.ndarray],
        load_state5: Callable[[], np.ndarray],
    ) -> None:
        self.shape = (8, n_elem)
        self.ndim = 2
        self.dtype = np.dtype(np.float64)
        self._load_p = load_p
        self._load_state5 = load_state5
        self._p: np.ndarray | None = None
        self._full: np.ndarray | None = None

    def _materialize(self) -> np.ndarray:
        if self._full is None:
            plastic_state = self._load_state5()
            state_variables = np.empty(self.shape, dtype=np.float64)
            state_variables[0] = 0.0
            state_variables[1:6] = plastic_state
            state_variables[6:] = 0.0
            self._full = state_variables
            self._p = state_variables[1]
        return self._full

    def detach(self) -> None:
        """Keep a host copy before the device reuses its history buffers."""
        self._materialize()

    def __getitem__(
        self, key: int | slice | tuple[int | slice, ...]
    ) -> np.ndarray | np.float64:
        if self._full is not None:
            return self._full[key]
        if key == 1 or (isinstance(key, tuple) and len(key) == 1 and key[0] == 1):
            if self._p is None:
                self._p = self._load_p()
            return self._p
        return self._materialize()[key]

    def __array__(  # ruff: ignore[bad-dunder-method-name]  # NumPy array protocol.
        self,
        dtype: np.dtype | type | None = None,
        copy: bool | None = None,  # ruff: ignore[boolean-annotated-positional-parameter]  # NumPy signature.
    ) -> np.ndarray:
        arr = self._materialize()
        if dtype is not None:
            return arr.astype(dtype, copy=bool(copy))
        return arr.copy() if copy is True else arr

    def copy(self) -> np.ndarray:
        """Return an independent copy of the complete state array."""
        return self._materialize().copy()


def _detect_regular_tri3_grid(mesh: Any) -> tuple[int, float, float] | None:
    """Detect a regular row-major (2^k + 1) x (2^k + 1) rectangle tri3 grid."""
    if mesh.elm_type != "tri3":
        return None
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    if nodes.ndim != 2 or nodes.shape[1] != 2:
        return None
    n_nodes = len(nodes)
    side = isqrt(n_nodes)
    if side < 3 or side * side != n_nodes or ((side - 1) & (side - 2)) != 0:
        return None
    cells_per_side = side - 1
    elems = np.asarray(mesh.elements)
    if elems.shape != (2 * cells_per_side * cells_per_side, 3):
        return None
    coords = nodes.reshape(side, side, 2)
    x0, x1 = float(coords[0, 0, 0]), float(coords[0, -1, 0])
    y0, y1 = float(coords[0, 0, 1]), float(coords[-1, 0, 1])
    lx, ly = x1 - x0, y1 - y0
    if not (lx > 0.0 and ly > 0.0):
        return None
    xs = np.linspace(x0, x1, side)
    ys = np.linspace(y0, y1, side)[:, None]
    if not (
        np.allclose(coords[:, :, 0], xs, rtol=1e-12, atol=1e-12)
        and np.allclose(coords[:, :, 1], ys, rtol=1e-12, atol=1e-12)
    ):
        return None
    # Verify connectivity in-place without allocating a giant copy
    node_ids = np.arange(n_nodes, dtype=elems.dtype).reshape(side, side)
    cell_nodes = elems.reshape(cells_per_side, 2, cells_per_side, 3)
    if not (
        np.array_equal(cell_nodes[:, 0, :, 0], node_ids[:-1, :-1])
        and np.array_equal(cell_nodes[:, 0, :, 1], node_ids[:-1, 1:])
        and np.array_equal(cell_nodes[:, 0, :, 2], node_ids[1:, :-1])
        and np.array_equal(cell_nodes[:, 1, :, 0], node_ids[:-1, 1:])
        and np.array_equal(cell_nodes[:, 1, :, 1], node_ids[1:, 1:])
        and np.array_equal(cell_nodes[:, 1, :, 2], node_ids[1:, :-1])
    ):
        return None
    return side, lx, ly


def _extract_plane_material(
    law: Any,
) -> tuple[bool, float, float, float, float] | None:
    """Return (is_eliso, E, nu, sigma_y, H) for supported 2D plane laws, else None."""
    if type(law) is PlaneStrainLaw:
        # Point laws own their tangent. The scale only weights grid corrections.
        return True, law.scale, 0.0, 0.0, 0.0
    material = _material_properties(law, nlgeom=False, paired_type=PlaneJ2)
    if material is None:
        return None
    name, props = material
    young, poisson = float(props[0]), float(props[1])
    if name == "ELISO" and young > 0.0 and -1 < poisson < 0.5:
        return True, young, poisson, 0.0, 0.0
    if name == "EPICP" and props[5] == 1.0:
        return False, young, poisson, float(props[3]), float(props[4])
    return None


def _extract_solid_material(law: Any, nlgeom: Any) -> tuple[str, np.ndarray] | None:
    """Match the material and geometric formulation before creating a solver."""
    return _material_properties(law, nlgeom, SolidJ2)


def _check_simcoon_batch(law: MechanicalUMAT, *, solid: bool) -> None:
    """Admit only exact batches with matching point updates and history outputs."""
    if law.umat is not None:
        from simcoon_warp import adapter

        name = getattr(law, "umat_name", None)
        # Earlier plugins exposed linear batches separately from EPICP.
        solids = getattr(adapter, "SOLID_LAWS", getattr(adapter, "LINEAR_LAWS", ()))
        compatible = name == "EPICP" or (solid and name in solids)
        substepped = name == "EPCHA" and type(law.umat) is getattr(
            adapter, "SubsteppedChaboche", None
        )
        if compatible and (law.umat is adapter.umat or substepped):
            check_simcoon_material(
                law,
                allow_custom_umat=True,
                allowed_integrators=(None, "default"),
                allowed_tangent_modes=(2,),
            )
            return
    check_simcoon_material(law)


def _chaboche_properties(law: Any, props: np.ndarray) -> tuple[str, np.ndarray] | None:
    """Pack the optional local limit separately from Simcoon's ten properties."""
    if len(props) != 10 or props[2] != 0.0 or props[3] <= 0 or law.n_statev != 33:
        return None
    provider = getattr(law, "umat", None)
    if provider is not None:
        from simcoon_warp import adapter

        if provider is not adapter.umat:
            return "EPCHA", np.append(props, provider.max_equivalent_increment)
    return "EPCHA", props.copy()


def _material_properties(
    law: Any, nlgeom: Any, paired_type: type[PlaneJ2 | SolidJ2]
) -> tuple[str, np.ndarray] | None:
    import fedoo as fd

    if type(law) is fd.constitutivelaw.ElasticIsotrop:
        if nlgeom or any(
            np.asarray(value).ndim or np.asarray(value).dtype.kind not in "iuf"
            for value in (law.E, law.nu)
        ):
            return None
        name = "ELISO"
        props = np.array([law.E, law.nu], dtype=np.float64)
    else:
        provider = getattr(law, "umat", None)
        name = getattr(law, "umat_name", None)
        if isinstance(provider, paired_type):
            if (
                getattr(law, "tangent_mode", None) != 2
                or getattr(law, "n_statev", 8) != 8
            ):
                return None
            if isinstance(provider, SolidJ2) and provider.mechanical:
                if type(law) is not MechanicalUMAT or law._Lt_from_F:
                    return None
                name = "J2"
            elif name != "EPICP":
                return None
            elif isinstance(law, MechanicalUMAT):
                check_simcoon_material(
                    law, allow_custom_umat=True, allowed_integrators=(None, "default")
                )
        else:
            if isinstance(provider, (SolidJ2, PlaneJ2)) or not isinstance(
                law, MechanicalUMAT
            ):
                return None
            _check_simcoon_batch(law, solid=paired_type is SolidJ2)
            if name == "J2":
                return None
        if paired_type is PlaneJ2 and name not in {"ELISO", "EPICP"}:
            return None
        if name not in {
            "ELISO",
            "EPICP",
            "J2",
            "EPCHA",
            "NEOHC",
            "ZENER_closed",
            "PRONK_closed",
        }:
            return None
        props = np.asarray(law.props)
        if props.dtype.kind not in "iuf":
            return None
        props = np.asarray(props, dtype=np.float64)
    if props.ndim == 2 and props.shape[1] == 1:
        props = props[:, 0]
    if props.ndim != 1 or not np.isfinite(props).all():
        return None
    if name == "NEOHC":
        if nlgeom != "TL" or len(props) != 2 or not (props[0] > 0.0 and props[1] > 0.0):
            return None
        return "NEOHC", props.copy()
    if nlgeom:
        return None
    if len(props) < 2 or props[0] <= 0 or not -1 < props[1] < 0.5:
        return None
    if name == "ELISO":
        if len(props) not in {2, 3} or (len(props) == 3 and props[2] != 0.0):
            return None
        return "ELISO", props[:2].copy()
    if name in {"EPICP", "J2"}:
        provider = getattr(law, "umat", None)
        if (
            isinstance(provider, SolidJ2)
            and provider.property_count is not None
            and len(props) != provider.property_count
        ):
            return None
        if isinstance(provider, SolidJ2) and provider.pass_props:
            if len(props) >= 3 and props[2] != 0.0:
                return None
            return name, props.copy()
        if (
            len(props) != 6
            or props[2] != 0.0
            or props[5] not in {0.5, 1.0}
            or props[3] <= 0
            or props[4] < 0
        ):
            return None
        return name, props.copy()
    if name == "EPCHA":
        return _chaboche_properties(law, props)
    if name in {"ZENER_closed", "PRONK_closed"}:
        if len(props) < 7 or props[2] != 0.0:
            return None
        if name == "ZENER_closed":
            if len(props) != 7:
                return None
        elif (
            props[3] < 1 or 4 + 4 * props[3] != len(props) or not props[3].is_integer()
        ):
            return None
        branches = props[3 if name == "ZENER_closed" else 4 :].reshape(-1, 4)
        if (
            np.any(branches[:, 0] <= 0)
            or np.any((branches[:, 1] <= -1) | (branches[:, 1] >= 0.5))
            or np.any(branches[:, 2:] <= 0)
        ):
            return None
        if name == "PRONK_closed" and law.n_statev != 7 + 7 * len(branches):
            return None
        return name, props.copy()
    return None


_SOLID_ELEMENTS = frozenset({"hex8", "hex20", "tet4", "tet10"})


def _plane_engine(
    mesh: Any,
    properties: tuple[bool, float, float, float, float],
    device: str,
    *,
    mixed_precision: bool = False,
) -> tuple[bool, Any]:
    from .plane_kernels import StructuredWarpPlane, UnstructuredWarpPlane

    elastic, *parameters = properties
    fixed = np.zeros(2 * mesh.n_nodes, dtype=bool)
    grid = _detect_regular_tri3_grid(mesh)
    if grid is not None:
        if mixed_precision and not str(device).startswith("cuda"):
            msg = "Mixed plane solves require CUDA"
            raise UnsupportedModelError(msg)
        return True, StructuredWarpPlane(
            *grid, *parameters, fixed, is_eliso=elastic, device=device
        )
    return False, UnstructuredWarpPlane(
        mesh.nodes,
        mesh.elements,
        *parameters,
        fixed,
        is_eliso=elastic,
        device=device,
        mixed_precision=mixed_precision,
    )


def _bind_plane_law(engine: Any, law: Any, *, structured: bool) -> None:
    provider = law if isinstance(law, PlaneStrainLaw) else getattr(law, "umat", None)
    if isinstance(provider, (PlaneStrainLaw, PlaneJ2)):
        engine.point_eval = provider.bind(engine, structured=structured)


class _Execution(ABC):
    """Use one field and history contract for both Fedoo execution APIs."""

    engine: Any

    def __init__(
        self, problem: Any, device: str, verify: Literal["backend", "cpu"]
    ) -> None:
        self.problem = problem
        self.assembly = problem.assembly
        self.mesh = self.assembly.mesh
        self.device = device
        self.verify = verify
        self.verify_cpu = verify == "cpu"
        self.n_nodes = self.mesh.n_nodes
        self.n_elem = self.mesh.n_elements
        self.n_dof = self.assembly.space.ndim * self.n_nodes
        self._fixed_mask = np.zeros(self.n_dof, dtype=bool)

    @abstractmethod
    def output_fields(self) -> dict[str, Callable[[], Any]]:
        """Return loaders for the current engine state."""

    _live_statevs: list[weakref.ref[DeviceStatev]] | None = None

    def detach_views(self) -> None:
        """Materialize user-held plane state before reusing its storage."""
        if self._live_statevs is None or not self._live_statevs:
            return
        # Drop Fedoo's own container references first so only user-held proxies detach.
        for container in (self.assembly.sv, self.assembly.sv_start):
            if isinstance(container, dict) and isinstance(
                dict.get(container, "Statev"), DeviceStatev
            ):
                dict.pop(container, "Statev", None)
        for ref in self._live_statevs:
            sv = ref()
            if sv is not None:
                sv.detach()
        self._live_statevs.clear()

    def internal_force(self) -> np.ndarray:
        """Return the force in Fedoo order."""
        if isinstance(self, WarpPlaneExecutionBackend):
            return self.engine.download_fint()
        return self.engine.download_fint_flat()

    def _displacement(self) -> np.ndarray:
        if isinstance(self, WarpPlaneExecutionBackend):
            return self.engine.download_u()
        return self.engine.download_u_flat()

    def _publish(self, pb: Any) -> None:
        for key, loader in self.output_fields().items():
            pb.assembly.sv.set_lazy(key, loader)
        pb._set_lazy_D(lambda: -self.internal_force())
        pb._set_lazy_displacement(self._displacement)

    def _result(
        self, pb: Any, n_iter: int, error: float, *, converged: bool
    ) -> StepResult:
        publish = converged and not self.verify_cpu
        if publish:
            self._publish(pb)
        return StepResult(
            self._displacement() if converged and self.verify_cpu else None,
            n_iter,
            converged=converged,
            nr_error=error,
            state_published=publish,
            constraints_verified=publish,
        )

    def commit(self, pb: Any) -> None:
        """Accept the trial history and refresh deferred output."""
        self.detach_views()
        self.engine.commit()
        if not self.verify_cpu:
            self._publish(pb)

    def rollback(self, pb: Any) -> None:
        """Restore fields from the last accepted increment."""
        self.detach_views()
        self.engine.rollback()
        if not self.verify_cpu:
            self._publish(pb)


class WarpPlaneExecutionBackend(_Execution):
    """Pure-Warp GPU-resident 2D tri3 execution backend for Fedoo NonLinear."""

    supports_adaptive_dt = True

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        verify: Literal["backend", "cpu"] = "backend",
        cg_rtol: float = 1e-4,
        mixed_precision: bool = False,
    ) -> None:
        law, geometry = stress_equilibrium(problem)
        space = problem.assembly.space
        if (
            space.get_dimension() != "2Dplane"
            or space.ndim != 2
            or geometry
            or problem.assembly.mesh.elm_type != "tri3"
        ):
            msg = "Requires small-strain plane Tri3 with one Gauss point"
            raise UnsupportedModelError(msg)
        require_quadrature(problem.assembly, 1)
        try:
            material = _extract_plane_material(law)
        except UnsupportedModelError as exc:
            msg = f"Unsupported 2D plane constitutive law: {exc}"
            raise UnsupportedModelError(msg) from exc
        if material is None:
            msg = "Unsupported 2D plane constitutive law"
            raise UnsupportedModelError(msg)

        super().__init__(problem, device, verify)
        self.cg_rtol = float(cg_rtol)
        self.is_eliso = material[0]
        self.structured, self.engine = _plane_engine(
            self.mesh, material, device, mixed_precision=mixed_precision
        )
        _bind_plane_law(self.engine, law, structured=self.structured)

        self._last_dof_slave: np.ndarray | None = None
        self._base_force: np.ndarray | None = None
        self._force_difference: np.ndarray
        self._base_force_idx = 0
        self.total_cg_iterations = 0

    def _sync_mask(self, slave: np.ndarray) -> None:
        if self._last_dof_slave is slave:
            return
        if (
            self._last_dof_slave is not None
            and len(self._last_dof_slave) == len(slave)
            and np.array_equal(self._last_dof_slave, slave)
        ):
            self._last_dof_slave = slave
            return
        self._fixed_mask[:] = False
        if len(slave):
            self._fixed_mask[slave] = True
        self.engine.set_mask(self._fixed_mask)
        self._last_dof_slave = slave

    def _detect_proportional_scale(self, f_ext: np.ndarray) -> float | None:
        if not self.structured:
            return None
        if self._base_force is None:
            force_index = int(np.argmax(np.abs(f_ext)))
            if np.isfinite(f_ext[force_index]) and f_ext[force_index] != 0.0:
                self._base_force = np.array(
                    f_ext, dtype=np.float64, order="C", copy=True
                )
                self._force_difference = np.empty_like(self._base_force)
                self._base_force_idx = force_index
                self.engine.set_base_force(self._base_force)
                return 1.0
            return None
        load_scale = float(
            f_ext[self._base_force_idx] / self._base_force[self._base_force_idx]
        )
        if load_scale == 0.0:
            if not np.any(f_ext):
                return 0.0
            return None
        f_norm2 = float(np.dot(f_ext, f_ext))
        if not np.isfinite(f_norm2) or not np.isfinite(load_scale):
            return None
        # Subtract first. Expanding the squared norm cancels small transverse loads.
        difference = self._force_difference
        np.multiply(self._base_force, load_scale, out=difference)
        difference -= f_ext
        if np.dot(difference, difference) <= 1e-22 * max(f_norm2, 1.0):
            return load_scale
        return None

    def initialize(self, pb: Any) -> None:
        """Clear the load history and constraints for a new solve."""
        self._last_dof_slave = None
        self._base_force = None

    @override
    def output_fields(self) -> dict[str, Callable[[], Any]]:
        """Expose plane output in Fedoo's six-component layout."""
        engine = self.engine

        def stress() -> StressTensorList:
            result = np.empty((6, self.n_elem), dtype=np.float64)
            engine.download_stress6_into(result)
            return StressTensorList(result)

        def state() -> DeviceStatev:
            view = DeviceStatev(self.n_elem, engine.download_p, engine.download_state5)
            if self._live_statevs is None:
                self._live_statevs = []
            self._live_statevs.append(weakref.ref(view))
            return view

        fields: dict[str, Callable[[], Any]] = {
            "Stress": stress,
            "Strain": lambda: StrainTensorList(engine.download_strain6()),
        }
        if not self.is_eliso:
            fields.update(Statev=state, Wm=engine.download_wm)
        return fields

    def solve_increment(self, pb: Any, max_subiter: int, tol_nr: float) -> StepResult:
        """Compute one trial increment and report convergence to Fedoo."""
        fixed, f_ext, prescribed_displacement = displacement_data(
            pb, skip_unchanged=True
        )
        self.detach_views()
        self._sync_mask(fixed)
        scale = self._detect_proportional_scale(f_ext)

        if self.structured:
            converged, n_iter, cg_it, residual_error = self.engine.advance(
                ext_force=None if scale is not None else f_ext,
                u_bc=prescribed_displacement,
                scale=scale,
                tol_nr=tol_nr,
                max_subiter=max_subiter,
                cg_rtol=self.cg_rtol,
            )
        else:
            converged, n_iter, cg_it, residual_error = self.engine.advance(
                ext_force=f_ext,
                u_bc=prescribed_displacement,
                tol_nr=tol_nr,
                max_subiter=max_subiter,
                cg_rtol=self.cg_rtol,
            )
        self.total_cg_iterations += cg_it
        return self._result(pb, n_iter, residual_error, converged=converged)


class WarpSolidExecutionBackend(_Execution):
    """Pure-Warp GPU-resident 3D solid execution backend (hex8, hex20, tet4, tet10)."""

    supports_adaptive_dt = True

    def __init__(
        self,
        problem: Any,
        *,
        device: str = "cuda:0",
        verify: Literal["backend", "cpu"] = "backend",
        mixed_precision: bool = False,
    ) -> None:
        assembly = problem.assembly
        law, geometry = stress_equilibrium(problem)
        if assembly.space.ndim != 3 or assembly.mesh.elm_type not in _SOLID_ELEMENTS:
            msg = f"Unsupported 3D element type {assembly.mesh.elm_type!r}"
            raise UnsupportedModelError(msg)
        require_quadrature(assembly)
        try:
            material = _extract_solid_material(law, geometry)
        except UnsupportedModelError as exc:
            msg = f"Unsupported 3D constitutive law: {exc}"
            raise UnsupportedModelError(msg) from exc
        if material is None:
            msg = "Unsupported 3D constitutive law"
            raise UnsupportedModelError(msg)

        super().__init__(problem, device, verify)
        self.law_name, props = material
        self.has_material_state = isinstance(law, MechanicalUMAT)
        from .solid_kernels import WarpSolidEngine

        provider = getattr(law, "umat", None)
        self.engine = WarpSolidEngine(
            self.mesh.nodes,
            self.mesh.elements,
            self.mesh.elm_type,
            # The engine dispatch key selects eight-row J2 storage. A custom
            # point replaces the entire constitutive update in this path.
            "EPICP" if self.law_name == "J2" else self.law_name,
            props,
            device=device,
            mixed_precision=mixed_precision,
            epicp_point=provider.point if isinstance(provider, SolidJ2) else None,
            epicp_pass_props=bool(
                isinstance(provider, SolidJ2) and provider.pass_props
            ),
        )

    def initialize(self, pb: Any) -> None:
        """Reset the solid backend before advancing the load history."""
        self._fixed_mask[:] = False

    @override
    def output_fields(self) -> dict[str, Callable[[], Any]]:
        """Use Fedoo's own Cauchy-to-PK2 conversion for total Lagrangian output."""
        engine = self.engine
        fields: dict[str, Callable[[], Any]] = {
            "Stress": lambda: StressTensorList(engine.download_stress()),
            "Strain": lambda: StrainTensorList(engine.download_strain()),
            "Wm": engine.download_wm,
        }
        if self.has_material_state or self.verify_cpu:
            fields["Statev"] = engine.download_statev
        if self.law_name == "NEOHC":
            fields["F"] = engine.download_F
            fields["PK2"] = self.pk2
        return fields

    def pk2(self) -> StressTensorList:
        """Load the second Piola-Kirchhoff stress on demand."""
        sv = self.assembly.sv
        return cast("StressTensorList", sv["Stress"].cauchy_to_pk2(sv["F"]))

    def solve_increment(self, pb: Any, max_subiter: int, tol_nr: float) -> StepResult:
        """Compute one trial increment and report convergence to Fedoo."""
        fixed, f_ext, prescribed_displacement = displacement_data(pb)
        self._fixed_mask[:] = False
        self._fixed_mask[fixed] = True

        converged, n_iter, residual_error = self.engine.advance(
            fixed_dof=self._fixed_mask,
            u_bc_flat=prescribed_displacement,
            ext_force_flat=f_ext,
            dt=float(pb.dtime),
            tol_nr=tol_nr,
            elastic_initial_guess=bool(
                pb.nr_parameters.get("elastic_initial_guess", False)
            ),
            max_subiter=max_subiter,
        )
        return self._result(pb, n_iter, residual_error, converged=converged)


def _array_signature(value: Any) -> tuple[object, ...]:
    array = np.asarray(value)
    # Stream contiguous mesh storage directly, without retaining a host copy.
    return (
        array.shape,
        array.dtype,
        hashlib.sha256(np.ascontiguousarray(array)).digest(),
    )


def _dependencies(problem: Any) -> tuple[object, ...]:
    assembly = problem.assembly
    source = getattr(assembly, "source", assembly)
    mesh = source.mesh
    law, geometry = stress_equilibrium(problem)
    return (
        id(source),
        id(source.weakform),
        id(source.space),
        source.space.get_dimension(),
        source.n_elm_gp,
        source.elm_type,
        geometry or False,
        id(assembly.mesh),
        id(mesh),
        mesh.elm_type,
        _array_signature(mesh.nodes),
        _array_signature(mesh.elements),
        id(law),
        type(law),
        id(getattr(law, "umat", None)),
        id(getattr(law, "point", None)),
        tuple(
            getattr(law, key, None)
            for key in (
                "umat_name",
                "integrator",
                "ncp",
                "tangent_mode",
                "n_statev",
                "_Lt_from_F",
            )
        ),
        tuple(
            _array_signature(getattr(law, key))
            for key in (
                "E",
                "nu",
                "props",
                "parameters",
                "scale",
            )
            if hasattr(law, key)
        ),
    )


class _VerifiedTrial:
    """Keep the device history transactional while Fedoo verifies every field."""

    def __init__(
        self, backend: WarpPlaneExecutionBackend | WarpSolidExecutionBackend
    ) -> None:
        self.backend = backend
        self._dependencies = _dependencies(backend.problem)
        backend.engine.force_scale = force_reference(backend.problem)

    def validate_reuse(self, problem: Any) -> None:
        """Check cached host data once per stage, without reading device history."""
        if problem is not self.backend.problem:
            msg = "increment solver belongs to a different problem"
            raise ValueError(msg)
        if self._dependencies != _dependencies(problem):
            msg = "Mesh or material changed. Reset the problem before reuse."
            raise RuntimeError(msg)

    def __call__(
        self, problem: Any, limit: int, tolerance: float
    ) -> tuple[np.ndarray | None, int]:
        if self.backend.problem is not problem:
            msg = "increment solver belongs to a different problem"
            raise ValueError(msg)
        step = self.backend.solve_increment(problem, limit, tolerance)
        return step.displacement if step.converged else None, step.n_iter

    def commit(self, problem: Any) -> None:
        """Accept the current trial as the starting state for the next increment."""
        self.backend.commit(problem)

    def rollback(self, problem: Any) -> None:
        """Discard the trial and retain the last converged state."""
        if self.backend.problem is problem:
            self.backend.rollback(problem)


def _verified_backend(
    problem: Any, device: str, *, mixed_precision: bool
) -> WarpPlaneExecutionBackend | WarpSolidExecutionBackend:
    check_displacement_problem(problem)
    if problem.assembly.space.ndim == 2:
        return WarpPlaneExecutionBackend(
            problem, device=device, verify="cpu", mixed_precision=mixed_precision
        )
    return WarpSolidExecutionBackend(
        problem,
        device=device,
        verify="cpu",
        mixed_precision=mixed_precision,
    )


def verified_solver(
    problem: Any,
    *,
    device: str = "cuda:0",
    fallback: Literal["raise", "cpu"] = "raise",
    mixed_precision: bool = False,
) -> _VerifiedTrial | None:
    """Build a trial solver for the small Fedoo increment API.

    Pass the result as nlsolve(increment_solver=...). With fallback="cpu",
    unsupported models produce a warning and None before any device setup.
    Numerical and runtime failures always propagate.
    """
    if fallback not in {"raise", "cpu"}:
        msg = "fallback must be 'raise' or 'cpu'"
        raise ValueError(msg)
    if not hasattr(problem, "check_increment_solver"):
        msg = "requires Fedoo's verified increment solver API"
        raise TypeError(msg)
    try:
        return _VerifiedTrial(
            _verified_backend(problem, device, mixed_precision=mixed_precision)
        )
    except UnsupportedModelError as exc:
        if fallback == "raise":
            raise
        warnings.warn(f"Using Fedoo's CPU solver: {exc}", RuntimeWarning, stacklevel=2)
        return None
    except ModuleNotFoundError as exc:
        if exc.name in {"fedoo.core.newton", "fedoo.lib_elements.operators"}:
            msg = f"Nonlinear Warp solves require a Fedoo build with {exc.name}"
            raise ImportError(msg) from exc
        if exc.name is None or exc.name.partition(".")[0] != "simcoon_warp":
            raise
        msg = "Nonlinear Warp solves require fedoo-warp[plasticity]"
        raise ImportError(msg) from exc
