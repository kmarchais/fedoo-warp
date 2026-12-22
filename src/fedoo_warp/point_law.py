"""Plane strain and solid laws for Fedoo batches and resident Warp solves."""

# Warp needs the local tangent type when the nested kernel is defined.
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import warp as wp
from fedoo.core.mechanical3d import Mechanical3D
from fedoo.util.voigt_tensors import StressTensorList

from ._typing import override

if TYPE_CHECKING:
    ParameterArray = Field64 = Field32 = StatusArray = Any
else:
    ParameterArray = wp.array[wp.float64]
    Field64 = wp.array2d[wp.float64]
    Field32 = wp.array2d[wp.float32]
    StatusArray = wp.array[wp.int32]


@lru_cache(maxsize=32)
def _kernel(
    point: Callable[..., tuple[float | np.ndarray, ...]], *, structured: bool
) -> wp.Kernel:
    evaluate: Any = wp.func(module="unique")(point)
    if TYPE_CHECKING:
        tangent_type = Any
    else:
        tangent_type = Field32 if structured else Field64
    scalar = wp.float32 if structured else wp.float64

    material_kernel = cast(
        "Callable[[Callable[..., None]], wp.Kernel]",
        wp.kernel(module="unique", enable_backward=False),
    )

    @material_kernel
    def material(
        strain: Field64,
        params: ParameterArray,
        stress: Field64,
        tangent: tangent_type,
        failure_flag: StatusArray,
    ) -> None:
        point_index = int(wp.tid())  # ty: ignore[invalid-argument-type]
        stress_xx, stress_yy, stress_zz, stress_xy, c11, c12, c16, c22, c26, c66 = (
            evaluate(
                strain[0, point_index],
                strain[1, point_index],
                strain[3, point_index],
                params,
            )
        )
        stress[0, point_index] = stress_xx
        stress[1, point_index] = stress_yy
        stress[2, point_index] = stress_zz
        stress[3, point_index] = stress_xy
        tangent[0, point_index] = scalar(c11)
        tangent[1, point_index] = scalar(c12)
        tangent[2, point_index] = scalar(c16)
        tangent[3, point_index] = scalar(c22)
        tangent[4, point_index] = scalar(c26)
        tangent[5, point_index] = scalar(c66)
        for k in range(6):
            if not wp.isfinite(tangent[k, point_index]):
                wp.atomic_max(failure_flag, 0, 1)
        for j in range(4):
            if not wp.isfinite(stress[j, point_index]):
                wp.atomic_max(failure_flag, 0, 1)

    return material


_STRESS_AND_TANGENT_COUNT = 4 + 6


class PlaneStrainLaw(Mechanical3D):
    """Stateless small-strain material with a symmetric positive tangent.

    Pass a typed Python function of (exx, eyy, gamma_xy, parameters). It must
    work on NumPy arrays and Warp doubles. Return xx, yy, zz, xy stress then
    the upper triangle of d(xx, yy, xy)/d(exx, eyy, gamma_xy) in row order.
    Parameters are constant during a solve.
    """

    def __init__(
        self,
        point: Callable[..., tuple[float | np.ndarray, ...]],
        parameters: np.ndarray | list[float] | tuple[float, ...],
        name: str = "",
    ) -> None:
        super().__init__(name=name)
        self.point = point
        self.parameters = np.array(parameters, dtype=np.float64, copy=True)
        if self.parameters.ndim != 1 or not np.isfinite(self.parameters).all():
            msg = "expected a finite vector of material parameters"
            raise ValueError(msg)
        self.parameters.setflags(write=False)
        stress, tangent = self._values(0.0, 0.0, 0.0, 1)
        if np.any(stress):
            msg = "plane point law must be stress-free at zero strain"
            raise ValueError(msg)
        self._initial = tangent
        # The auxiliary grid uses this stiffness scale for coarse corrections.
        plane = tangent[[0, 1, 3], :, :][:, [0, 1, 3], 0]
        if np.linalg.eigvalsh(plane).min() <= 0:
            msg = "initial plane tangent must be positive definite"
            raise ValueError(msg)
        self.scale = float(plane[0, 0])

    def _values(
        self,
        strain_xx: float | np.ndarray,
        strain_yy: float | np.ndarray,
        shear_strain: float | np.ndarray,
        point_count: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        values = self.point(strain_xx, strain_yy, shear_strain, self.parameters)
        if len(values) != _STRESS_AND_TANGENT_COUNT:
            msg = "expected four stresses and six tangent entries"
            raise ValueError(msg)
        stress = np.zeros((6, point_count))
        tangent = np.zeros((6, 6, point_count))
        for i, component in enumerate(values[:4]):
            stress[i] = component
        for (i, j), component in zip(
            ((0, 0), (0, 1), (0, 3), (1, 1), (1, 3), (3, 3)), values[4:], strict=True
        ):
            tangent[i, j] = tangent[j, i] = component
        if not (np.isfinite(stress).all() and np.isfinite(tangent).all()):
            msg = "nonfinite plane stress or tangent"
            raise ValueError(msg)
        return stress, tangent

    @override
    def initialize(self, assembly: Any, pb: Any) -> None:
        """Initialize the stress and tangent of the stress-free reference state."""
        if (
            assembly.space.get_dimension() != "2Dplane"
            or assembly.weakform.nlgeom
            or getattr(assembly, "_nlgeom", False)
        ):
            msg = "PlaneStrainLaw requires small-strain 2Dplane"
            raise ValueError(msg)
        assembly.sv["TangentMatrix"] = np.broadcast_to(
            self._initial, (6, 6, assembly.n_gauss_points)
        )

    @override
    def update(self, assembly: Any, pb: Any) -> None:
        """Update stress and tangent from the current strain field."""
        strain = np.asarray(assembly.sv["Strain"])
        stress, tangent = self._values(strain[0], strain[1], strain[3], strain.shape[1])
        assembly.sv["Stress"] = StressTensorList(stress)
        assembly.sv["TangentMatrix"] = tangent

    # Keep positional calls from existing point-law adapters working.
    # ruff: ignore[boolean-annotated-positional-parameter]
    def bind(
        self, engine: Any, structured: bool
    ) -> Callable[[wp.array2d[wp.float64]], None]:
        """Bind the point law and its material parameters to a Warp engine."""
        with wp.ScopedDevice(engine.device):
            params = wp.array(self.parameters.copy(), dtype=wp.float64)
            if structured:
                engine.el_flag.zero_()
            kernel = _kernel(self.point, structured=structured)
            tangent = engine.c32 if structured else engine.c64
            size, stress, failure_flag = (
                engine.element_count,
                engine.trial_stress,
                engine.bad,
            )

            def evaluate(strain: wp.array2d[wp.float64]) -> None:
                wp.launch(
                    kernel,
                    size,
                    inputs=[strain, params, stress, tangent, failure_flag],
                )

            return evaluate


@lru_cache(maxsize=32)
def _j2_kernel(point: Any, *, structured: bool) -> wp.Kernel:
    if TYPE_CHECKING:
        tangent_type = flag_type = Any
    else:
        tangent_type = Field32 if structured else Field64
        flag_type = wp.array[wp.uint8]
    scalar = wp.float32 if structured else wp.float64
    material_kernel = cast(
        "Callable[[Callable[..., None]], wp.Kernel]",
        wp.kernel(module="unique", enable_backward=False),
    )

    @material_kernel
    def material(
        shear: wp.float64,
        bulk: wp.float64,
        strength: wp.float64,
        hardening: wp.float64,
        strain: Field64,
        previous: Field64,
        trial: Field64,
        stress: Field64,
        tangent: tangent_type,
        elastic: flag_type,
        failure: StatusArray,
    ) -> None:
        i = int(wp.tid())  # ty: ignore[invalid-argument-type]
        (
            equivalent,
            plastic_xx,
            plastic_yy,
            plastic_zz,
            plastic_xy,
            stress_xx,
            stress_yy,
            stress_zz,
            stress_xy,
            c11,
            c12,
            c16,
            c22,
            c26,
            c66,
        ) = point(
            shear,
            bulk,
            strength,
            hardening,
            strain[0, i],
            strain[1, i],
            strain[3, i],
            previous[0, i],
            previous[1, i],
            previous[2, i],
            previous[3, i],
            previous[4, i],
            0,
        )
        trial[0, i] = equivalent
        trial[1, i] = plastic_xx
        trial[2, i] = plastic_yy
        trial[3, i] = plastic_zz
        trial[4, i] = plastic_xy
        stress[0, i] = stress_xx
        stress[1, i] = stress_yy
        stress[2, i] = stress_zz
        stress[3, i] = stress_xy
        # The predictor may have marked this point elastic. Always use the
        # supplied tangent, including on an unloading step.
        if wp.static(structured):
            elastic[i] = wp.uint8(0)
        tangent[0, i] = scalar(c11)
        tangent[1, i] = scalar(c12)
        tangent[2, i] = scalar(c16)
        tangent[3, i] = scalar(c22)
        tangent[4, i] = scalar(c26)
        tangent[5, i] = scalar(c66)
        for component in range(4):
            if not wp.isfinite(stress[component, i]):
                wp.atomic_max(failure, 0, 1)
        for k in range(5):
            if not wp.isfinite(trial[k, i]):
                wp.atomic_max(failure, 0, 1)
        for j in range(6):
            if not wp.isfinite(tangent[j, i]):
                wp.atomic_max(failure, 0, 1)

    return material


@dataclass(frozen=True)
class _PairedJ2:
    """Keep the Simcoon callable and its corresponding Warp update together."""

    batch: Callable[..., Any]
    point: Any

    def __post_init__(self) -> None:
        if not callable(self.batch) or not isinstance(self.point, wp.Function):
            msg = f"{type(self).__name__} needs a callable batch and a Warp @wp.func"
            raise TypeError(msg)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate the same law on a Simcoon-format batch."""
        return self.batch(*args, **kwargs)


_SOLID_PROPS_ARGS = 6
_SOLID_EPICP_ARGS = 10
_ALGORITHMIC_TANGENT = 2
_INITIAL_TIME_TOL = 1e-9
_MAX_POISSON = 0.5
_ROOT_EXPONENT = 0.5
_LINEAR_EXPONENT = 1.0
_EPICP_PROP_COUNT = 6
_MIN_CUSTOM_PROPS = 2
_ALPHA_INDEX = 2
_TWO_DIM = 2


@lru_cache(maxsize=32)
def _solid_j2_batch_kernel(point: Any, *, pass_props: bool = False) -> wp.Kernel:
    """Compile a Simcoon-format batch launcher for a custom 3D J2 @wp.func."""
    vector6: Any = wp.types.vector(6, wp.float64)
    batch_kernel = cast(
        "Callable[[Callable[..., None]], wp.Kernel]",
        wp.kernel(module="unique", enable_backward=False),
    )

    @batch_kernel
    def _trial(
        strain: Field64,
        strain_increment: Field64,
        previous_stress: Field64,
        previous_state: Field64,
        previous_work: Field64,
        props: ParameterArray,
        bulk_modulus: wp.float64,
        shear_modulus: wp.float64,
        yield_stress: wp.float64,
        hardening_modulus: wp.float64,
        sqrt_hardening: bool,  # ruff: ignore[boolean-annotated-positional-parameter]
        next_stress: Field64,
        next_state: Field64,
        next_work: Field64,
        next_tangent: Field64,
    ) -> None:
        idx = int(wp.tid())  # ty: ignore[invalid-argument-type]
        total_strain = vector6()
        previous_strain = vector6()
        initial_stress = vector6()
        plastic_old = vector6()
        for component in range(6):
            previous_strain[component] = strain[idx, component]
            total_strain[component] = (
                previous_strain[component] + strain_increment[idx, component]
            )
            initial_stress[component] = previous_stress[idx, component]
            plastic_old[component] = previous_state[idx, component + 2]
        if wp.static(pass_props):
            (
                stress,
                eqp,
                plastic_strain,
                tangent,
                total_work,
                elastic_work,
                stored_work,
                dissipation,
            ) = point(
                total_strain,
                previous_strain,
                initial_stress,
                previous_state[idx, 1],
                plastic_old,
                props,
            )
        else:
            (
                stress,
                eqp,
                plastic_strain,
                tangent,
                total_work,
                elastic_work,
                stored_work,
                dissipation,
            ) = point(
                total_strain,
                previous_strain,
                initial_stress,
                previous_state[idx, 1],
                plastic_old,
                bulk_modulus,
                shear_modulus,
                yield_stress,
                hardening_modulus,
                sqrt_hardening,
            )
        next_state[idx, 0] = previous_state[idx, 0]
        next_state[idx, 1] = eqp
        for component in range(6):
            next_stress[idx, component] = stress[component]
            next_state[idx, component + 2] = plastic_strain[component]
            for column in range(6):
                next_tangent[idx, 6 * component + column] = tangent[component, column]
        next_work[idx, 0] = previous_work[idx, 0] + total_work
        next_work[idx, 1] = previous_work[idx, 1] + elastic_work
        next_work[idx, 2] = previous_work[idx, 2] + stored_work
        next_work[idx, 3] = previous_work[idx, 3] + dissipation

    return _trial


@wp.func
def _store_plane_tangent(
    next_tangent: Field64,
    idx: int,
    c11: wp.float64,
    c12: wp.float64,
    c16: wp.float64,
    c22: wp.float64,
    c26: wp.float64,
    c66: wp.float64,
    lame: wp.float64,
    c_el: wp.float64,
    shear_modulus: wp.float64,
) -> None:
    for k in range(36):
        next_tangent[idx, k] = wp.float64(0.0)
    next_tangent[idx, 0] = c11
    next_tangent[idx, 1] = c12
    next_tangent[idx, 2] = lame
    next_tangent[idx, 3] = c16
    next_tangent[idx, 6] = c12
    next_tangent[idx, 7] = c22
    next_tangent[idx, 8] = lame
    next_tangent[idx, 9] = c26
    next_tangent[idx, 12] = lame
    next_tangent[idx, 13] = lame
    next_tangent[idx, 14] = c_el
    next_tangent[idx, 18] = c16
    next_tangent[idx, 19] = c26
    next_tangent[idx, 21] = c66
    next_tangent[idx, 28] = shear_modulus
    next_tangent[idx, 35] = shear_modulus


@lru_cache(maxsize=32)
def _plane_j2_batch_kernel(point: Any) -> wp.Kernel:
    """Compile a Simcoon-format plane-strain batch launcher for a 2D J2 @wp.func."""
    batch_kernel = cast(
        "Callable[[Callable[..., None]], wp.Kernel]",
        wp.kernel(module="unique", enable_backward=False),
    )

    @batch_kernel
    def _trial(
        strain: Field64,
        strain_increment: Field64,
        previous_stress: Field64,
        previous_state: Field64,
        previous_work: Field64,
        shear_modulus: wp.float64,
        bulk_modulus: wp.float64,
        yield_stress: wp.float64,
        hardening_modulus: wp.float64,
        next_stress: Field64,
        next_state: Field64,
        next_work: Field64,
        next_tangent: Field64,
    ) -> None:
        idx = int(wp.tid())  # ty: ignore[invalid-argument-type]
        eqp_old = previous_state[idx, 1]
        epxx_old = previous_state[idx, 2]
        epyy_old = previous_state[idx, 3]
        epzz_old = previous_state[idx, 4]
        epxy_old = previous_state[idx, 5]
        dexx = strain_increment[idx, 0]
        deyy = strain_increment[idx, 1]
        dgxy = strain_increment[idx, 3]
        (
            eqp,
            epxx,
            epyy,
            epzz,
            epxy,
            sxx,
            syy,
            szz,
            sxy,
            c11,
            c12,
            c16,
            c22,
            c26,
            c66,
        ) = point(
            shear_modulus,
            bulk_modulus,
            yield_stress,
            hardening_modulus,
            strain[idx, 0] + dexx,
            strain[idx, 1] + deyy,
            strain[idx, 3] + dgxy,
            eqp_old,
            epxx_old,
            epyy_old,
            epzz_old,
            epxy_old,
            0,
        )
        zero = wp.float64(0.0)
        next_stress[idx, 0] = sxx
        next_stress[idx, 1] = syy
        next_stress[idx, 2] = szz
        next_stress[idx, 3] = sxy
        next_stress[idx, 4] = zero
        next_stress[idx, 5] = zero

        next_state[idx, 0] = previous_state[idx, 0]
        next_state[idx, 1] = eqp
        next_state[idx, 2] = epxx
        next_state[idx, 3] = epyy
        next_state[idx, 4] = epzz
        next_state[idx, 5] = epxy
        next_state[idx, 6] = zero
        next_state[idx, 7] = zero

        half = wp.float64(0.5)
        avg_xx = half * (previous_stress[idx, 0] + sxx)
        avg_yy = half * (previous_stress[idx, 1] + syy)
        avg_zz = half * (previous_stress[idx, 2] + szz)
        avg_xy = half * (previous_stress[idx, 3] + sxy)
        total = avg_xx * dexx + avg_yy * deyy + avg_xy * dgxy
        plastic = (
            avg_xx * (epxx - epxx_old)
            + avg_yy * (epyy - epyy_old)
            + avg_zz * (epzz - epzz_old)
            + avg_xy * (epxy - epxy_old)
        )
        stored = half * hardening_modulus * (eqp + eqp_old) * (eqp - eqp_old)
        next_work[idx, 0] = previous_work[idx, 0] + total
        next_work[idx, 1] = previous_work[idx, 1] + total - plastic
        next_work[idx, 2] = previous_work[idx, 2] + stored
        next_work[idx, 3] = previous_work[idx, 3] + plastic - stored

        lame = bulk_modulus - wp.float64(2.0) * shear_modulus / wp.float64(3.0)
        _store_plane_tangent(
            next_tangent,
            idx,
            c11,
            c12,
            c16,
            c22,
            c26,
            c66,
            lame,
            lame + wp.float64(2.0) * shear_modulus,
            shear_modulus,
        )

    return _trial


def _validate_small_strain_call(
    umat_name: str,
    etot: np.ndarray,
    increment: np.ndarray,
    F0: np.ndarray,  # ruff: ignore[non-lowercase-parameter-name]
    F1: np.ndarray,  # ruff: ignore[non-lowercase-parameter-name]
    sigma: np.ndarray,
    DR: np.ndarray,  # ruff: ignore[non-lowercase-parameter-name]
    statev: np.ndarray,
    time: float,
    Wm: np.ndarray,  # ruff: ignore[non-lowercase-parameter-name]
    temp: np.ndarray | None,
    *,
    start: bool | None,
    options: dict[str, object],
) -> None:
    if umat_name != "EPICP":
        msg = f"from_point only supports EPICP, got {umat_name!r}"
        raise NotImplementedError(msg)
    count = etot.shape[-1] if etot.ndim else 0
    for field, width in zip(
        (etot, increment, sigma, statev, Wm), (6, 6, 6, 8, 4), strict=True
    ):
        if not count or field.shape != (width, count) or np.iscomplexobj(field):
            msg = f"Expected a real ({width}, {count}) nonempty material field"
            raise ValueError(msg)
    if temp is not None and (np.size(temp) not in {1, count} or np.any(temp)):
        msg = "only zero reference temperature is supported"
        raise NotImplementedError(msg)
    if np.size(F0) or np.size(F1) or DR.shape != (3, 3, count):
        msg = "expected small strains and identity rotations"
        raise NotImplementedError(msg)
    identity = np.eye(3)[:, :, None]
    if not np.array_equal(DR[:, :, :1], identity) or (
        DR.strides[2] != 0 and not np.array_equal(DR[:, :, 1:], DR[:, :, :-1])
    ):
        msg = "expected small strains and identity rotations"
        raise NotImplementedError(msg)
    accepted = {
        "ndi": (3,),
        "nshr": (None, 3),
        "corate": (None, 3),
        "kinematic_form": (None,),
        "work_correction": (True,),
        "tangent_output": ("box",),
        "DT": (None,),
        "condense": ("spatial_face",),
        "ncp": ("fischer_burmeister",),
        "integrator": ("default",),
        "tangent_mode": (_ALGORITHMIC_TANGENT,),
    }
    for key, value in options.items():
        if key != "n_threads" and (
            isinstance(value, np.ndarray) or value not in accepted.get(key, ())
        ):
            msg = f"Unsupported Simcoon option {key}={value!r}"
            raise NotImplementedError(msg)
    initial = time <= _INITIAL_TIME_TOL if start is None else bool(start)
    if initial and (np.any(sigma) or np.any(statev) or np.any(Wm)):
        msg = "initialization requires zero stress, state and work"
        raise ValueError(msg)


def _parse_solid_props(
    props: np.ndarray, *, pass_props: bool
) -> tuple[np.ndarray, float, float, float, float, bool]:
    if (
        np.iscomplexobj(props)
        or props.ndim not in {1, _TWO_DIM}
        or (props.ndim == _TWO_DIM and props.shape[1] != 1)
    ):
        msg = "EPICP requires one homogeneous real property vector"
        raise ValueError(msg)
    flat_props = np.ascontiguousarray(props.ravel(), dtype=np.float64)
    if not np.isfinite(flat_props).all():
        msg = "EPICP requires finite material properties"
        raise ValueError(msg)
    if (
        len(flat_props) < _TWO_DIM
        or flat_props[0] <= 0
        or not -1 < flat_props[1] < _MAX_POISSON
    ):
        msg = "Invalid elastic constants"
        raise ValueError(msg)
    if pass_props:
        if len(flat_props) < _MIN_CUSTOM_PROPS or (
            len(flat_props) > _ALPHA_INDEX
            and not np.isclose(flat_props[2], 0.0, atol=0.0)
        ):
            msg = "custom 3D law requires [E, nu, 0.0, ...] with zero thermal expansion"
            raise NotImplementedError(msg)
        bulk = float(flat_props[0] / (3.0 * (1.0 - 2.0 * flat_props[1])))
        shear = float(flat_props[0] / (2.0 * (1.0 + flat_props[1])))
        return flat_props, bulk, shear, 0.0, 0.0, False
    if len(flat_props) != _EPICP_PROP_COUNT:
        msg = "EPICP requires one homogeneous set of six real properties"
        raise ValueError(msg)
    young, poisson, alpha, strength, hardening, exponent = [
        float(v) for v in flat_props
    ]
    if not np.isclose(alpha, 0.0, atol=0.0) or exponent not in {
        _ROOT_EXPONENT,
        _LINEAR_EXPONENT,
    }:
        msg = "EPICP requires zero thermal expansion and exponent 0.5 or 1"
        raise NotImplementedError(msg)
    bulk = young / (3.0 * (1.0 - 2.0 * poisson))
    shear = young / (2.0 * (1.0 + poisson))
    return (
        flat_props,
        bulk,
        shear,
        strength,
        hardening,
        bool(np.isclose(exponent, _ROOT_EXPONENT, atol=0.0)),
    )


@dataclass(frozen=True)
class SolidJ2(_PairedJ2):
    """Pair a Simcoon EPICP batch with a three-dimensional Warp point update.

    The point follows either `simcoon_warp.plasticity.epicp_3d_point` (10 args)
    or `(strain, prev_strain, prev_stress, eqp_old, plastic_old, props)` (6 args,
    with `pass_props=True`) for arbitrary isotropic hardening laws such as Voce
    or general power-law hardening. Use `SolidJ2.from_point(point)` to build
    both the Simcoon batch and the resident GPU hook from one `@wp.func`.
    """

    pass_props: bool = False
    property_count: int | None = None

    @classmethod
    def from_point(
        cls, point: Any, *, device: str = "cuda:0", property_count: int | None = None
    ) -> "SolidJ2":
        """Build a paired 3D law from one Warp @wp.func without duplicating code."""
        if not isinstance(point, wp.Function):
            msg = "SolidJ2.from_point requires a Warp @wp.func"
            raise TypeError(msg)
        n_params = len(inspect.signature(point.func).parameters)
        if n_params == _SOLID_PROPS_ARGS:
            pass_props = True
        elif n_params == _SOLID_EPICP_ARGS:
            pass_props = False
        else:
            msg = (
                "SolidJ2.from_point expects a 10-argument epicp_3d_point or a "
                "6-argument (strain, prev_strain, prev_stress, eqp, ep, props) function"
            )
            raise TypeError(msg)

        # Keep Simcoon's argument names and positional calling convention.
        # ruff: ignore[non-lowercase-parameter-name]
        def batch(
            umat_name: str,
            etot: np.ndarray,
            Detot: np.ndarray,
            F0: np.ndarray,
            F1: np.ndarray,
            sigma: np.ndarray,
            DR: np.ndarray,
            props: np.ndarray,
            statev: np.ndarray,
            time: float,
            dtime: float,
            Wm: np.ndarray,
            temp: np.ndarray | None = None,
            *,
            start: bool | None = None,
            **options: object,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            del dtime
            _validate_small_strain_call(
                umat_name,
                etot,
                Detot,
                F0,
                F1,
                sigma,
                DR,
                statev,
                time,
                Wm,
                temp,
                start=start,
                options=options,
            )
            if property_count is not None and props.size != property_count:
                msg = f"Expected {property_count} properties for the supplied point law"
                raise ValueError(msg)
            flat_props, bulk, shear, strength, hardening, root = _parse_solid_props(
                props, pass_props=pass_props
            )
            arrays = [
                np.ascontiguousarray(np.asarray(field).T, dtype=np.float64)
                for field in (etot, Detot, sigma, statev, Wm)
            ]
            point_count = len(arrays[0])
            fields = [wp.array(arr, dtype=wp.float64, device=device) for arr in arrays]
            props_dev = wp.array(flat_props, dtype=wp.float64, device=device)
            outputs = [
                wp.empty((point_count, width), dtype=wp.float64, device=device)
                for width in (6, 8, 4, 36)
            ]
            wp.launch(
                _solid_j2_batch_kernel(point, pass_props=pass_props),
                dim=point_count,
                inputs=[
                    *fields,
                    props_dev,
                    bulk,
                    shear,
                    strength,
                    hardening,
                    root,
                ],
                outputs=outputs,
                device=device,
            )
            stress_out, state_out, work_out, tangent_out = (
                field.numpy() for field in outputs
            )
            return (
                stress_out.T,
                state_out.T,
                work_out.T,
                tangent_out.reshape(point_count, 6, 6).T,
            )

        return cls(batch, point, pass_props=pass_props, property_count=property_count)


class PlaneJ2(_PairedJ2):
    """Pair a Simcoon batch callable with its plane-strain Warp point function.

    Pass this object as the EPICP material's `umat` with `tangent_mode=2`.
    Fedoo calls `batch` for initialization and CPU updates. The resident solver
    uses `point` on each Newton trial without moving the history to the host.
    The two functions must implement the same law. The point function follows
    `simcoon_warp.plasticity.epicp_plane_point` (engineering shear, five history
    variables, four stresses and six independent tangent entries). Keep the
    isotropic elastic predictor and the stored hardening energy H p² / 2.
    """

    @classmethod
    def from_point(cls, point: Any, *, device: str = "cuda:0") -> "PlaneJ2":
        """Build a paired 2D plane-strain J2 law from one Warp @wp.func."""
        if not isinstance(point, wp.Function):
            msg = "PlaneJ2.from_point requires a Warp @wp.func"
            raise TypeError(msg)

        # Keep Simcoon's argument names and positional calling convention.
        # ruff: ignore[non-lowercase-parameter-name]
        def batch(
            umat_name: str,
            etot: np.ndarray,
            Detot: np.ndarray,
            F0: np.ndarray,
            F1: np.ndarray,
            sigma: np.ndarray,
            DR: np.ndarray,
            props: np.ndarray,
            statev: np.ndarray,
            time: float,
            dtime: float,
            Wm: np.ndarray,
            temp: np.ndarray | None = None,
            *,
            start: bool | None = None,
            **options: object,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            del dtime
            _validate_small_strain_call(
                umat_name,
                etot,
                Detot,
                F0,
                F1,
                sigma,
                DR,
                statev,
                time,
                Wm,
                temp,
                start=start,
                options=options,
            )
            if props.shape not in {(6,), (6, 1)} or np.iscomplexobj(props):
                msg = "EPICP requires one homogeneous set of six real properties"
                raise ValueError(msg)
            young, poisson, alpha, strength, hardening, exponent = [
                float(v) for v in props.ravel()
            ]
            if (
                not np.isfinite(props).all()
                or young <= 0
                or not -1 < poisson < _MAX_POISSON
            ):
                msg = "Invalid plane material properties"
                raise ValueError(msg)
            if not np.isclose(alpha, 0.0, atol=0.0) or not np.isclose(
                exponent, _LINEAR_EXPONENT, atol=0.0
            ):
                msg = (
                    "PlaneJ2 requires zero thermal expansion and linear hardening (m=1)"
                )
                raise NotImplementedError(msg)
            arrays = [
                np.ascontiguousarray(np.asarray(field).T, dtype=np.float64)
                for field in (etot, Detot, sigma, statev, Wm)
            ]
            point_count = len(arrays[0])
            fields = [wp.array(arr, dtype=wp.float64, device=device) for arr in arrays]
            outputs = [
                wp.empty((point_count, width), dtype=wp.float64, device=device)
                for width in (6, 8, 4, 36)
            ]
            wp.launch(
                _plane_j2_batch_kernel(point),
                dim=point_count,
                inputs=[
                    *fields,
                    young / (2.0 * (1.0 + poisson)),
                    young / (3.0 * (1.0 - 2.0 * poisson)),
                    strength,
                    hardening,
                ],
                outputs=outputs,
                device=device,
            )
            stress_out, state_out, work_out, tangent_out = (
                field.numpy() for field in outputs
            )
            return (
                stress_out.T,
                state_out.T,
                work_out.T,
                tangent_out.reshape(point_count, 6, 6).T,
            )

        return cls(batch, point)

    def bind(self, engine: Any, *, structured: bool) -> Callable[[Field64], None]:
        """Bind the compiled point update to this solver's trial buffers."""
        kernel = _j2_kernel(self.point, structured=structured)
        inputs = [
            wp.float64(engine.shear_modulus),
            wp.float64(engine.bulk_modulus),
            wp.float64(engine.yield_stress),
            wp.float64(engine.hardening_modulus),
        ]
        outputs = [
            engine.old_state,
            engine.trial_state,
            engine.trial_stress,
            engine.c32 if structured else engine.c64,
            engine.el_flag if structured else None,
            engine.bad,
        ]

        def evaluate(strain: Field64) -> None:
            wp.launch(kernel, engine.element_count, inputs=[*inputs, strain, *outputs])

        return evaluate
