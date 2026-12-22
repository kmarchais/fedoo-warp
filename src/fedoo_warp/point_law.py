"""A single stateless plane strain law for NumPy and resident Warp solves."""

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from fedoo.core.mechanical3d import Mechanical3D
from fedoo.util.voigt_tensors import StressTensorList

if TYPE_CHECKING:
    ParameterArray = Field64 = Field32 = StatusArray = Any
else:
    ParameterArray = wp.array[wp.float64]
    Field64 = wp.array2d[wp.float64]
    Field32 = wp.array2d[wp.float32]
    StatusArray = wp.array[wp.int32]


@lru_cache(maxsize=32)
def _kernel(point, structured):
    evaluate: Any = wp.func(module="unique")(point)
    if TYPE_CHECKING:
        tangent_type = Any
    else:
        tangent_type = Field32 if structured else Field64
    scalar = wp.float32 if structured else wp.float64

    @wp.kernel(module="unique", enable_backward=False)
    def material(
        strain: Field64,
        params: ParameterArray,
        stress: Field64,
        tangent: tangent_type,
        failure_flag: StatusArray,
    ):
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


class PlaneStrainLaw(Mechanical3D):
    """Stateless small-strain material with a symmetric positive tangent.

    Pass a typed Python function of (exx, eyy, gamma_xy, parameters). It must
    work on NumPy arrays and Warp doubles. Return xx, yy, zz, xy stress then
    the upper triangle of d(xx, yy, xy)/d(exx, eyy, gamma_xy) in row order.
    Parameters are constant during a solve.
    """

    def __init__(self, point, parameters, name=""):
        super().__init__(name=name)
        self.point = point
        self.parameters = np.array(parameters, dtype=np.float64, copy=True)
        if self.parameters.ndim != 1 or not np.isfinite(self.parameters).all():
            raise ValueError("expected a finite vector of material parameters")
        self.parameters.setflags(write=False)
        stress, tangent = self._values(0.0, 0.0, 0.0, 1)
        if np.any(stress):
            raise ValueError("plane point law must be stress-free at zero strain")
        self._initial = tangent
        # The auxiliary grid uses this stiffness scale for coarse corrections.
        plane = tangent[[0, 1, 3], :, :][:, [0, 1, 3], 0]
        if np.linalg.eigvalsh(plane).min() <= 0:
            raise ValueError("initial plane tangent must be positive definite")
        self.scale = float(plane[0, 0])

    def _values(self, strain_xx, strain_yy, shear_strain, point_count):
        values = self.point(strain_xx, strain_yy, shear_strain, self.parameters)
        if len(values) != 10:
            raise ValueError("expected four stresses and six tangent entries")
        stress = np.zeros((6, point_count))
        tangent = np.zeros((6, 6, point_count))
        for i, component in enumerate(values[:4]):
            stress[i] = component
        for (i, j), component in zip(
            ((0, 0), (0, 1), (0, 3), (1, 1), (1, 3), (3, 3)), values[4:], strict=True
        ):
            tangent[i, j] = tangent[j, i] = component
        if not (np.isfinite(stress).all() and np.isfinite(tangent).all()):
            raise ValueError("nonfinite plane stress or tangent")
        return stress, tangent

    def initialize(self, assembly, pb):
        if (
            assembly.space.get_dimension() != "2Dplane"
            or assembly.weakform.nlgeom
            or getattr(assembly, "_nlgeom", False)
        ):
            raise ValueError("PlaneStrainLaw requires small-strain 2Dplane")
        assembly.sv["TangentMatrix"] = np.broadcast_to(
            self._initial, (6, 6, assembly.n_gauss_points)
        )

    def update(self, assembly, pb):
        strain = np.asarray(assembly.sv["Strain"])
        stress, tangent = self._values(strain[0], strain[1], strain[3], strain.shape[1])
        assembly.sv["Stress"] = StressTensorList(stress)
        assembly.sv["TangentMatrix"] = tangent

    def bind(self, engine, structured):
        with wp.ScopedDevice(engine.device):
            params = wp.array(self.parameters.copy(), dtype=wp.float64)
            if structured:
                engine.el_flag.zero_()
            kernel = _kernel(self.point, structured)
            tangent = engine.c32 if structured else engine.c64
            size, stress, failure_flag = (
                engine.element_count,
                engine.trial_stress,
                engine.bad,
            )

            def evaluate(strain):
                wp.launch(
                    kernel,
                    size,
                    inputs=[strain, params, stress, tangent, failure_flag],
                )

            return evaluate
