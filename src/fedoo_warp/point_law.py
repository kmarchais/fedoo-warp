"""A single stateless plane strain law for NumPy and resident Warp solves."""

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
import warp as wp
from fedoo.core.mechanical3d import Mechanical3D
from fedoo.util.voigt_tensors import StressTensorList

if TYPE_CHECKING:
    A = B = C = I = Any
else:
    A = wp.array[wp.float64]
    B = wp.array2d[wp.float64]
    C = wp.array2d[wp.float32]
    I = wp.array[wp.int32]


@lru_cache(maxsize=32)
def _kernel(point, structured):
    evaluate: Any = wp.func(module="unique")(point)
    if TYPE_CHECKING:
        tangent_type = Any
    else:
        tangent_type = C if structured else B
    scalar = wp.float32 if structured else wp.float64

    @wp.kernel(module="unique", enable_backward=False)
    def material(strain: B, params: A, stress: B, c: tangent_type, bad: I):
        i = int(wp.tid())  # ty: ignore[invalid-argument-type]
        xx, yy, zz, xy, c11, c12, c16, c22, c26, c66 = evaluate(
            strain[0, i], strain[1, i], strain[3, i], params
        )
        stress[0, i] = xx
        stress[1, i] = yy
        stress[2, i] = zz
        stress[3, i] = xy
        c[0, i] = scalar(c11)
        c[1, i] = scalar(c12)
        c[2, i] = scalar(c16)
        c[3, i] = scalar(c22)
        c[4, i] = scalar(c26)
        c[5, i] = scalar(c66)
        for k in range(6):
            if not wp.isfinite(c[k, i]):
                wp.atomic_max(bad, 0, 1)
        for j in range(4):
            if not wp.isfinite(stress[j, i]):
                wp.atomic_max(bad, 0, 1)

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
        s, c = self._values(0.0, 0.0, 0.0, 1)
        if np.any(s):
            raise ValueError("plane point law must be stress-free at zero strain")
        self._initial = c
        # The auxiliary grid uses this stiffness scale for coarse corrections.
        plane = c[[0, 1, 3], :, :][:, [0, 1, 3], 0]
        if np.linalg.eigvalsh(plane).min() <= 0:
            raise ValueError("initial plane tangent must be positive definite")
        self.scale = float(plane[0, 0])

    def _values(self, x, y, g, n):
        values = self.point(x, y, g, self.parameters)
        if len(values) != 10:
            raise ValueError("expected four stresses and six tangent entries")
        s = np.zeros((6, n))
        c = np.zeros((6, 6, n))
        for i, v in enumerate(values[:4]):
            s[i] = v
        for (i, j), v in zip(
            ((0, 0), (0, 1), (0, 3), (1, 1), (1, 3), (3, 3)), values[4:], strict=True
        ):
            c[i, j] = c[j, i] = v
        if not (np.isfinite(s).all() and np.isfinite(c).all()):
            raise ValueError("nonfinite plane stress or tangent")
        return s, c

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
        s, c = self._values(strain[0], strain[1], strain[3], strain.shape[1])
        assembly.sv["Stress"] = StressTensorList(s)
        assembly.sv["TangentMatrix"] = c

    def bind(self, engine, structured):
        with wp.ScopedDevice(engine.device):
            params = wp.array(self.parameters.copy(), dtype=wp.float64)
            if structured:
                engine.el_flag.zero_()
            kernel = _kernel(self.point, structured)
            c = engine.c32 if structured else engine.c64
            size, stress, bad = engine.L, engine.trial_stress, engine.bad

            def evaluate(strain):
                wp.launch(
                    kernel,
                    size,
                    inputs=[strain, params, stress, c, bad],
                )

            return evaluate
