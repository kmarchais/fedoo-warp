"""Launch a user point law with each of the two tangent storage formats."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

import fedoo_warp as fw
from fedoo_warp import plane_kernels


# Warp infers multiple return values. An annotated tuple is not a device type.
# ruff: ignore[missing-return-annotation-for-private-function]
def _diagonal_law(
    strain_xx: wp.float64,
    strain_yy: wp.float64,
    strain_xy: wp.float64,
    parameters: wp.array[wp.float64],
):
    modulus = parameters[0]
    zero = strain_xx - strain_xx
    return (
        modulus * strain_xx,
        modulus * strain_yy,
        zero,
        modulus * strain_xy,
        modulus,
        zero,
        zero,
        modulus,
        zero,
        modulus,
    )


@pytest.mark.parametrize("layout", ["structured", "unstructured"])
def test_custom_tangent_storage(device: str, layout: str) -> None:
    structured = layout == "structured"
    law = fw.PlaneStrainLaw(_diagonal_law, [8.0])
    with wp.ScopedDevice(device):
        engine = SimpleNamespace(
            device=device,
            element_count=1,
            el_flag=wp.zeros(1, dtype=wp.int32),
            bad=wp.zeros(1, dtype=wp.int32),
            trial_stress=wp.zeros((4, 1), dtype=wp.float64),
            c32=wp.zeros((6, 1), dtype=wp.float32),
            c64=wp.zeros((6, 1), dtype=wp.float64),
        )
        strain = wp.array2d(
            np.array([[0.5], [-0.25], [0.0], [0.125]]), dtype=wp.float64
        )
        evaluate = law.bind(engine, structured=structured)
        evaluate(strain)
        tangent = engine.c32 if structured else engine.c64
        np.testing.assert_array_equal(engine.bad.numpy(), [0])
        np.testing.assert_array_equal(engine.trial_stress.numpy()[:, 0], [4, -2, 0, 1])
        np.testing.assert_array_equal(tangent.numpy()[:, 0], [8, 0, 0, 8, 0, 8])


def test_cpu_elastic_action_ignores_stale_plastic_tangents() -> None:
    """Unit extension of a square gives constant tractions on its four edges."""
    with wp.ScopedDevice("cpu"):
        displacement = np.r_[np.tile([0.0, 0.5, 1.0], 3), np.zeros(9)]
        product = wp.zeros(18, dtype=wp.float32)
        wp.launch(
            plane_kernels._sp_action_dot_f32,
            9,
            inputs=[
                3,
                2,
                9,
                2.0,
                2.0,
                0.25,
                0.25,
                1200.0,
                400.0,
                400.0,
                wp.full((6, 8), value=np.nan, dtype=wp.float32),
                wp.ones(8, dtype=wp.uint8),
                wp.ones(18, dtype=wp.float32),
                wp.array(displacement, dtype=wp.float32),
                product,
                wp.zeros(plane_kernels._BUCKETS, dtype=wp.float32),
                wp.zeros(1, dtype=wp.int32),
            ],
        )
        expected = np.outer([0.25, 0.5, 0.25], [-1.0, 0.0, 1.0])
        np.testing.assert_array_equal(
            product.numpy().reshape(2, 3, 3), [1200 * expected, 400 * expected.T]
        )
