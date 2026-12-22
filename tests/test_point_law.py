"""Launch a user point law with each of the two tangent storage formats."""

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from fedoo_warp import PlaneStrainLaw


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
    law = PlaneStrainLaw(_diagonal_law, [8.0])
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
