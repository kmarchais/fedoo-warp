"""Verify the independently compiled interpolation used inside Meshers."""

import numpy as np
import pytest

from examples.periodic_topology import sample
from examples.spline_mesh import PeriodicSpline


@pytest.mark.parametrize("size", [7, 16])
def test_periodic_spline(size: int) -> None:
    rng = np.random.default_rng(42)
    field = rng.normal(size=(size,) * 3)
    evaluate = PeriodicSpline(field)
    knots = np.arange(size + 1) / size
    seam = np.array([-1.0e-14, 0.0, 1.0, 1.0 + 1.0e-14])
    points = np.vstack((
        rng.uniform(-0.2, 1.2, (4096, 3)),
        np.repeat(np.r_[knots, seam][:, None], 3, axis=1),
    ))
    for batch in (points, points[-1:]):
        np.testing.assert_allclose(
            evaluate(*batch.T), sample(field, batch), rtol=0.0, atol=3.0e-15
        )


def test_invalid_spline_inputs() -> None:
    with pytest.raises(ValueError, match="cubic"):
        PeriodicSpline(np.ones((4, 5, 6)))
    evaluate = PeriodicSpline(np.ones((4, 4, 4)))
    with pytest.raises(ValueError, match="coordinate"):
        evaluate(np.ones(1), np.ones(2), np.ones(1))
