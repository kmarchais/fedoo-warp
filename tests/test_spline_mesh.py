"""Verify the independently compiled interpolation used inside Meshers."""

import numpy as np
import pytest
from scipy.interpolate import BSpline

from examples.periodic_topology import sample, surface_velocity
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
    with pytest.raises(ValueError, match="coordinate"):
        evaluate.gradient(np.ones(1), np.ones(2), np.ones(1))


@pytest.mark.parametrize("size", [1, 3, 7, 16])
def test_gradient_matches_cubic_basis(size: int) -> None:
    rng = np.random.default_rng(42 + size)
    field = rng.normal(size=(size,) * 3)
    spline = PeriodicSpline(field)
    knots = np.arange(size + 1) / size
    points = np.vstack((
        rng.uniform(-0.2, 1.2, (64, 3)),
        np.repeat(knots[:, None], 3, axis=1),
        [[0.0, 0.1, 0.2], [1.0, 0.1, 0.2]],
    ))
    # Differentiate SciPy's spline basis independently, including at the seam.
    basis = BSpline(np.arange(-3, size + 4), np.eye(size + 3), 3)
    coords = (points.T % 1) * size
    weights = basis(coords)
    deriv = size * basis(coords, nu=1)
    padded = np.pad(field, (1, 2), mode="wrap")
    gradient = spline.gradient(*points.T)
    for axis in range(3):
        factors = weights.copy()
        factors[axis] = deriv[axis]
        expected = np.einsum("ni,nj,nk,ijk->n", *factors, padded)
        np.testing.assert_allclose(gradient[:, axis], expected, atol=1e-13, rtol=1e-13)
    np.testing.assert_array_equal(gradient[-1], gradient[-2])
    np.testing.assert_array_equal(spline.gradient(*points[:1].T), gradient[:1])


def test_wall_motion_at_periodic_seam() -> None:
    field = np.random.default_rng(8).normal(size=(8,) * 3)
    points = np.array([[0, 0.3, 0.2], [1, 0.3, 0.2], [0, 0, 0.7], [0.3, 0.5, 0.65]])
    motion = surface_velocity(field, points)
    np.testing.assert_array_equal(motion[0], motion[1])
    np.testing.assert_array_equal(motion[points == 0], 0.0)
    # For F(x) + t = 0, the free coordinates satisfy dF(x(t))/dt = -1.
    step = 1.0e-6
    diff = sample(field, points + step * motion) - sample(field, points - step * motion)
    np.testing.assert_allclose(diff / (2 * step), -1.0, atol=1e-8, rtol=0.0)


def test_gradient_batches_and_result_ownership() -> None:
    spline = PeriodicSpline(np.random.default_rng(42).normal(size=(8,) * 3))
    rng = np.random.default_rng(18)
    points = rng.random((8193, 3))
    one = spline.gradient(*points[:1].T)
    batch = spline.gradient(*points.T)
    saved = batch.copy()
    spline.gradient(*points[::-1].T)
    np.testing.assert_array_equal(batch, saved)
    np.testing.assert_array_equal(batch[:1], one)
    assert spline.gradient(*points[:0].T).shape == (0, 3)
    assert spline(*points[:0].T).shape == (0,)


def test_invalid_points_do_not_wrap_onto_the_seam() -> None:
    spline = PeriodicSpline(np.ones((4, 4, 4)))
    bad = np.array([np.nan, np.inf, -np.inf])
    zeros = np.zeros(3)
    assert np.isnan(spline(zeros, bad, zeros)).all()
    assert np.isnan(spline.gradient(bad, zeros, zeros)).all()
