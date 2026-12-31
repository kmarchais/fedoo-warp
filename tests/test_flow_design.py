"""Exercise shape moves independently of the nonlinear and hydraulic solves."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from examples.design import Transport, Trial
from examples.flow_design import NoAscentError, better, filtered_maximin, maximin


def test_smooth_joint_step_preserves_floor_and_volume() -> None:
    # A and B have opposite effects on the first two control variables.
    modes = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [1.0, 0.0, -1.0]])
    loads = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    result = maximin(
        loads, modes, np.array([0.1, 0.0, 0.0]), np.array([0.0, 1.0, 1.0]), 0.25
    )
    np.testing.assert_allclose(result, [-0.1, 0.05, 0.05], atol=1.0e-10)
    with pytest.raises(NoAscentError):
        maximin(loads, modes, np.zeros(3), np.ones(3), 0.25)
    with pytest.raises(ValueError, match="move limit"):
        maximin(loads, modes, np.zeros(3), np.ones(3), 0.0)


def test_shape_update_must_improve_both_hydraulic_metrics() -> None:
    def trial(k: float, fraction: float, stress: float = 1.0) -> Trial:
        base = np.eye(3) * k
        measured = Transport(base, np.tile(base * fraction, (3, 3, 1, 1)))
        return Trial(np.zeros(3), stress, measured)

    start = trial(1.0, 0.85)
    assert not better(trial(0.8, 0.99), start)
    assert not better(trial(1.3, 0.80), start)
    assert not better(trial(1.1, 0.95, 0.99), start)
    assert better(trial(1.1, 0.90), start)


def test_full_space_move_reaches_filtered_bound() -> None:
    load = np.ones((8, 8, 8))
    load[4:] = -1
    limit = 0.075
    change = filtered_maximin(
        load[None], np.ones_like(load), np.zeros(1), np.ones(1), limit
    )
    # Symmetry makes the sign of this load the optimal raw step.
    expected = gaussian_filter(limit * load, 0.65, mode="wrap")
    np.testing.assert_allclose(change, expected, atol=1e-12)
    assert abs(change.sum()) < 1e-12
    assert np.abs(change).max() <= limit + 1e-12


def test_volume_constraint_can_prevent_ascent() -> None:
    volume = np.ones((4, 4, 4))
    with pytest.raises(NoAscentError):
        filtered_maximin(volume[None], volume, np.zeros(1), np.ones(1), 0.075)
