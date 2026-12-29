"""Check the design rule using synthetic, nonmonotone response data."""

from pathlib import Path

import numpy as np
import pytest

from examples.design import (
    Limits,
    Transport,
    Trial,
    frontier,
    load_trials,
    search,
    strongest_retention,
)


def test_minimum_includes_intermediate_and_off_axis_states() -> None:
    baseline = np.diag([1.0, 2.0, 3.0])
    path = np.tile(baseline, (3, 3, 1, 1))
    path[0, 1, 2, 2] = 1.5
    response = Transport(baseline, path)
    assert response.worst == 0.5
    np.testing.assert_array_equal(response.capacity, [1.0, 2.0, 1.5])
    # Smaller absolute capacity but better retention must not erase the first design.
    low = Transport(baseline / 2, np.tile(baseline / 2, (3, 3, 1, 1)))
    assert len(frontier([response, low], lambda r: np.r_[r.worst, r.capacity])) == 2


def test_unphysical_transport_rejected() -> None:
    states = np.tile(np.eye(3), (3, 3, 1, 1))
    states[0, 1, 1, 0] = 1.0
    with pytest.raises(ValueError, match="reciprocal"):
        Transport(np.eye(3), states)
    with pytest.raises(ValueError, match="permeability"):
        Transport(np.eye(3), states[:, 0])


def _trial(control: float, stress: float, ratio: float) -> Trial:
    flow = Transport(np.eye(3), np.tile(ratio * np.eye(3), (3, 3, 1, 1)))
    return Trial(np.full((2, 2, 2), control), stress, flow)


def test_refit_and_resolve_on_both_sides_of_floor() -> None:
    strong = _trial(0, 12, 0.8)
    porous = _trial(1, 8, 0.99)
    controls = []

    def measure(field: np.ndarray) -> Trial:
        control = float(field.mean())
        controls.append(control)
        return _trial(control, 12 - 5 * control, 0.8 + 0.2 * control)

    fitted = search(strong, porous, 10, measure, 2)
    np.testing.assert_allclose(controls, [0.45, 0.36])
    assert fitted[2].stress < 10
    assert strongest_retention(fitted, 10) is fitted[3]
    assert strongest_retention(fitted, 12) is strong
    with pytest.raises(ValueError, match="No design"):
        strongest_retention(fitted, 13)


def test_search_checks_endpoints_and_rejects_bad_geometry() -> None:
    strong = _trial(0, 12, 0.8)
    porous = _trial(1, 8, 0.99)
    with pytest.raises(ValueError, match="bracket"):
        search(porous, strong, 10, lambda _: None, 1)
    assert len(search(strong, porous, 10, lambda _: None, 2)) == 2
    assert len(search(strong, _trial(1, 8, 0.7), 10, lambda _: porous, 2)) == 2
    porous.flow = Transport(np.eye(3), np.tile(np.eye(3), (3, 2, 1, 1)))
    with pytest.raises(ValueError, match="histories"):
        search(strong, porous, 10, lambda _: None, 1)


def test_budget_and_individual_stiffness_floors() -> None:
    limits = Limits(0.39, np.eye(6), (0, 1, 3, 4, 5))
    assert limits.accepts(0.39, np.eye(6))
    assert not limits.accepts(0, np.eye(6))
    assert not limits.accepts(0.4, np.eye(6))
    for axis in range(6):
        tensor = np.eye(6) * 2
        tensor[axis, axis] = 0.99
        assert limits.accepts(0.39, tensor) == (axis == 2)


def test_rank_saved_measurements_with_identical_conditions(tmp_path: Path) -> None:
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    state = {
        "field": np.ones((2, 2, 2)),
        "compression": np.array([0.002, 0.004]),
        "weights": np.array([0.2, 0.2, 0.6]),
        "stress": np.array([[10, 20], [10, 20], [10, 30]]),
        "darcy": np.eye(3),
        "loaded": np.tile(np.eye(3), (3, 2, 1, 1)),
        "solid_cells": 24,
        "fluid_cells": 16,
    }
    np.savez(a, allow_pickle=False, **state)
    assert load_trials([a])[0].stress == pytest.approx(26)
    np.savez(b, allow_pickle=False, **(state | {"compression": [0.002, 0.006]}))
    with pytest.raises(ValueError, match="loading"):
        load_trials([a, b])
    np.savez(b, allow_pickle=False, **(state | {"fluid_cells": 24}))
    with pytest.raises(ValueError, match="resolutions"):
        load_trials([a, b])
