"""Reproduce the example's refined scores without a GPU or a mesh generator."""

import numpy as np

from examples.design import Limits, load_trials
from examples.gyroid.compare import DATA


def test_connected_design_improves_both_flow_scores_within_stiffness_limits() -> None:
    paths = [DATA / f"{name}.npz" for name in ("reference", "start", "step-2")]
    reference, start, selected = load_trials(paths)
    with np.load(paths[0]) as data:
        limits = Limits(float(data["volume"]), data["tensor"], (0, 1, 3, 4, 5))
    for path in paths[1:]:
        with np.load(path) as data:
            assert limits.accepts(float(data["volume"]), data["tensor"])
            assert data["field"].shape == (16, 16, 16)
            assert data["loaded"].shape == (3, 3, 3, 3)
    assert start.stress < selected.stress < reference.stress
    assert (
        start.flow.capacity.min()
        < selected.flow.capacity.min()
        < reference.flow.capacity.min()
    )
    assert selected.flow.worst > start.flow.worst
