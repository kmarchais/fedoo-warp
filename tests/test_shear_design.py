"""Periodic nucleation and separate shear limits."""

from itertools import islice

import fedoo as fd
import numpy as np
import pytest

from examples import multiload as ml
from examples import shear_design as sd
from examples.level_set import Sheet
from examples.periodic_topology import SIZE, euler, initial, raster


def test_periodic_image_competition() -> None:
    # Even a single pore meets copies of itself at the unit-cell boundaries.
    field = sd.walls(np.full((1, 3), 0.5))
    np.testing.assert_allclose(field[0], 0)
    assert field[SIZE // 2, SIZE // 2, SIZE // 2] > 0
    for (_, proposal), count in zip(sd.chambers(), (2, 4), strict=True):
        samples = raster(proposal, 48)
        assert euler(samples < np.quantile(samples, 0.39)) == count


def test_periodic_cylinders() -> None:
    solid = -np.ones((SIZE,) * 3)
    for axis, (_, cut) in enumerate(islice(sd.cylinders(solid, bore=True), 3)):
        assert np.all(np.moveaxis(cut, axis, 0)[:, 0, -1] > 0)
        assert np.all(np.moveaxis(cut, axis, 0)[:, 0, SIZE // 2] < 0)
    _, bridge = next(sd.cylinders(-solid, bore=False))
    assert np.all(bridge[:, -1, 0] < 0)


def test_changed_topology_must_still_pass_shear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fd.ModelingSpace("3D")
    cell = Sheet(initial(), fd.mesh.box_mesh(nx=3, ny=3, nz=3), 0.39)

    def design(score: float, shear: float) -> ml.Design:
        tensor = np.eye(6)
        tensor[4, 4] = shear
        return ml.Design(
            cell, np.full((3, 1), score), tensor, np.zeros(0), ml.WITH_SHEAR
        )

    reference = design(1, 1)
    feasible = design(1.05, 1)
    trials = iter([feasible, design(1.20, 0.999)])
    monkeypatch.setattr(sd, "screen", lambda _: -8)
    monkeypatch.setattr(sd, "trial", lambda *_: next(trials))
    assert sd.nucleate(reference, reference, 16, sd.chambers(), 2) is feasible
