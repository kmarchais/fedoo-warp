"""Reproduce the example's refined scores without a GPU or a mesh generator."""

import csv
from itertools import pairwise
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from examples.design import Limits, load_trials
from examples.gyroid.compare import COUPLED, DATA, compare, measurements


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


def test_reserve_clears_all_five_floors_on_the_finer_mesh() -> None:
    ref, start, _, reserve = measurements([])
    initial, updated = load_trials([start, reserve])
    assert updated.stress >= initial.stress
    assert updated.flow.capacity.min() > initial.flow.capacity.min()
    assert updated.flow.worst > initial.flow.worst
    protected = (0, 1, 3, 4, 5)
    with np.load(ref) as original, np.load(reserve) as design:
        limits = Limits(
            float(original["volume"]), original["tensor"], protected, 0.0005
        )
        assert limits.accepts(float(design["volume"]), design["tensor"])
        assert np.all(design["quadratic_ratios"][list(protected)] >= 1.0005)


def test_coupled_history() -> None:
    paths = [DATA / f"{name}.npz" for name in COUPLED]
    trials = load_trials(paths)
    with np.load(DATA / "reference.npz") as reference:
        limits = Limits(
            float(reference["volume"]), reference["tensor"], (0, 1, 3, 4, 5), 0.0005
        )
    for path in paths:
        with np.load(path) as design:
            assert limits.accepts(float(design["volume"]), design["tensor"])
    for before, after in pairwise(trials):
        assert after.stress > before.stress
        assert after.flow.worst > before.flow.worst
        assert after.flow.capacity.min() > before.flow.capacity.min()


def test_search_directory_and_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for index, design in [(10, "step-2"), (2, "start")]:
        copyfile(DATA / f"{design}.npz", tmp_path / f"step-{index}.npz")
    compare([tmp_path], as_csv=True)
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert [row["design"] for row in rows] == ["step-2", "step-10"]
    assert rows[0]["solid"] == "28"
    assert rows[0]["fluid"] == "24"
    assert float(rows[1]["retention"]) == pytest.approx(0.9836694)
    assert measurements([DATA]) == measurements([])


def test_compare_rejects_empty_and_mixed_grids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No steps"):
        compare([tmp_path])
    with np.load(DATA / "start.npz") as data:
        np.savez(
            tmp_path / "step-1.npz",
            field=data["field"],
            stress=data["stress"],
            compression=data["compression"],
            weights=data["weights"],
            loaded=data["loaded"],
            darcy=data["darcy"],
            solid_cells=data["solid_cells"],
            fluid_cells=16,
        )
    with pytest.raises(ValueError, match="mesh resolutions"):
        compare([DATA / "start.npz", tmp_path / "step-1.npz"])
