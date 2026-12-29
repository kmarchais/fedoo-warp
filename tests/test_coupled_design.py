"""Directional objectives, feasibility and pressure-driven trial selection."""

from pathlib import Path

import fedoo as fd
import numpy as np
import pytest

from examples import coupled_design as cd
from examples import multiload as ml
from examples.level_set import Sheet


def point(name: str, score: float, flow: tuple[float, float, float]) -> cd.Point:
    fd.ModelingSpace("3D")
    sheet = Sheet(np.zeros((8,) * 3), fd.mesh.box_mesh(nx=3, ny=3, nz=3), 0.39)
    design = ml.Design(
        sheet, np.full((3, 3), score), np.eye(6), np.zeros(0), ml.WITH_SHEAR
    )
    return cd.Point(name, design, np.diag(flow))


def test_saved_objectives(tmp_path: Path) -> None:
    cell = point("sample", 2, (1.0, 3.0, 4.0))
    cell.design.stress[:, -1] = [3.0, 4.0, 6.0]
    path = tmp_path / "cell.npz"
    cell.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert data["stress"].shape == (3, len(data["compression"]))
        stress = data["weights"] @ data["stress"][:, -1]
        np.testing.assert_allclose(
            np.r_[stress, np.diag(data["darcy"])], cell.objectives
        )


def test_keep_each_direction_in_frontier() -> None:
    strong = point("strong", 2, (1.0, 1.0, 1.0))
    transverse = point("transverse", 1, (1.0, 2.0, 1.0))
    worse = point("worse", 1, (1.0, 1.0, 1.0))
    trade = cd.frontier([worse, transverse, strong])
    assert [p.name for p in trade] == ["strong", "transverse"]
    assert not cd.frontier([])
    transverse.darcy[1, 1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        cd.frontier(trade)


def test_flow_cannot_buy_lower_stiffness() -> None:
    ref = point("original", 1, (1.0, 1.0, 1.0)).design
    candidate = point("candidate", 2, (3.0, 3.0, 3.0)).design
    candidate.tensor[5, 5] = 0.999
    assert cd.measure("invalid", candidate, ref, 16) is None


def test_reject_unresolved_flow_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    ref = point("original", 1, (1.0, 1.0, 1.0)).design
    monkeypatch.setattr(cd, "connected_porosity", lambda _: True)
    with pytest.raises(ValueError, match="does not resolve"):
        cd.measure("closed", ref, ref, 16)


def test_flow_feedback_moves_window(monkeypatch: pytest.MonkeyPatch) -> None:
    low = point("small", 1, (1.0, 1.0, 1.0))
    # Narrow and wide limits both pass the same volume check. Model a
    # breakthrough at different trial sizes and check bisection responds.
    monkeypatch.setattr(cd, "raster", lambda field, _: field)
    monkeypatch.setattr(cd, "open_pores", lambda _: True)
    end = np.linspace(0.0, 1.0, 8**3).reshape((8,) * 3)
    low.design.sheet.design = 1 - end

    def solve(midpoint_flow: float) -> float:
        order = iter([16.0, midpoint_flow, 4.0, 4.0, 4.0, 4.0])
        monkeypatch.setattr(
            cd, "permeability", lambda _: np.diag([16.0, 16.0, next(order)])
        )
        return float(cd.intermediate(low, end, 8, 0.39)[-1, -1, -1])

    assert solve(16.0) < 0.5 < solve(1.0)
