"""Recompute the accepted gyroids and check both fields before rendering."""

import logging
from pathlib import Path

import fedoo as fd
import numpy as np
import simcoon_warp as sw

from examples.design import Limits
from examples.flow_design import better
from examples.gyroid.compare import COUPLED, DATA
from examples.gyroid.refine import measure
from examples.loaded_design import Measurement, checked_euler
from examples.multiload import DEPTHS, WITH_SHEAR
from examples.nonlinear_adjoint import HARDENING, POISSON, YOUNG, Solid
from examples.nucleation import STRENGTH
from videos.gallery.flow import Z, streamlines

LOGGER = logging.getLogger(__name__)


def plastic_strain(result: Measurement) -> np.ndarray:
    """Replay the accepted z history and recover each macroscopic stress."""
    solid = Solid(result.sheet.mesh)
    count = len(solid.cells)
    state = np.zeros((8, count))
    work = np.zeros((4, count))
    previous = np.zeros((6, count))
    for index, depth in enumerate(DEPTHS):
        displacement = result.fluctuation[Z, index].copy()
        displacement[:, Z] -= depth * result.sheet.mesh.nodes[:, Z]
        strain = solid.strain(displacement.ravel())
        stress, state, work, _ = sw.solid_umat(
            previous,
            strain - previous,
            np.zeros_like(previous),
            state,
            work,
            YOUNG,
            POISSON,
            STRENGTH,
            HARDENING,
            1.0,
        )
        np.testing.assert_allclose(
            -stress[Z] @ solid.volume, result.stress[Z, index], rtol=1e-8
        )
        previous = strain
    return state[1]


def save_coupled(output: Path, palette: np.ndarray) -> None:
    """Use only the spline from each checkpoint. Solve both fields on finer grids."""
    fd.ModelingSpace("3D")
    with np.load(DATA / "reference.npz") as reference:
        limits = Limits(
            float(reference["volume"]), reference["tensor"], WITH_SHEAR, margin=0.0005
        )
    arrays = {}
    scores = []
    previous = None
    for step, name in enumerate(COUPLED):
        LOGGER.info("Step %d: remeshing %s", step, name)
        with np.load(DATA / f"{name}.npz") as saved:
            result = measure(saved["field"], solid=28, fluid=24)
        if result.motion.fluid.networks != 1 or checked_euler(result.sheet) is None:
            msg = f"{name} failed the geometry checks"
            raise ValueError(msg)
        if not limits.accepts(result.sheet.volume, result.tensor):
            msg = f"{name} failed the fine volume or stiffness check"
            raise ValueError(msg)
        trial = result.trial
        if previous is not None and not better(trial, previous):
            msg = f"{name} did not retain the joint improvement after refinement"
            raise ValueError(msg)
        previous = trial
        scores.append((trial.stress, trial.flow.capacity.min(), trial.flow.worst))
        LOGGER.info("Step %d: stress, minimum K/L² and retention %s", step, scores[-1])
        arrays[f"plastic_{step}"] = plastic_strain(result)
        arrays[f"cells_{step}"] = result.motion.solid.cells
        paths, wall = streamlines(result, len(DEPTHS))
        arrays[f"paths_{step}"] = paths
        arrays[f"nodes_{step}"] = wall
    intervals = 54
    np.savez(
        output,
        **arrays,
        intervals=intervals,
        frames=intervals * len(scores),
        fps=16,
        metrics=scores,
        palette=palette,
        cap=max(arrays[f"paths_{i}"][:, :, 3].max() for i in range(len(scores))),
        strain_cap=max(arrays[f"plastic_{i}"].max() for i in range(len(scores))),
        allow_pickle=False,
    )
