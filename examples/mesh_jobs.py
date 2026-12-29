"""Prepare independent meshes while the parent solves the solid problem."""

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context

import fedoo as fd
import meshers
import numpy as np

from examples import periodic_topology as pt
from examples.level_set import Sheet


def _cpu_only() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    fd.ModelingSpace("3D")


def mesh_pool() -> ProcessPoolExecutor:
    """Spawn one CPU worker each for the verification solid and pore space."""
    return ProcessPoolExecutor(
        max_workers=2, mp_context=get_context("spawn"), initializer=_cpu_only
    )


def _build(
    field: np.ndarray, cells: int, components: int | None
) -> tuple[np.ndarray, np.ndarray, float] | str:
    # Transfer arrays only. Neither Fedoo state nor native exceptions are portable.
    try:
        sheet = pt.mesh_field(field, cells, expected_components=components)
    except meshers.MeshingError as exc:
        return str(exc)
    return sheet.mesh.nodes, np.asarray(sheet.mesh.elements), sheet.volume


def schedule(
    pool: ProcessPoolExecutor | None,
    scope: ExitStack,
    field: np.ndarray,
    cells: int,
    components: int | None,
) -> Callable[[], Sheet]:
    """Collect a mesh only if earlier constraints pass, preserving rejection order."""
    if pool is None:
        if components == 1:
            return lambda: pt.mesh_field(field, cells)
        return lambda: pt.mesh_field(field, cells, expected_components=components)

    snapshot = field.copy()
    job = pool.submit(_build, snapshot, cells, components)
    scope.callback(job.cancel)

    def collect() -> Sheet:
        result = job.result()
        if isinstance(result, str):
            raise meshers.MeshingError(result)
        points, tetrahedra, volume = result
        return Sheet(snapshot, fd.Mesh(points, tetrahedra, "tet4"), volume)

    return collect
