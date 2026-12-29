"""Compare complete forward and reverse Tet4 paths after warm-up, without meshing."""

import argparse
import logging
from time import perf_counter

import fedoo as fd
import meshers
import numpy as np
import warp as wp

from examples.graded_gyroid import surface
from examples.gyroid_shape import DEPTHS, STRENGTH
from examples.nonlinear_adjoint import Solid
from examples.resident_adjoint import solve
from examples.resident_shape import PARAMETERS, WEIGHTS

LOGGER = logging.getLogger(__name__)
METHODS = ("original", "double", "mixed")
Result = tuple[np.ndarray, float, np.ndarray]


def graded_cell(n: int) -> fd.Mesh:
    """Generate one mesh shared by all methods."""
    grid = meshers.generate(
        surface,
        bounds=(0, 1, 0, 1, 0, 1),
        cells=(n, n, n),
        band=(-1.0, 1.0),
        geometry_tolerance=0.02,
        expected_components=1,
    )
    return fd.Mesh(grid.points, grid.tetrahedra, "tet4")


def run(mesh: fd.Mesh, method: str, law: str = "EPICP") -> Result:
    """Include solver setup and return the same host fields in every case."""
    if law != "EPICP":
        parameter = PARAMETERS[law]
        return solve(mesh, DEPTHS, parameter, WEIGHTS, law=law, mixed=method == "mixed")
    if method == "original":
        model = Solid(mesh)
        steps = model.path(DEPTHS, STRENGTH)
        strength, shape = model.backward(steps, STRENGTH, WEIGHTS)
        return np.array([model.load @ step.force for step in steps]), strength, shape
    return solve(mesh, DEPTHS, STRENGTH, WEIGHTS, mixed=method == "mixed")


def errors(result: Result, reference: Result) -> np.ndarray:
    """Normalize each field by the peak magnitude of its reference."""
    return np.array([
        np.max(np.abs(actual - target)) / np.max(np.abs(target))
        for actual, target in zip(result, reference, strict=True)
    ])


def compare(mesh: fd.Mesh, law: str = "EPICP") -> None:
    """Rotate execution order and report medians and worst discrepancies."""
    methods = METHODS if law == "EPICP" else METHODS[1:]
    reference = None
    times = np.zeros((len(methods), 3))
    worst = np.zeros((len(methods), 3))
    for cycle in range(3):
        for index in np.roll(np.arange(len(methods)), -cycle):
            wp.synchronize()
            start = perf_counter()
            result = run(mesh, methods[index], law)
            wp.synchronize()
            times[index, cycle] = perf_counter() - start
            if reference is None:
                reference = result
            worst[index] = np.maximum(worst[index], errors(result, reference))
    np.testing.assert_array_less(worst, 1.0e-5)
    for method, samples, peaks in zip(methods, times, worst, strict=True):
        LOGGER.info(
            "%d Tet4 %s %.4f s, peak errors (reaction, material, shape) %s",
            len(np.asarray(mesh.elements)),
            method,
            np.median(samples),
            peaks,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, nargs="+", default=[10, 16, 20])
    parser.add_argument("--law", choices=tuple(PARAMETERS), default="EPICP")
    args = parser.parse_args()
    fd.ModelingSpace("3D")
    warm = graded_cell(10)
    for name in METHODS if args.law == "EPICP" else METHODS[1:]:
        run(warm, name, args.law)
    for size in args.cells:
        compare(graded_cell(size), args.law)
