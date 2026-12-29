"""Adaptive fixed-volume gyroid design with conforming Tet4 edge bisection."""

import argparse
import logging
from itertools import combinations

import fedoo as fd
import numpy as np

from benchmarks.adjoint import graded_cell
from examples.nonlinear_adjoint import edges
from examples.resident_shape import PARAMETERS, Direction, check, improve, response

LOGGER = logging.getLogger(__name__)
PAIRS = np.array(list(combinations(range(4), 2)))


class Refinement:
    """Split complete edge stars. Each affected tetrahedron has one cut."""

    def __init__(self, mesh: fd.Mesh, gradient: np.ndarray) -> None:
        nodes = mesh.nodes
        cells = np.asarray(mesh.elements)
        self.count = len(nodes)
        longest, chosen, selected = self._select(nodes, cells, gradient)
        self.ends = np.column_stack(np.divmod(selected, self.count))
        marked = np.flatnonzero(np.isin(chosen, selected))
        self.cells = np.concatenate((cells, cells[marked]))
        # Map keys back to their midpoint indices in score order.
        order = np.argsort(selected)
        mid = self.count + order[np.searchsorted(selected[order], chosen[marked])]
        first, second = PAIRS[longest[marked]].T
        self.cells[marked, first] = mid
        self.cells[len(cells) + np.arange(len(marked)), second] = mid

    def _select(
        self, nodes: np.ndarray, cells: np.ndarray, gradient: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Requiring a common longest edge avoids conflicting cuts on shared faces.
        pairs = np.sort(cells[:, PAIRS], axis=2)
        keys = pairs[:, :, 0].astype(np.int64) * self.count + pairs[:, :, 1]
        delta = nodes[pairs[:, :, 0]] - nodes[pairs[:, :, 1]]
        longest = np.lexsort((keys, np.sum(delta**2, axis=2)), axis=1)[:, -1]
        chosen = keys[np.arange(len(cells)), longest]
        candidates, counts = np.unique(chosen, return_counts=True)
        all_keys, total = np.unique(keys, return_counts=True)
        eligible = candidates[counts == total[np.searchsorted(all_keys, candidates)]]
        if not len(eligible):
            msg = "No compatible edge stars"
            raise ValueError(msg)
        left, right = np.divmod(eligible, self.count)
        score = np.linalg.norm(gradient[left] - gradient[right], axis=1)
        selected = eligible[
            np.argsort(-score, kind="stable")[: max(1, len(eligible) // 4)]
        ]
        return longest, chosen, selected

    def apply(self, nodes: np.ndarray) -> fd.Mesh:
        """Create a fresh mesh for these coordinates and the chosen cuts."""
        points = np.vstack((nodes, nodes[self.ends].mean(axis=1)))
        return fd.Mesh(points, self.cells, "tet4")

    def pullback(self, gradient: np.ndarray) -> np.ndarray:
        """Each midpoint contributes half its gradient to each endpoint."""
        result = gradient[: self.count].copy()
        for endpoint in self.ends.T:
            np.add.at(result, endpoint, 0.5 * gradient[self.count :])
        return result

    def evaluate(
        self, mesh: fd.Mesh, law: str, *, gradient: bool = True
    ) -> tuple[float, np.ndarray]:
        """Restart the load path on the refined geometry."""
        value, field = response(self.apply(mesh.nodes), law, gradient=gradient)
        return value, self.pullback(field)


def optimize(n: int, iterations: int, law: str) -> fd.Mesh:
    """Rebuild the mesh between steps and compare both designs on the final cuts."""
    if iterations < 1:
        msg = "At least one refinement is required"
        raise ValueError(msg)
    fd.ModelingSpace("3D")
    mesh = graded_cell(n)
    reference = mesh
    volume = abs(np.linalg.det(edges(mesh.nodes, np.asarray(mesh.elements)))).sum()
    value, gradient = response(mesh, law)
    for index in range(iterations):
        refinement = Refinement(mesh, gradient)
        baseline, projected = refinement.evaluate(mesh, law)
        direction = Direction(mesh, projected, 3)
        check(direction, law, evaluate=refinement.evaluate)

        trial, value, _ = improve(
            direction,
            np.linalg.det(edges(reference.nodes, direction.cells)),
            baseline,
            law,
            evaluate=refinement.evaluate,
        )
        reference = refinement.apply(reference.nodes)
        mesh = refinement.apply(trial.nodes)
        current = np.linalg.det(edges(mesh.nodes, refinement.cells))
        np.testing.assert_allclose(abs(current).sum(), volume, rtol=1.0e-12, atol=0.0)
        LOGGER.info("%d Tet4, same cuts %.9g -> %.9g N", len(current), baseline, value)
        if index + 1 < iterations:
            value, gradient = response(mesh, law)
    initial = response(reference, law, gradient=False)[0]
    LOGGER.info("Final connectivity: initial %.9g N, optimized %.9g N", initial, value)
    return mesh


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--law", choices=tuple(PARAMETERS), default="EPICP")
    args = parser.parse_args()
    optimize(args.cells, args.iterations, args.law)
