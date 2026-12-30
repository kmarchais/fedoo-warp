"""Periodic Stokes on moving tetrahedra with condensed MINI velocity bubbles."""

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import SuperLU, splu, spsolve

COORD_TOL = 1.0e-10
MAX_INCIDENT = 2
RESIDUAL_LIMIT = 1.0e-7
AXES = (0, 1, 2)
FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
Solve = Callable[[csr_matrix, np.ndarray], np.ndarray]


@dataclass
class TetGrid:
    """Reference unit cube, with paired faces and a physical no-slip interface."""

    nodes: np.ndarray
    cells: np.ndarray

    def pairing(self) -> np.ndarray:
        """Map translated copies to one degree of freedom."""
        xyz = self.nodes
        if (
            not np.isfinite(xyz).all()
            or xyz.min() < -COORD_TOL
            or xyz.max() > 1 + COORD_TOL
        ):
            msg = "Expected a unit periodic cell"
            raise ValueError(msg)
        folded = np.mod(xyz.round(10), 1)
        unique, ids, count = np.unique(
            folded, axis=0, return_inverse=True, return_counts=True
        )
        if not np.array_equal(count, 2 ** np.sum(unique == 0, axis=1)):
            msg = "Unpaired periodic vertices"
            raise ValueError(msg)
        return ids.ravel()

    def interface(self, *, pairing: np.ndarray | None = None) -> np.ndarray:
        """Remove internal faces and paired cuts, leaving only the pore wall."""
        faces = self.cells[:, FACES].reshape(-1, 3)
        labels = (self.pairing() if pairing is None else pairing)[faces]
        # Encode sorted triples without changing lexicographic face order.
        size = int(labels.max()) + 1
        triples = np.sort(labels, axis=1)
        if size**3 <= np.iinfo(np.intp).max:
            keys = np.ravel_multi_index(triples.T, (size,) * 3)
            _, indices, count = np.unique(keys, return_index=True, return_counts=True)
        else:
            _, indices, count = np.unique(
                triples, axis=0, return_index=True, return_counts=True
            )
        if np.any(count > MAX_INCIDENT):
            msg = "Nonmanifold periodic mesh"
            raise ValueError(msg)
        single = faces[indices[count == 1]]
        xyz = self.nodes[single]
        if np.any(
            np.all(np.isclose(xyz, 0, rtol=0), axis=1)
            | np.all(np.isclose(xyz, 1, rtol=0), axis=1)
        ):
            msg = "Unpaired periodic triangles"
            raise ValueError(msg)
        return single


@dataclass
class Elements:
    """Physical P1 shape gradients and element volumes."""

    volume: np.ndarray
    gradients: np.ndarray

    @property
    def gram(self) -> np.ndarray:
        """Scalar Laplace matrices."""
        return self.volume[:, None, None] * (
            self.gradients @ self.gradients.transpose(0, 2, 1)
        )


def edges(nodes: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Map the reference tetrahedron to each physical element."""
    corners = nodes[cells]
    return corners[:, 1:] - corners[:, :1]


@dataclass
class Harmonic:
    """Reference Laplacian shared by the wall motion and its adjoint."""

    elements: Elements
    matrix: csr_matrix
    interior: SuperLU


class Pores:
    """Keep pressure gauges and no-slip constraints fixed across mesh motion."""

    def __init__(self, grid: TetGrid) -> None:
        self.grid = grid
        self.ids = grid.pairing()
        self.cells = self.ids[grid.cells]
        self.count = int(self.ids.max() + 1)
        self.free = np.ones(self.count, bool)
        self.skin = np.unique(grid.interface(pairing=self.ids))
        self.free[self.ids[self.skin]] = False
        self.orientation = np.sign(np.linalg.det(edges(grid.nodes, grid.cells)))
        graph = self.assemble(np.ones((len(self.cells), 4, 4)))
        self.networks, labels = connected_components(graph, directed=False)
        _, gauge = np.unique(labels, return_index=True)
        self.pressure = np.ones(self.count, bool)
        self.pressure[gauge] = False

    def moved(self, nodes: np.ndarray) -> Self | None:
        """Share topology only when the periodic node groups stay intact."""
        if nodes.shape != self.grid.nodes.shape:
            return None
        grid = TetGrid(nodes, self.grid.cells)
        # Sorting new coordinates may renumber whole groups. Keep the old
        # numbering (including pressure gauges) if the partition is identical.
        try:
            labels = grid.pairing()
        except ValueError:
            return None
        _, first = np.unique(self.ids, return_index=True)
        if labels.max() + 1 != self.count or not np.array_equal(
            labels[first][self.ids], labels
        ):
            return None
        # All other attributes describe topology or reference orientation.
        # Assembly and harmonic extension still recompute numerical values.
        moved = copy(self)
        moved.grid = grid
        return moved

    def elements(self, nodes: np.ndarray) -> Elements:
        """Reject a folded mesh before any flow calculation."""
        jacobian = edges(nodes, self.grid.cells)
        volume = self.orientation * np.linalg.det(jacobian) / 6
        if not np.all(np.isfinite(volume) & (volume > 0)):
            msg = "Collapsed or inverted pore element"
            raise ValueError(msg)
        grads = np.linalg.inv(jacobian).transpose(0, 2, 1)
        return Elements(
            volume, np.concatenate((-grads.sum(axis=1, keepdims=True), grads), axis=1)
        )

    def assemble(self, local: np.ndarray) -> csr_matrix:
        """Sum scalar contributions in periodic node order."""
        i, j = np.broadcast_arrays(self.cells[:, :, None], self.cells[:, None, :])
        return csr_matrix(
            (np.broadcast_to(local, i.shape).ravel(), (i.ravel(), j.ravel())),
            shape=(self.count, self.count),
        )

    def harmonic(self) -> Harmonic:
        """Factor once per group of solves on the same reference mesh."""
        elements = self.elements(self.grid.nodes)
        matrix = self.assemble(elements.gram)
        interior = matrix[self.free][:, self.free].tocsc()
        return Harmonic(elements, matrix, splu(interior))

    def extend(self, trace: np.ndarray, system: Harmonic | None = None) -> np.ndarray:
        """Harmonically extend periodic wall displacements to the fluid interior."""
        system = system or self.harmonic()
        wall = ~self.free
        values = np.zeros((self.count, *trace.shape[1:]))
        values[wall] = trace
        flat = values.reshape(self.count, -1)
        flat[self.free] = system.interior.solve(-(system.matrix[self.free] @ flat))
        return values[self.ids]

    def system(self, element: Elements) -> tuple[csr_matrix, np.ndarray, float]:
        r"""Condense the three interior bubbles in each tetrahedron.

        For b = Π λᵢ, the averages of b and |∇b|² are 1/840 and
        Σ|∇λᵢ|²/15120. Elimination changes the pressure block, the forcing
        and the integrated velocity. Each pressure gauge pins one network.
        """
        vol = element.volume
        grad = element.gradients
        tau = (3 / 140) / np.sum(grad**2, axis=(1, 2))
        gram = element.gram
        matrix = self.blocks(
            self.assemble(gram),
            self.assemble(-tau[:, None, None] * gram),
            [self.assemble(vol[:, None, None] * grad[:, :, i, None] / 4) for i in AXES],
        )
        mass = np.bincount(self.cells.ravel(), np.repeat(vol / 4, 4))
        np.add.at(
            pressure_load := np.zeros((self.count, 3)),
            self.cells,
            -(vol * tau)[:, None, None] * grad,
        )
        return matrix, self.loads(mass, pressure_load), float(vol @ tau)

    def blocks(
        self, laplace: csr_matrix, stabilization: csr_matrix, coupling: list[csr_matrix]
    ) -> csr_matrix:
        """Apply no-slip boundaries and pressure gauges to the five scalar blocks."""
        velocity = laplace[self.free][:, self.free]
        pressure = stabilization[self.pressure][:, self.pressure]
        coupling = [c[self.pressure][:, self.free] for c in coupling]
        blocks = [
            [velocity if i == j else None for j in AXES] + [coupling[i].T] for i in AXES
        ]
        return csr_matrix(bmat([*blocks, [*coupling, pressure]], format="csr"))

    def loads(self, mass: np.ndarray, pressure: np.ndarray) -> np.ndarray:
        """Use the same reduced order for the three driving gradients."""
        free = mass[self.free]
        velocity = np.repeat(np.eye(3), len(free), axis=0) * np.tile(free, 3)[:, None]
        return np.vstack((velocity, pressure[self.pressure]))

    def assemble_at(self, nodes: np.ndarray) -> tuple[csr_matrix, np.ndarray, float]:
        """Assemble the condensed system on a deformed grid."""
        return self.system(self.elements(nodes))

    def permeability(
        self, nodes: np.ndarray, volume: float, solve: Solve = spsolve
    ) -> np.ndarray:
        """Apply three unit gradients, averaging over the current total volume."""
        return self.response(nodes, volume, solve)[0]

    def response(
        self,
        nodes: np.ndarray,
        volume: float,
        solve: Solve = spsolve,
        *,
        replay: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Check solved or replayed fields against the current physical system."""
        if not np.isfinite(volume) or volume <= 0:
            msg = "Expected positive cell volume"
            raise ValueError(msg)
        matrix, rhs, bubble = self.assemble_at(nodes)
        x = solve(matrix, rhs) if replay is None else replay
        if x.shape != rhs.shape or not np.isfinite(x).all():
            msg = "Expected finite Stokes fields for all three pressure gradients"
            raise ValueError(msg)
        residual = np.linalg.norm(matrix @ x - rhs, axis=0) / np.linalg.norm(
            rhs, axis=0
        )
        if not np.all(residual < RESIDUAL_LIMIT):
            msg = f"Stokes residual {residual}"
            raise RuntimeError(msg)
        tensor = (rhs.T @ x + bubble * np.eye(3)) / volume
        if not np.allclose(tensor, tensor.T, atol=1.0e-11, rtol=1.0e-6):
            msg = "Stokes reciprocity failed"
            raise RuntimeError(msg)
        return tensor, x
