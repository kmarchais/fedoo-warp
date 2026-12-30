"""Move a periodic fluid mesh with the trace of a solid displacement field."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree

from examples.pore_fem import AXES, Harmonic, Pores, TetGrid

NODES_PER_FACE = 3
SPACE = 3


def closest(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closest point to the origin in each triangle, in barycentric coordinates."""
    # The closest point is the orthogonal projection or lies on an edge.
    basis = triangles[:, 1:] - triangles[:, :1]
    normal = basis @ basis.transpose(0, 2, 1)
    pair = np.linalg.solve(normal, -basis @ triangles[:, 0, :, None])[:, :, 0]
    weights = np.column_stack((1 - pair.sum(axis=1), pair))
    dist = np.linalg.norm((weights[:, None] @ triangles)[:, 0], axis=1)
    dist[weights.min(axis=1) < 0] = np.inf
    for i in AXES:
        j = (i + 1) % NODES_PER_FACE
        direction = triangles[:, j] - triangles[:, i]
        t = np.clip(
            -(triangles[:, i] * direction).sum(axis=1) / (direction**2).sum(axis=1),
            0,
            1,
        )
        gap = np.linalg.norm(triangles[:, i] + direction * t[:, None], axis=1)
        use = gap < dist
        dist[use] = gap[use]
        weights[use] = 0
        weights[use, i] = 1 - t[use]
        weights[use, j] = t[use]
    return weights, dist


def _candidates(
    triangles: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cull triangles using the periodic distance to a known point on the wall."""
    centers = triangles.mean(axis=1)
    radius = np.linalg.norm(triangles - centers[:, None], axis=2).max()
    tree = KDTree(centers % 1, boxsize=1.0)
    # The nearest centroid's triangle gives an upper bound on the true gap.
    nearest = tree.query(targets)[1]
    seed = triangles[nearest] - targets[:, None]
    seed -= np.rint(centers[nearest] - targets)[:, None]
    _, bound = closest(seed)
    bound += 16 * np.finfo(float).eps
    near = tree.query_ball_point(targets, bound + radius)
    rows = np.repeat(np.arange(len(targets)), [len(group) for group in near])
    ids = np.concatenate(near).astype(int)
    # A periodic triangle whose bounding box misses the ball cannot win.
    shift = np.rint(centers[ids] - targets[rows])
    local = targets[rows] + shift
    keep = np.all(
        (triangles.min(axis=1)[ids] - local <= bound[rows, None])
        & (local - triangles.max(axis=1)[ids] <= bound[rows, None]),
        axis=1,
    )
    rows, ids = rows[keep], ids[keep]
    offsets = triangles[ids] - targets[rows, None]
    offsets -= shift[keep, None]
    return rows, ids, offsets


def projection(
    solid: TetGrid, targets: np.ndarray, *, faces: np.ndarray | None = None
) -> tuple[csr_matrix, float]:
    """Project wall samples onto the nearest periodic copy of the solid."""
    if faces is None:
        faces = solid.interface()
    triangles = solid.nodes[faces]
    rows, ids, offsets = _candidates(triangles, targets)
    weights, distance = closest(offsets)
    first = np.lexsort((distance, rows))[np.r_[0, np.cumsum(np.bincount(rows))[:-1]]]
    trace = csr_matrix(
        (
            weights[first].ravel(),
            (
                np.repeat(np.arange(len(targets)), NODES_PER_FACE),
                faces[ids[first]].ravel(),
            ),
        ),
        shape=(len(targets), len(solid.nodes)),
    )
    return trace, float(distance[first].max())


def _jacobians(grid: TetGrid, nodes: np.ndarray) -> np.ndarray:
    """Signed Tet4 volume factors, with no batched LU factorization."""
    origin, a, b, c = np.take(nodes, grid.cells.T, axis=0)
    return np.einsum("ij,ij->i", a - origin, np.cross(b - origin, c - origin))


@dataclass
class Motion:
    """Map all periodic solid fluctuations to the fluid wall once per mesh pair."""

    solid: TetGrid
    fluid: Pores

    def __post_init__(self) -> None:
        _, first = np.unique(self.fluid.ids, return_index=True)
        self.targets = first[~self.fluid.free]
        # A remesh creates a new Motion. Keep the physical wall nodes and
        # periodic representatives for every lift and shape derivative here.
        ids = self.solid.pairing()
        _, representatives = np.unique(ids, return_index=True)
        self._copies = representatives[ids]
        self.faces = self.solid.interface(pairing=ids)
        self.skin = np.unique(self.faces)
        self.trace, self.gap = projection(
            self.solid, self.fluid.grid.nodes[self.targets], faces=self.faces
        )
        self.reference = (
            _jacobians(self.solid, self.solid.nodes),
            _jacobians(self.fluid.grid, self.fluid.grid.nodes),
        )

    def lift(
        self, fluctuation: np.ndarray, system: Harmonic | None = None
    ) -> np.ndarray:
        """Extend the periodic part only. Affine motion acts on both meshes."""
        if (
            fluctuation.shape[-2:] != self.solid.nodes.shape
            or not np.isfinite(fluctuation).all()
        ):
            msg = "Expected finite solid nodal vectors"
            raise ValueError(msg)
        flat = np.moveaxis(fluctuation, -2, 0).reshape(len(self._copies), -1)
        if not np.allclose(flat, flat[self._copies], atol=1.0e-11, rtol=0.0):
            msg = "Nonperiodic fluctuation"
            raise ValueError(msg)
        extended = self.fluid.extend(self.trace @ flat, system)
        return np.moveaxis(
            extended.reshape(len(extended), *fluctuation.shape[:-2], SPACE), 0, -2
        )

    def closure(
        self, solid_nodes: np.ndarray, fluid_nodes: np.ndarray, volume: float
    ) -> float:
        """Relative change in solid plus pore volume error from the unloaded pair."""
        delta = 0.0
        grids = (self.solid, self.fluid.grid)
        for grid, nodes, old in zip(
            grids, (solid_nodes, fluid_nodes), self.reference, strict=True
        ):
            new = _jacobians(grid, nodes)
            if not np.all(np.isfinite(new) & (old * new > 0)):
                msg = "Inverted or collapsed mesh"
                raise ValueError(msg)
            delta += np.abs(new).sum() / volume - np.abs(old).sum()
        return float(delta / 6)
