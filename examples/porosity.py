"""Check that the periodic pore space forms one network in the tiled material."""

from collections import defaultdict
from collections.abc import Iterable
from itertools import combinations
from math import gcd

import fedoo as fd
import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from examples.level_set import FACES, Sheet
from examples.periodic_topology import AXES, entity_keys, phase_samples

INCIDENT_FACES = 2


def spans_lattice(cycles: Iterable[tuple[int, ...]]) -> bool:
    """Check that the integer cycle translations generate all of Z³.

    A diagonal tunnel can wind along all axes. Even three independent
    translations can leave interleaved copies. The lattice index is the
    gcd of the absolute determinants of all triples of translations.
    """
    index = 0
    for a, b, c in combinations(cycles, 3):
        det = (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
        index = gcd(index, det)
        if index == 1:
            return True
    return False


def connected(count: int, seams: np.ndarray) -> bool:
    """Traverse connected patches using integer translations at the box seams."""
    if not count:
        return False
    links = defaultdict(list)
    for row in np.unique(seams, axis=0):
        a, b = row[:2]
        links[a].append((b, row[2:]))
        links[b].append((a, -row[2:]))
    visits = {0: np.zeros(3, dtype=int)}
    pending = [0]
    cycles = set()
    while pending:
        source = pending.pop()
        for target, shift in links[source]:
            copy = visits[source] + shift
            if target in visits:
                cycles.add(tuple(map(int, copy - visits[target])))
            else:
                visits[target] = copy
                pending.append(target)
    return len(visits) == count and spans_lattice(cycles)


def open_pores(void: np.ndarray) -> bool:
    """Require one face-connected pore phase across the repeated voxel grid."""
    patches, count = label(void)
    seams = []
    for axis in AXES:
        low, high = (patches.take(side, axis).ravel() for side in (0, -1))
        inside = (low > 0) & (high > 0)
        step = np.zeros((int(inside.sum()), 3), dtype=int)
        step[:, axis] = 1
        seams.append(np.column_stack((high[inside] - 1, low[inside] - 1, step)))
    return connected(count, np.vstack(seams))


def skin(mesh: fd.Mesh) -> tuple[np.ndarray, np.ndarray]:
    """Cancel internal and paired outer faces of a unit periodic Tet4 mesh."""
    if mesh.elm_type != "tet4":
        msg = "Expected periodic tetrahedra"
        raise ValueError(msg)
    copies = np.isclose(mesh.nodes, 1.0, atol=1.0e-10, rtol=0.0).astype(int)
    _, labels = np.unique((mesh.nodes - copies).round(9), axis=0, return_inverse=True)
    faces = np.asarray(mesh.elements)[:, FACES].reshape(-1, 3)
    folded = labels.reshape(-1)[faces]
    keys = entity_keys(folded)
    order = np.argsort(keys)
    ordered = keys[order]
    # Only singleton faces survive, so no stable ordering of ties is needed.
    shared = ordered[1:] == ordered[:-1]
    internal = np.zeros(len(keys), dtype=bool)
    internal[:-1] |= shared
    internal[1:] |= shared
    boundary = order[~internal]
    return folded[boundary], copies[faces[boundary]]


def neighbors(
    faces: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Pair the two triangles incident on each periodic edge and track translations."""
    pairs = [[0, 1], [1, 2], [2, 0]]
    keys = entity_keys(faces[:, pairs].reshape(-1, 2))
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if np.any(counts != INCIDENT_FACES):
        return None
    left, right = np.argsort(inverse.ravel()).reshape(-1, 2).T
    shifts = offsets[:, pairs].min(axis=2).reshape(-1, 3)
    return left // 3, right // 3, shifts[left] - shifts[right]


def open_surface(mesh: fd.Mesh) -> bool:
    """Trace the solid-void interface across matched edges on the actual mesh.

    A single closed manifold interface in the tiling rules out a separate
    void, since every void component must touch the interface. A common
    vertex alone never joins two patches.
    """
    faces, offsets = skin(mesh)
    adjacent = neighbors(faces, offsets)
    if adjacent is None:
        return False
    a, b, jumps = adjacent
    crossing = np.any(jumps, axis=1)
    inside = ~crossing
    graph = csr_matrix(
        (np.ones(int(inside.sum())), (a[inside], b[inside])), shape=(len(faces),) * 2
    )
    count, patches = connected_components(graph, directed=False)
    seams = np.column_stack((
        patches[a[crossing]],
        patches[b[crossing]],
        jumps[crossing],
    ))
    return connected(count, seams)


def connected_porosity(sheet: Sheet) -> bool:
    """Check connectivity on two spline lattices and the fitted solid surface."""
    return all(
        open_pores(phase_samples(sheet.design, n) > 0) for n in (96, 128)
    ) and open_surface(sheet.mesh)
