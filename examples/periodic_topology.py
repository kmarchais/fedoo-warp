"""Periodic level sets for compression with a sampled wall constraint."""

import argparse
import logging
from collections.abc import Callable
from itertools import combinations, product
from pathlib import Path
from typing import Any

import fedoo as fd
import meshers
import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
    minimum_filter1d,
)
from scipy.sparse import csr_matrix

from examples.graded_gyroid import surface
from examples.level_set import FACES, Sheet, boundary
from examples.nonlinear_adjoint import edges, scatter
from examples.resident_shape import PARAMETERS, response
from examples.spline_mesh import PeriodicSpline

LOGGER = logging.getLogger(__name__)
AXES = (0, 1, 2)
SIZE = 16
MIN_SAMPLES = 4
# The native field type is supplied by the optional Meshers build at runtime.
SplineFactory = Callable[[np.ndarray], Any]


def initial() -> np.ndarray:
    """Initialize a periodic sheet. Subsequent fields need no gyroid parameters."""
    x, y, z = np.indices((SIZE,) * 3) / SIZE
    raw = surface(x, y, z) * (0.8 - 0.4 * z)
    values = raw**2
    return values - np.quantile(values, 0.39)


def sample(field: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Evaluate periodic cubic B-spline coefficients at unit-cell coordinates."""
    return map_coordinates(
        field, points.T * len(field), order=3, mode="grid-wrap", prefilter=False
    )


def transfer(points: np.ndarray, size: int) -> csr_matrix:
    """Map controls to surface values. Transpose scatters the shape derivatives."""
    grid = points * size
    base = np.floor(grid).astype(np.int64)
    t = grid - base
    factors = (
        np.stack(
            (
                (1 - t) ** 3,
                4 - 6 * t * t + 3 * t**3,
                1 + 3 * t + 3 * t * t - 3 * t**3,
                t**3,
            ),
            axis=2,
        )
        / 6
    )
    offsets = np.array(list(product(range(4), repeat=3)))
    weights = np.prod([factors[:, i, offsets[:, i]] for i in AXES], axis=0)
    indices = np.ravel_multi_index(
        (base[:, None, :] + offsets - 1).transpose(2, 0, 1), (size,) * 3, mode="wrap"
    )
    return csr_matrix(
        (weights.ravel(), indices.ravel(), np.arange(len(points) + 1) * len(offsets)),
        shape=(len(points), size**3),
    )


def mesh_field(
    field: np.ndarray,
    n: int,
    *,
    expected_components: int | None = 1,
    spline_factory: SplineFactory | None = None,
) -> Sheet:
    """Generate a fresh conforming cell with paired boundary meshes."""
    # Meshers 0.4.1 uses the equivalent Warp CPU callbacks.
    native = spline_factory
    if native is None:
        native = getattr(meshers, "PeriodicSplineField", None)
    if native is None:
        spline = PeriodicSpline(field)
        gradient = spline.gradient
    else:
        spline = native(field)
        gradient = None
    grid = meshers.generate(
        spline,
        gradient=gradient,
        bounds=(0, 1, 0, 1, 0, 1),
        cells=(n, n, n),
        compile_expression=False,
        periodic=(True, True, True),
        expected_components=expected_components,
        geometry_tolerance=0.02,
    )
    volume = abs(np.linalg.det(edges(grid.points, grid.tetrahedra))).sum() / 6
    return Sheet(field, fd.Mesh(grid.points, grid.tetrahedra, "tet4"), float(volume))


def raster(field: np.ndarray, n: int) -> np.ndarray:
    """Sample the solid on a periodic lattice without duplicating faces."""
    return map_coordinates(
        field,
        np.indices((n,) * 3) * (len(field) / n),
        order=3,
        mode="grid-wrap",
        prefilter=False,
    )


def phase_samples(field: np.ndarray, n: int) -> np.ndarray:
    """Evaluate the periodic cubic on a tensor grid for sign tests.

    Three one-dimensional interpolation passes replace one 64-point stencil
    per voxel. Recheck near-zero values in the original summation order so a
    rounding difference cannot open a passage or change the wall mask.
    """
    size = len(field)
    if field.shape != (size,) * 3 or field.dtype != np.float64 or size > n:
        return raster(field, n)
    coordinates = np.arange(n) * (size / n)
    weights = np.stack([
        map_coordinates(row, [coordinates], order=3, mode="grid-wrap", prefilter=False)
        for row in np.eye(size)
    ])
    values = field
    for _ in AXES:
        values = (values.reshape(-1, size) @ weights).reshape((*values.shape[:2], n))
        values = values.transpose(2, 0, 1)
    threshold = 256 * np.finfo(float).eps * np.max(np.abs(field))
    uncertain = np.nonzero(np.abs(values) <= threshold)
    if len(uncertain[0]):
        values[uncertain] = map_coordinates(
            field,
            coordinates[np.asarray(uncertain)],
            order=3,
            mode="grid-wrap",
            prefilter=False,
        )
    return values


def _ball_erosion(mask: np.ndarray, radius: float) -> np.ndarray:
    """Intersect all periodic voxel shifts inside a closed Euclidean ball."""
    pad = int(radius)
    extent = np.arange(-pad, pad + 1)
    squared = extent[:, None] ** 2 + extent[None, :] ** 2
    # A cross-section at (x, y) is a contiguous line of z offsets.
    # Pack after filtering z. The remaining shifts touch whole bytes only.
    result = np.packbits(np.ones_like(mask), axis=2)
    for dz in range(pad, -1, -1):
        inside = np.sqrt(squared + dz**2) <= radius
        rim = inside & (np.sqrt(squared + (dz + 1) ** 2) > radius)
        line = minimum_filter1d(mask, 2 * dz + 1, axis=2, mode="wrap")
        packed = np.pad(
            np.packbits(line, axis=2), ((pad, pad), (pad, pad), (0, 0)), mode="wrap"
        )
        for i, j in zip(*np.nonzero(rim), strict=True):
            result &= packed[i : i + mask.shape[0], j : j + mask.shape[1]]
    return np.unpackbits(result, count=mask.shape[2], axis=2).astype(bool)


def wall_fits(mask: np.ndarray, diameter: float) -> bool:
    """Test the one-voxel allowance without computing all distances."""
    radius = diameter * len(mask) / 2
    core = _ball_erosion(mask, radius)
    return bool(core.any() and not np.any(mask & _ball_erosion(~core, radius + 1)))


def wall(mask: np.ndarray, diameter: float) -> float:
    """Return maximum uncovered radial depth in voxels after periodic opening."""
    radius = diameter * len(mask) / 2
    pad = int(np.ceil(radius)) + 2

    def distance(values: np.ndarray) -> np.ndarray:
        return distance_transform_edt(np.pad(values, pad, mode="wrap"))[
            pad:-pad, pad:-pad, pad:-pad
        ]

    core = distance(mask) > radius
    if not core.any():
        return float("inf")
    return max(0.0, float(distance(~core)[mask].max() - radius))


def euler(mask: np.ndarray) -> int:
    """Count vertices minus edges plus faces minus cubes on the periodic lattice."""

    def extend(values: np.ndarray, axis: int) -> np.ndarray:
        return values | np.roll(values, 1, axis)

    faces = [extend(mask, i) for i in AXES]
    lines = [extend(faces[i], (i + 1) % 3) for i in AXES]
    return int(
        extend(lines[0], 2).sum()
        - sum(line.sum() for line in lines)
        + sum(face.sum() for face in faces)
        - mask.sum()
    )


def surface_velocity(field: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map level changes to normal motion with the box planes held fixed."""
    normal = PeriodicSpline(field).gradient(*points.T)
    # Fold all boundary copies into the same periodic degrees of freedom.
    normal[np.isclose(points, 0.0) | np.isclose(points, 1.0)] = 0.0
    return -normal / np.maximum(np.sum(normal**2, axis=1, keepdims=True), 1.0e-12)


def control_gradients(
    sheet: Sheet, gradients: np.ndarray, *, spline_gradients: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Pull nodal derivatives and the volume constraint back to spline controls."""
    nodes = sheet.mesh.nodes
    cells = np.asarray(sheet.mesh.elements)
    shape = edges(nodes, cells)
    cofactor = (abs(np.linalg.det(shape)) / 6)[:, None, None] * np.linalg.inv(
        shape
    ).transpose(0, 2, 1)
    volume = scatter(cofactor, cells, len(nodes)).reshape(-1, 3)
    skin = boundary(nodes, cells)
    points = nodes[skin]
    velocity = surface_velocity(sheet.design, points)
    matrix = transfer(points, len(sheet.design))

    def project(values: np.ndarray) -> np.ndarray:
        return (matrix.T @ np.sum(velocity * values[skin], axis=1)).reshape(
            sheet.design.shape
        )

    loads = np.stack([project(gradient) for gradient in gradients])
    if spline_gradients is not None:
        loads = np.concatenate((loads, spline_gradients))
    return loads, project(volume)


def project_gradients(
    sheet: Sheet, gradients: np.ndarray, *, spline_gradients: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return spline gradients and their smoothed constant-volume directions."""
    loads, constraint = control_gradients(
        sheet, gradients, spline_gradients=spline_gradients
    )
    smooth = gaussian_filter(constraint, 0.65, mode="wrap")
    multiplier = np.sum(loads * smooth, axis=(1, 2, 3), keepdims=True) / np.sum(
        constraint * smooth
    )
    return loads, gaussian_filter(
        loads, (0, 0.65, 0.65, 0.65), mode="wrap"
    ) - smooth * multiplier


def direction(sheet: Sheet, gradient: np.ndarray) -> np.ndarray:
    """Project the reaction gradient onto constant volume in coefficient space."""
    _, steps = project_gradients(sheet, gradient[None])
    step = steps[0]
    scale = np.max(abs(step))
    if not np.isfinite(scale) or scale <= 0:
        msg = "No feasible topology update"
        raise ValueError(msg)
    return step / scale


def swept_volume(sheet: Sheet, faces: np.ndarray, field: np.ndarray) -> float | None:
    """Predict volume on the last periodic wall, never on a deformed solid.

    Follow the same spline residual at each vertex to preserve the mesher's
    curvature correction. Periodic copies can cross a cut together.
    """
    ids, inverse = np.unique(faces.ravel(), return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    start = sheet.mesh.nodes[ids]
    source = PeriodicSpline(sheet.design)
    residual = source(*start.T)
    target = PeriodicSpline(field)
    end = start.copy()
    for _ in range(3):
        gradient = target.gradient(*end.T)
        norm2 = np.sum(gradient**2, axis=1)
        if not np.all(norm2 > 0):
            return None
        end -= gradient * ((target(*end.T) - residual) / norm2)[:, None]
    if not np.allclose(target(*end.T), residual, rtol=0, atol=1e-7):
        return None

    def area(points: np.ndarray) -> np.ndarray:
        a, b, c = points[triangles].transpose(1, 0, 2)
        return np.cross(b - a, c - a) / 2

    # TetGrid supplies unoriented faces. The solid has negative field values.
    initial_area = area(start)
    orientation = np.sign(
        np.sum(initial_area * source.gradient(*start.T)[triangles].mean(axis=1), axis=1)
    )
    final_area = area(end)
    if np.any(orientation == 0) or np.any(
        np.sum(initial_area * final_area, axis=1) <= 0
    ):
        return None
    # Along a straight vertex path the oriented area is quadratic in time.
    mean_area = (initial_area + 4 * area((start + end) / 2) + final_area) / 6
    motion = (end - start)[triangles].mean(axis=1)
    return sheet.volume + float(np.sum(orientation[:, None] * motion * mean_area))


def fit(
    field: np.ndarray,
    n: int,
    budget: float,
    diameter: float,
    *,
    spline_factory: SplineFactory | None = None,
) -> Sheet | None:
    """Fit the threshold and reject thickness violations before the solve."""

    def build(shifted: np.ndarray) -> Sheet:
        return mesh_field(shifted, n, spline_factory=spline_factory)

    return fit_volume(field, budget, diameter, build)


def fit_volume(
    field: np.ndarray,
    budget: float,
    diameter: float,
    build: Callable[[np.ndarray], Sheet],
    anchor: tuple[Sheet, np.ndarray] | None = None,
) -> Sheet | None:
    """Use a wall prediction only if a fresh mesh confirms the fitted volume."""
    if not 0 < diameter < 1 or diameter * 96 < MIN_SAMPLES:
        msg = "Wall diameter must span at least four samples and be less than one cell"
        raise ValueError(msg)
    samples = raster(field, 96)
    offset = float(np.quantile(samples, budget))
    window = 0.01
    slope = np.mean(abs(samples - offset) < window) / (2 * window)
    if not slope > 0:
        return None

    def attempt(level: float) -> Sheet | None:
        if not wall_fits(samples < level, diameter):
            return None
        try:
            return build(field - level)
        except meshers.MeshingError as error_info:
            LOGGER.info("Rejected mesh %s", error_info)
            return None

    predicted = None if anchor is None else swept_volume(*anchor, field - offset)
    if predicted is not None and not 0 <= budget - predicted < budget * 1.0e-3:
        fitted = attempt(offset - (predicted - budget + budget * 0.0003) / slope)
        if fitted is not None and 0 <= budget - fitted.volume < budget * 1.0e-3:
            return fitted
    return _refine(attempt, budget, offset, float(slope))


def _refine(
    attempt: Callable[[float], Sheet | None], budget: float, offset: float, slope: float
) -> Sheet | None:
    # A failed prediction cannot consume any of the original fit attempts.
    best = None
    last_offset, last_error = offset, 0.0
    for _ in range(5):
        trial = attempt(offset)
        if trial is None:
            return best
        error = trial.volume - budget
        if error <= 0:
            if best is None or trial.volume > best.volume:
                best = trial
            if abs(error) < budget * 1.0e-3:
                break
        # A flat wall can place an entire grid plane in the sampling window.
        # Use the measured change in solid volume once two meshes are available.
        if (error - last_error) * (offset - last_offset) > 0:
            slope = (error - last_error) / (offset - last_offset)
        last_offset, last_error = offset, error
        offset -= (error + budget * 0.0003) / slope
    return best


def seed(field: np.ndarray) -> np.ndarray:
    """Propose a new axial load path through a pore at a fixed location."""
    x, y, _ = np.indices(field.shape) / len(field)
    distance = (x - 0.125 - np.round(x - 0.125)) ** 2 + (
        y - 0.125 - np.round(y - 0.125)
    ) ** 2
    return np.minimum(field, 30 * (distance - 0.105**2))


def report(sheet: Sheet, force: float) -> None:
    """Log measured quantities on the current cell."""
    mask = raster(sheet.design, 96) < 0
    LOGGER.info(
        "%d Tet4, %.8g N, volume %.8g, Euler %d",
        len(np.asarray(sheet.mesh.elements)),
        force,
        sheet.volume,
        euler(mask),
    )


def optimize(
    n: int,
    iterations: int,
    law: str,
    diameter: float,
    *,
    history: list[tuple[Sheet, float]] | None = None,
) -> Sheet:
    """Try a topology seed, then use local ascent with independent trial solves.

    Optional history keeps the original mesh and each accepted remesh with
    its final reaction. Node numbers do not correspond across designs.
    """
    current = fit(initial(), n, 0.39, diameter)
    if current is None:
        msg = "Starting sheet violates the sampled wall or volume constraint"
        raise ValueError(msg)
    value, gradient = response(current.mesh, law)
    budget = current.volume
    report(current, value)
    if history is not None:
        history.append((current, value))
    for index in range(iterations + 1):
        field = current.design
        step = (
            seed(field) - field if index == 0 else 0.18 * direction(current, gradient)
        )
        for power in range(1 if index == 0 else 4):
            candidate = fit(field + step * 0.5**power, n, budget, diameter)
            if candidate is None:
                continue
            force, change = response(candidate.mesh, law)
            report(candidate, force)
            if force > value:
                current, value, gradient = candidate, force, change
                if history is not None:
                    history.append((current, value))
                break
        else:
            if index:
                break
    return current


def entity_keys(entities: np.ndarray) -> np.ndarray:
    """Encode unoriented vertex tuples in lexicographic order, without collisions."""
    size = int(entities.max(initial=0)) + 1
    width = entities.shape[1]
    if size**width > np.iinfo(np.intp).max:
        ordered = np.sort(entities, axis=1)
        return np.unique(ordered, axis=0, return_inverse=True)[1].ravel()
    # A sorting network avoids launching a sort for every edge or triangle.
    first, second, *rest = entities.astype(np.intp, copy=False).T
    low, high = np.minimum(first, second), np.maximum(first, second)
    if not rest:
        return low * size + high
    (third,) = rest
    middle = np.maximum(low, np.minimum(high, third))
    return (np.minimum(low, third) * size + middle) * size + np.maximum(high, third)


class PeriodicCell:
    """Fold a single mesh once for wall connectivity and Euler checks."""

    def __init__(self, mesh: fd.Mesh) -> None:
        if mesh.elm_type != "tet4":
            msg = "Expected periodic tetrahedra"
            raise ValueError(msg)
        self.mesh = mesh
        high = np.isclose(mesh.nodes, 1.0, atol=1.0e-10, rtol=0.0)
        self.copies = high.astype(int)
        nodes = np.where(high, 0.0, mesh.nodes).round(9)
        order = np.lexsort(nodes.T[::-1])
        ordered = nodes[order]
        first = np.empty(len(order), dtype=bool)
        first[:1] = True
        first[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
        self.vertices = int(first.sum())
        self.labels = np.empty(len(order), dtype=np.intp)
        self.labels[order] = np.cumsum(first) - 1
        self._face_count: int | None = None

    def skin(self) -> tuple[np.ndarray, np.ndarray]:
        """Cancel interior and paired faces and count the distinct triangles."""
        faces = np.asarray(self.mesh.elements)[:, FACES].reshape(-1, 3)
        folded = self.labels[faces]
        keys = entity_keys(folded)
        order = np.argsort(keys)
        ordered = keys[order]
        shared = ordered[1:] == ordered[:-1]
        self._face_count = len(keys) - int(shared.sum())
        internal = np.zeros(len(keys), dtype=bool)
        internal[:-1] |= shared
        internal[1:] |= shared
        boundary = order[~internal]
        return folded[boundary], self.copies[faces[boundary]]

    def euler(self) -> int:
        """Check matched seams and count vertices, edges, faces and cells."""
        nodes = self.mesh.nodes
        for axis in AXES:
            low = nodes[np.isclose(nodes[:, axis], 0.0, atol=1.0e-10, rtol=0.0)]
            high = nodes[np.isclose(nodes[:, axis], 1.0, atol=1.0e-10, rtol=0.0)]

            def keys(face: np.ndarray, axis: int = axis) -> np.ndarray:
                return np.unique(np.delete(face, axis, axis=1).round(9), axis=0)

            if not np.array_equal(keys(low), keys(high)):
                msg = f"Unmatched periodic nodes on axis {axis}"
                raise ValueError(msg)
        cells = self.labels[np.asarray(self.mesh.elements)]

        def count(size: int) -> int:
            entities = cells[:, list(combinations(range(4), size))].reshape(-1, size)
            keys = entity_keys(entities)
            keys.sort()
            return int(keys.size > 0) + int(np.count_nonzero(keys[1:] != keys[:-1]))

        if self._face_count is None:
            self._face_count = count(3)
        return self.vertices - count(2) + self._face_count - len(cells)


def mesh_euler(mesh: fd.Mesh) -> int:
    """Compute the Euler characteristic of one periodic tetrahedral mesh."""
    return PeriodicCell(mesh).euler()


def verify(field: np.ndarray, n: int, law: str, diameter: float) -> None:
    """Check the transferred field on a finer mesh and a second wall lattice."""
    budget = 0.39
    for design in (initial(), field):
        sheet = fit(design, n, budget, diameter)
        if sheet is None:
            msg = "No feasible verification mesh"
            raise ValueError(msg)
        budget = sheet.volume
        mask = raster(sheet.design, 128) < 0
        gap = wall(mask, diameter)
        if gap > 1.0:
            msg = f"Uncovered depth {gap} exceeds one verification voxel"
            raise ValueError(msg)
        LOGGER.info(
            "Mesh Euler %d, raster Euler %d, wall gap %.6g voxels",
            mesh_euler(sheet.mesh),
            euler(mask),
            gap,
        )
        report(sheet, response(sheet.mesh, law, gradient=False)[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--law", choices=tuple(PARAMETERS), default="EPICP")
    parser.add_argument("--diameter", type=float, default=0.06)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-cells", type=int)
    args = parser.parse_args()
    fd.ModelingSpace("3D")
    result = optimize(args.cells, args.iterations, args.law, args.diameter)
    if args.output is not None:
        np.save(args.output, result.design)
    if args.verify_cells is not None:
        verify(result.design, args.verify_cells, args.law, args.diameter)
