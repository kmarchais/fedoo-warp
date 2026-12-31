"""Analytic and geometric checks for the moving pore solver."""

from itertools import permutations

import numpy as np
import pytest
import warp as wp

from examples import loaded_design
from examples.pore_assembly import WarpPores
from examples.pore_fem import Pores, TetGrid
from examples.pore_gpu import RepeatedPores, WarpMinres
from examples.pore_gradient import hydraulic_gradient, motion_gradient
from examples.pore_motion import Motion, closest, projection
from videos.gallery.flow import Velocity


def slit(n: int) -> TetGrid:
    shape = (n + 1, n // 2 + 1, n + 1)
    nodes = np.indices(shape).reshape(3, -1).T / n + [0.0, 0.25, 0.0]
    base = np.indices((n, n // 2, n)).reshape(3, -1)
    corners = np.ravel_multi_index(tuple(base), shape)
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    cells = np.vstack([
        corners[:, None] + np.cumsum([0, *order]) for order in permutations(strides)
    ])
    return TetGrid(nodes, cells)


def test_moved_pores_keep_groups_even_when_labels_change() -> None:
    grid = slit(4)
    anchor = RepeatedPores(grid)
    nodes = grid.nodes.copy()
    nodes[:, 0] += 0.01 * np.sin(np.pi * nodes[:, 0]) * nodes[:, 2] * (1 - nodes[:, 2])
    moved = anchor.moved(nodes)
    assert moved is not None
    assert moved.grid.nodes is nodes
    assert anchor.grid is grid
    assert moved.slots is anchor.slots
    rebuilt = RepeatedPores(TetGrid(nodes, grid.cells))
    assert not np.array_equal(rebuilt.ids, moved.ids)
    np.testing.assert_allclose(
        moved.permeability(nodes, 1), rebuilt.permeability(nodes, 1), atol=1e-12
    )
    # Exchange two copies on the same cut. Node and group counts still match.
    nodes = nodes.copy()
    nodes[[0, 1]] = nodes[[1, 0]]
    assert anchor.moved(nodes) is None
    assert anchor.moved(nodes[:-1]) is None
    nodes[0, 1] += 0.01
    assert anchor.moved(nodes) is None


def test_poiseuille_and_compression() -> None:
    errors = []
    for n in (4, 8):
        grid = slit(n)
        fluid = Pores(grid)
        k = fluid.permeability(grid.nodes, 1.0)
        assert fluid.networks == 1
        exact = 0.5**3 / 12
        np.testing.assert_allclose(k, np.diag([k[0, 0], 0, k[0, 0]]), atol=1.0e-11)
        errors.append(abs(k[0, 0] - exact))
        compressed = fluid.permeability(grid.nodes * [1.0, 0.994, 1.0], 0.994)
        np.testing.assert_allclose(compressed[0, 0] / k[0, 0], 0.994**2, rtol=0.001)
        scaled = fluid.permeability(0.994 * grid.nodes, 0.994**3)
        np.testing.assert_allclose(scaled, k * 0.994**2, atol=1.0e-12)
    assert errors[1] < errors[0] / 3


def test_streamline_velocity_in_a_slit() -> None:
    grid = slit(8)
    fluid = Pores(grid)
    tensor, fields = fluid.response(grid.nodes, 1.0)
    field = Velocity(fluid, grid.nodes, fields)
    np.testing.assert_allclose(field.flux, tensor[:, 2], atol=1e-12)
    # The centreline is a mesh node, where only the linear velocity contributes.
    points = np.array([[0.5, 0.5, 0.5], [0.5, 0.25, 0.5], [0.5, 0.12, 0.5]])
    velocity = field.sample(points)
    np.testing.assert_allclose(velocity[1:], 0, atol=1e-12)
    np.testing.assert_allclose(velocity[0, 2], 0.5**2 / 8, rtol=0.01)
    # Mean of the MINI bubble over a tet is 1/840, its centroid value is 1/256.
    centroids = grid.nodes[grid.cells].mean(axis=1)
    expected = field.linear.mean(axis=1) + field.bubble / 256
    np.testing.assert_allclose(field.sample(centroids), expected, atol=1e-12)


def test_replay_validates_fields_and_keeps_first_minimum() -> None:
    grid = slit(4)
    fluid = Pores(grid)
    tensor, fields = fluid.response(grid.nodes, 1.0)
    verified, _ = fluid.response(grid.nodes, 1.0, replay=fields)
    np.testing.assert_array_equal(verified, tensor)
    with pytest.raises(ValueError, match="Stokes fields"):
        fluid.response(grid.nodes, 1.0, replay=fields[:-1])
    with pytest.raises(RuntimeError, match="Stokes residual"):
        fluid.response(grid.nodes * [1.0, 0.99, 1.0], 0.99, replay=fields)

    minima = np.full(3, np.inf)
    selected = [fields] * 3
    before = fields.copy()
    loaded_design._keep_minima(minima, selected, np.diag([1, 2, 3]), fields)
    fields.fill(0)
    loaded_design._keep_minima(minima, selected, np.diag([2, 2, 1]), fields)
    assert selected[0] is selected[1]
    np.testing.assert_array_equal(selected[1], before)
    np.testing.assert_array_equal(selected[2], fields)


def test_wall_transfer_across_seams() -> None:
    grid = slit(4)
    motion = Motion(grid, Pores(grid))
    physical_wall = np.unique(grid.interface())
    np.testing.assert_array_equal(motion.skin, physical_wall)
    np.testing.assert_array_equal(motion.fluid.skin, physical_wall)
    periodic = np.tile([0.3, -1.2, 0.2], (2, len(grid.nodes), 1))
    periodic[1, :, 1] = grid.nodes[:, 1]
    np.testing.assert_allclose(motion.lift(periodic), periodic, atol=1.0e-13)
    periodic[0, 0, 0] += 1.0
    with pytest.raises(ValueError, match="Nonperiodic"):
        motion.lift(periodic)
    with pytest.raises(ValueError, match="inverted"):
        motion.fluid.elements(-grid.nodes)
    moved = grid.nodes * [1.0, 0.9, 1.0]
    np.testing.assert_allclose(motion.closure(grid.nodes, moved, 1.0), -0.05)
    with pytest.raises(ValueError, match="Inverted"):
        motion.closure(grid.nodes, -moved, 0.9)


def test_closest_point_face_edge_vertex() -> None:
    tri = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]])
    samples = np.array([[0.25, 0.25, 1.0], [0.5, -1.0, 0.0], [-1.0, 0.0, 0.0]])
    weights, gap = closest(tri - samples[:, None, :])
    np.testing.assert_allclose(weights, [[0.5, 0.25, 0.25], [0.5, 0.5, 0], [1, 0, 0]])
    np.testing.assert_allclose(gap, 1.0)


def test_periodic_projection_matches_all_faces() -> None:
    grid = slit(4)
    # Distort the wall so the nearest centroid need not own the closest point.
    grid.nodes[:, 1] += 0.08 * np.sin(2 * np.pi * grid.nodes[:, 0])
    targets = np.random.default_rng(42).random((64, 3))
    triangles = grid.nodes[grid.interface()]
    centers = triangles.mean(axis=1)
    projection_matrix, gap = projection(grid, targets)
    delta = projection_matrix @ grid.nodes - targets
    expected = []
    for point in targets:
        offsets = triangles - point - np.rint(centers - point)[:, None]
        expected.append(closest(offsets)[1].min())
    np.testing.assert_allclose(
        np.linalg.norm(delta - np.rint(delta), axis=1), expected, atol=1.0e-14
    )
    np.testing.assert_allclose(gap, max(expected), atol=1.0e-14)


def test_stokes_shape_gradient_on_deformed_slit() -> None:
    grid = slit(6)
    fluid = Pores(grid)
    nodes = grid.nodes.copy()
    nodes[:, 1] += 0.03 * np.cos(2 * np.pi * nodes[:, 0])
    _, x = fluid.response(nodes, 1)
    grad = hydraulic_gradient(fluid, nodes, 1, x, 0)
    direction = np.zeros_like(nodes)
    direction[:, 1] = (nodes[:, 1] - 0.5) * np.sin(2 * np.pi * nodes[:, 2]) + nodes[
        :, 1
    ]
    eps = 1.0e-5

    def objective(t: float) -> float:
        return float(fluid.permeability(nodes + t * direction, 1)[0, 0])

    numeric = (objective(eps) - objective(-eps)) / (2 * eps)
    np.testing.assert_allclose(np.sum(direction * grad), numeric, rtol=1.0e-7)


def test_motion_pullback_with_independent_walls() -> None:
    solid = slit(4)
    mesh = slit(6)
    interior = (mesh.nodes != 0) & (mesh.nodes != 1)
    mesh.nodes[interior] += 0.009
    motion = Motion(solid, Pores(mesh))
    u = np.sin(2 * np.pi * solid.nodes)
    system = motion.fluid.harmonic()
    lifted = motion.lift(u, system)
    seed = np.random.default_rng(42).normal(size=lifted.shape)
    back = motion_gradient(motion, u, lifted, np.ones(3), seed, system=system)
    np.testing.assert_allclose(motion.lift(2 * u, system), 2 * lifted, atol=1.0e-14)
    ds = np.sin(2 * np.pi * solid.nodes)
    df = np.sin(4 * np.pi * mesh.nodes)
    du = np.cos(2 * np.pi * solid.nodes)

    def value(t: float) -> float:
        g = TetGrid(mesh.nodes + t * df, mesh.cells)
        other = Motion(TetGrid(solid.nodes + t * ds, solid.cells), Pores(g))
        return float(np.sum(seed * (g.nodes + other.lift(u + t * du))))

    predicted = (
        np.sum(ds * back.solid) + np.sum(df * back.pore) + np.sum(du * back.fluctuation)
    )
    eps = 1.0e-6
    np.testing.assert_allclose(
        predicted, (value(eps) - value(-eps)) / (2 * eps), rtol=1.0e-6
    )


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_gpu_slit_converges_to_poiseuille_under_compression() -> None:
    """The current cell volume makes the retention equal to the squared gap ratio."""
    height = 0.5
    scale = 1 - 0.006
    exact = height**3 / 12
    errors = []
    retention_errors = []
    for n in (4, 8, 16, 32):
        grid = slit(n)
        fluid = WarpPores(grid)
        solve = WarpMinres()
        unloaded = fluid.permeability(grid.nodes, 1, solve)
        loaded = fluid.permeability(grid.nodes * [1, scale, 1], scale, solve)
        errors.append(abs(unloaded[0, 0] / exact - 1))
        retention_errors.append(abs(loaded[0, 0] / unloaded[0, 0] - scale**2))
    # For this uniform family, halving the mesh size quarters the error.
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4, rtol=1e-8)
    assert errors[-1] < 0.004
    assert np.all(np.diff(retention_errors) < 0)
    assert retention_errors[-1] < 2e-6


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_three_direction_minres() -> None:
    grid = slit(6)
    reference = Pores(grid).permeability(grid.nodes, 1)
    solver = WarpMinres()
    result = RepeatedPores(grid).permeability(grid.nodes, 1, solver)
    np.testing.assert_allclose(result, reference, atol=1.0e-11, rtol=1.0e-8)
    with pytest.raises(RuntimeError, match="MINRES"):
        RepeatedPores(grid).permeability(grid.nodes, 1, WarpMinres(maxiter=1))


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_condensed_assembly_and_motion() -> None:
    grid = slit(6)
    reference = Pores(grid)
    cuda = WarpPores(grid)
    for amplitude in (0.0, 0.02, -0.01):
        nodes = grid.nodes.copy()
        nodes[:, 1] += amplitude * np.sin(2 * np.pi * nodes[:, 0])
        a, b, weight = reference.assemble_at(nodes)
        moved = cuda.moved(nodes)
        assert moved is not None
        assert moved.pattern is cuda.pattern
        matrix, loads, bubble = moved.assemble_at(nodes)
        np.testing.assert_allclose(matrix.toarray(), a.toarray(), atol=1.0e-14)
        np.testing.assert_allclose(loads, b, atol=1.0e-16)
        np.testing.assert_allclose(bubble, weight, rtol=1.0e-13)
        expected, fields = reference.response(nodes, 1)
        result, solution = moved.response(nodes, 1, WarpMinres())
        np.testing.assert_allclose(result, expected, atol=1.0e-11, rtol=1.0e-8)
        for axis in range(3):
            np.testing.assert_allclose(
                hydraulic_gradient(moved, nodes, 1, solution, axis),
                hydraulic_gradient(reference, nodes, 1, fields, axis),
                atol=1.0e-10,
            )
    with pytest.raises(ValueError, match="inverted"):
        hydraulic_gradient(cuda, -grid.nodes, 1, solution, 0)
    with pytest.raises(ValueError, match="inverted"):
        cuda.assemble_at(-grid.nodes)
    with pytest.raises(ValueError, match="position"):
        cuda.assemble_at(grid.nodes[:-1])


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_motion_energy_matches_cpu_coordinate_derivative() -> None:
    grid = slit(6)
    solid = slit(4)
    nodes = solid.nodes
    displacement = np.cos(2 * np.pi * nodes[:, [1, 2, 0]])
    seed = np.random.default_rng(42).normal(size=grid.nodes.shape)
    scale = np.array([1.0, 0.994, 1.0])

    def pullback(fluid: Pores) -> np.ndarray:
        motion = Motion(solid, fluid)
        lifted = motion.lift(displacement)
        return motion_gradient(motion, displacement, lifted, scale, seed).pore

    np.testing.assert_allclose(
        pullback(WarpPores(grid)), pullback(Pores(grid)), rtol=1.0e-11, atol=1.0e-12
    )
