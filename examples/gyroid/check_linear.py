"""Check periodic stiffness and permeability with scikit-fem."""

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy.sparse import block_diag, bmat, csc_matrix, csr_matrix, eye, kron, triu
from scipy.sparse.linalg import splu
from skfem import (
    Basis,
    BilinearForm,
    ElementTetMini,
    ElementTetP1,
    ElementTetP2,
    ElementVector,
    MeshTet,
    asm,
)
from skfem.models.elasticity import lame_parameters, linear_elasticity
from skfem.models.poisson import laplace, unit_load

from examples.gyroid.comparison import FACE_TOL, compare, masters

try:
    from pypardiso import PyPardisoSolver
except ImportError:
    PyPardisoSolver = None

LOGGER = logging.getLogger(__name__)
DIM = 3


def periodic(nodes: np.ndarray) -> csr_matrix:
    """Map unique periodic unknowns to vertices in the original mesh."""
    _, labels = np.unique(masters(nodes), return_inverse=True)
    return csr_matrix((np.ones(len(nodes)), (np.arange(len(nodes)), labels)))


def direct(operator: csc_matrix, force: np.ndarray, *, elastic: bool) -> np.ndarray:
    """Use PARDISO or SuperLU and check every right-hand side for equilibrium."""
    if PyPardisoSolver is None:
        solution = splu(operator, permc_spec="MMD_AT_PLUS_A").solve(force)
    else:
        solver = PyPardisoSolver(mtype=2 if elastic else 11)
        matrix = triu(operator, format="csr") if elastic else operator.tocsr()
        try:
            solution = solver.solve(matrix, force)
        finally:
            solver.free_memory(everything=True)
    residual = operator @ solution - force
    np.testing.assert_array_less(
        np.linalg.norm(residual, axis=0), 1e-8 * np.linalg.norm(force, axis=0)
    )
    return solution


def stiffness(
    nodes: np.ndarray, cells: np.ndarray, *, quadratic: bool = False
) -> np.ndarray:
    """Compute six unit-strain energies with one fixed translation."""
    mesh = MeshTet(nodes.T.copy(), cells.T.copy())
    element = ElementTetP2() if quadratic else ElementTetP1()
    basis = Basis(mesh, ElementVector(element), intorder=2 if quadratic else 1)
    points = basis.doflocs[:, ::DIM].T
    operator = asm(linear_elasticity(*lame_parameters(70000.0, 0.3)), basis)
    projection = kron(periodic(points)[:, 1:], eye(DIM), format="csr")
    # Simple shears have unit engineering shear and a free rigid rotation.
    modes = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    affine = np.zeros((len(points), DIM, len(modes)))
    for index, (component, direction) in enumerate(modes):
        affine[:, component, index] = points[:, direction]
    displacement = affine.reshape(-1, len(modes))
    reduced = (projection.T @ operator @ projection).tocsc()
    force = projection.T @ (operator @ displacement)
    solution = direct(reduced, -force, elastic=True)
    displacement += projection @ solution
    return displacement.T @ (operator @ displacement)


def pore_spaces(nodes: np.ndarray, cells: np.ndarray) -> tuple[csr_matrix, csr_matrix]:
    """Leave no-slip walls fixed. Pin one pressure in a connected pore."""
    mesh = MeshTet(nodes.T.copy(), cells.T.copy())
    exterior = mesh.facets[:, mesh.boundary_facets()].T
    # A periodic cut lies entirely on one of the six faces of the unit cube.
    triangles = nodes[exterior]
    cut = np.any(
        np.all(abs(triangles) < FACE_TOL, axis=1)
        | np.all(abs(triangles - 1) < FACE_TOL, axis=1),
        axis=1,
    )
    wall = np.unique(exterior[~cut])
    repeat = periodic(nodes)
    free = repeat[wall].getnnz(axis=0) == 0
    # Each velocity component has an independent interior DOF per tetrahedron.
    velocity = block_diag((repeat[:, free], eye(len(cells))), format="csr")
    return csr_matrix(velocity), csr_matrix(repeat[:, 1:])


def permeability(
    nodes: np.ndarray,
    cells: np.ndarray,
    volume: float,
    spaces: tuple[csr_matrix, csr_matrix],
) -> np.ndarray:
    """Solve the uncondensed MINI saddle system for three unit pressure gradients."""
    velocity, pressure = spaces
    mesh = MeshTet(nodes.T.copy(), cells.T.copy())
    u = Basis(mesh, ElementTetMini(), intorder=6)
    p = Basis(mesh, ElementTetP1(), quadrature=u.quadrature)
    viscous = velocity.T @ asm(laplace, u) @ velocity
    load = velocity.T @ asm(unit_load, u)
    gradients = []
    for axis in range(DIM):
        coupling = BilinearForm(lambda trial, test, _, i=axis: trial.grad[i] * test)
        gradients.append(pressure.T @ asm(coupling, u, p) @ velocity)
    blocks = []
    forces = np.zeros((DIM * len(load) + pressure.shape[1], DIM))
    for axis, gradient in enumerate(gradients):
        row = [viscous if j == axis else None for j in range(DIM)]
        blocks.append([*row, gradient.T])
        forces[axis * len(load) : (axis + 1) * len(load), axis] = load
    system = bmat([*blocks, [*gradients, None]], format="csc")
    fields = direct(system, forces, elastic=False)
    return forces.T @ fields / volume


def flow_history(
    nodes: np.ndarray, cells: np.ndarray, deformed: np.ndarray, depths: np.ndarray
) -> np.ndarray:
    """Reuse only the reference boundary identifications across loaded states."""
    spaces = pore_spaces(nodes, cells)
    values = [permeability(nodes, cells, 1.0, spaces)]
    for axis, history in enumerate(deformed):
        for depth, points in zip(depths, history, strict=True):
            LOGGER.info("Compression axis %d at %.3f", axis, depth)
            values.append(permeability(points, cells, 1 - depth, spaces))
    return np.stack(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument(
        "--quadratic",
        action="store_true",
        help="Also solve with quadratic displacements",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("skfem").setLevel(logging.WARNING)
    LOGGER.info("Direct solver %s", "PARDISO" if PyPardisoSolver else "SuperLU")
    with np.load(args.case) as case:
        tensor = stiffness(case["solid_nodes"], case["solid_cells"])
        compare("Stiffness (MPa)", tensor, case["stiffness"])
        if args.quadratic:
            higher = stiffness(case["solid_nodes"], case["solid_cells"], quadratic=True)
            for name, matrix in (("Tet4", tensor), ("Tet10", higher)):
                LOGGER.info(
                    "%s   Ex Ey Ez Gxy Gxz Gyz (MPa) %s",
                    name,
                    1 / np.diag(np.linalg.inv(matrix)),
                )
        if "pore_nodes" not in case:
            raise SystemExit(0)
        flow = flow_history(
            case["pore_nodes"],
            case["pore_cells"],
            case["deformed"],
            case["compression"],
        )
        reference = np.vstack((
            case["unloaded"][None],
            case["loaded"].reshape(-1, DIM, DIM),
        ))
        compare("K/L²", flow, reference)
        diagonal = flow.diagonal(axis1=1, axis2=2)
        LOGGER.info(
            "Min loaded K/L² %.10g   worst retention %.8f%%",
            diagonal[1:].min(),
            100 * (diagonal[1:] / diagonal[0]).min(),
        )
