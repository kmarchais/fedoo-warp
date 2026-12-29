"""Optimize a periodic Tet4 cell under three independent compressive loads."""

import argparse
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fedoo as fd
import numpy as np
import warp as wp

from examples import design as rules
from examples.gyroid_shape import DEPTHS
from examples.level_set import Sheet
from examples.nonlinear_adjoint import BULK, SHEAR, Real
from examples.nucleation import DIAMETER, PROPERTIES, grid_for, screen
from examples.periodic_topology import AXES, SIZE, fit, initial, project_gradients
from fedoo_warp.periodic import (
    periodic_elastic_fields,
    periodic_mapping,
    periodic_rve_solve,
)

LOGGER = logging.getLogger(__name__)
WEIGHTS = np.array([0.2, 0.2, 0.6])
MAX_STEP = 0.14
TRANSVERSE = (0, 1)
WITH_SHEAR = (*TRANSVERSE, 3, 4, 5)


def labels_for(mesh: fd.Mesh) -> np.ndarray:
    """Map physical nodes to their periodic variables."""
    ids, _ = periodic_mapping(mesh)
    labels = np.full(mesh.n_nodes, -1, dtype=int)
    labels[mesh.elements] = ids
    if np.any(labels < 0):
        msg = "Unused solid node"
        raise ValueError(msg)
    return labels


def reduced_history(labels: np.ndarray, fluctuation: np.ndarray) -> np.ndarray:
    """Pack physical displacements in periodic order for the three adjoints."""
    if fluctuation.shape != (len(AXES), len(DEPTHS), len(labels), 3):
        msg = "Expected fluctuations per load, step, physical node and component"
        raise ValueError(msg)
    _, first = np.unique(labels, return_index=True)
    reduced = fluctuation[:, :, first, :]
    if not np.array_equal(reduced[:, :, labels, :], fluctuation):
        msg = "Fluctuations disagree across periodic copies"
        raise ValueError(msg)
    return reduced.transpose(0, 1, 3, 2)


def load_path(  # ruff: ignore[too-many-parameters] - Mirror the solver's keyword-only history and adjoint options.
    mesh: fd.Mesh,
    axis: int,
    *,
    sensitivity: bool = False,
    record: bool = False,
    seed: np.ndarray | None = None,
    replay: np.ndarray | None = None,
    predictor: np.ndarray | None = None,
) -> dict[str, Any]:
    """Start from virgin material and constrain both transverse macro strains."""
    history = np.zeros((len(DEPTHS), 3, 3))
    history[:, axis, axis] = -DEPTHS
    return periodic_rve_solve(
        mesh,
        "EPICP",
        PROPERTIES,
        np.zeros(mesh.n_elements, dtype=np.int32),
        history,
        multigrid=grid_for(mesh),
        axial_sensitivity=sensitivity,
        sensitivity_axis=axis,
        record_fluctuations=record,
        fluctuation_seed=seed,
        replay_fluctuations=replay,
        ramp_predictor=predictor,
    )


def compression(
    mesh: fd.Mesh, axis: int, *, replay: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return normal stresses and the final shape derivative."""
    result = load_path(mesh, axis, sensitivity=True, replay=replay)
    return -result["macro_stress"][:, axis], result["axial_coordinates"]


if TYPE_CHECKING:
    VectorFields = TetCells = ScalarFields = Any
else:
    VectorFields = wp.array2d[wp.vec3d]
    TetCells = wp.array2d[wp.int32]
    ScalarFields = wp.array2d[wp.float64]


@wp.kernel  # ty: ignore[dynamic-function-decorator-return]  # Warp JIT returns a kernel.
def _elastic_energy(
    points: VectorFields,
    cells: TetCells,
    motion: VectorFields,
    macro: wp.array[wp.mat33d],
    energy: ScalarFields,
) -> None:
    """Twice the elastic energy for one modulus constraint and tetrahedron."""
    mode, tet = wp.tid()  # ty: ignore[invalid-assignment,not-iterable]  # Two-dimensional launch.
    a, b, c, d = cells[tet, 0], cells[tet, 1], cells[tet, 2], cells[tet, 3]
    x = points[mode, a]
    u = motion[mode, a]
    shape = wp.matrix_from_cols(
        points[mode, b] - x, points[mode, c] - x, points[mode, d] - x
    )
    delta = wp.matrix_from_cols(
        motion[mode, b] - u, motion[mode, c] - u, motion[mode, d] - u
    )
    gradient = delta * wp.inverse(shape)
    strain = macro[mode] + Real(0.5) * (gradient + wp.transpose(gradient))
    twice_shear = Real(2.0) * Real(SHEAR)
    trace = wp.trace(strain)
    density = (
        twice_shear * wp.ddot(strain, strain)
        + (Real(BULK) - twice_shear / Real(3.0)) * trace * trace
    )
    energy[mode, tet] = wp.abs(wp.determinant(shape)) * density / Real(6.0)


def _modulus_gradients(
    mesh: fd.Mesh, fields: np.ndarray, modes: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Differentiate all stationary energies with separate node adjoints."""
    count = len(modes)
    if not count:
        return np.empty((0, mesh.n_nodes, 3))
    macro = np.zeros((count, 3, 3))
    macro[:, (0, 1, 2), (0, 1, 2)] = modes[:, :3]
    macro[:, (0, 0, 1), (1, 2, 2)] = modes[:, 3:] / 2
    macro[:, (1, 2, 2), (0, 0, 1)] = modes[:, 3:] / 2
    motion = np.einsum("ni,ijk->njk", modes, fields)
    points = wp.array(
        np.tile(mesh.nodes, (count, 1, 1)), dtype=wp.vec3d, requires_grad=True
    )
    energy = wp.empty((count, mesh.n_elements), dtype=Real, requires_grad=True)
    inputs = [
        points,
        wp.array(mesh.elements, dtype=wp.int32),
        wp.array(motion[:, labels], dtype=wp.vec3d),
        wp.array(macro, dtype=wp.mat33d),
    ]
    with wp.Tape() as tape:
        wp.launch(_elastic_energy, energy.shape, inputs=inputs, outputs=[energy])
    tape.backward(grads={energy: wp.ones_like(energy, requires_grad=False)})
    return points.grad.numpy()


def modulus_gradient(
    mesh: fd.Mesh, fields: np.ndarray, macro: np.ndarray
) -> np.ndarray:
    """Differentiate a modulus under one normalized compliance column."""
    return _modulus_gradients(mesh, fields, macro[None, :], labels_for(mesh))[0]


@dataclass
class Design:
    """Hold the three load histories, elastic response and nodal derivatives."""

    sheet: Sheet
    stress: np.ndarray
    tensor: np.ndarray
    gradients: np.ndarray
    protected: tuple[int, ...] = TRANSVERSE

    @property
    def objective(self) -> float:
        """Weighted final compressive stress in MPa."""
        return float(WEIGHTS @ self.stress[:, -1])

    @property
    def young(self) -> np.ndarray:
        """Young's moduli under uniaxial stress in MPa."""
        return self.moduli[:3]

    @property
    def moduli(self) -> np.ndarray:
        """Young's and shear moduli in xx, yy, zz, xy, xz, yz order, in MPa."""
        return rules.moduli(self.tensor)

    @property
    def limits(self) -> rules.Limits:
        """Solid budget and stiffness floors set by this design."""
        return rules.Limits(self.sheet.volume, self.tensor, self.protected)

    def feasible(self, reference: "Design") -> bool:
        """Check the volume cap and every modulus floor set by the reference."""
        return reference.limits.accepts(self.sheet.volume, self.tensor)


class ElasticFields:
    """Keep the six unit-strain solves from screening on an unchanged mesh."""

    def __init__(self, mesh: fd.Mesh) -> None:
        self.tensor, self.fields = periodic_elastic_fields(
            mesh, np.tile([BULK, SHEAR], (mesh.n_elements, 1)), multigrid=grid_for(mesh)
        )
        np.testing.assert_allclose(self.tensor, self.tensor.T, atol=1.0e-5, rtol=1.0e-8)
        np.linalg.cholesky(self.tensor)
        self._nodes = mesh.nodes.copy()
        self._cells = np.asarray(mesh.elements).copy()

    def gradients(
        self, mesh: fd.Mesh, protected: tuple[int, ...], labels: np.ndarray
    ) -> np.ndarray:
        """Apply unit normal or engineering shear with other stresses relaxed."""
        if not np.array_equal(self._nodes, mesh.nodes) or not np.array_equal(
            self._cells, mesh.elements
        ):
            msg = "Elastic fields require the original coordinates and connectivity"
            raise ValueError(msg)
        compliance = np.linalg.inv(self.tensor)
        modes = (compliance / compliance.diagonal()).T[list(protected)]
        return _modulus_gradients(mesh, self.fields, modes, labels)


def evaluate(
    sheet: Sheet,
    protected: tuple[int, ...] = TRANSVERSE,
    *,
    fluctuation: np.ndarray | None = None,
    elastic: ElasticFields | None = None,
) -> Design:
    """Compute three load paths and derivatives for the selected modulus floors."""
    mesh = sheet.mesh
    if mesh.elm_type != "tet4":
        msg = "Shape sensitivities require Tet4 elements"
        raise ValueError(msg)
    labels = labels_for(mesh)
    paths = None if fluctuation is None else reduced_history(labels, fluctuation)
    elastic = elastic or ElasticFields(mesh)
    constraints = elastic.gradients(mesh, protected, labels)
    loads, derivatives = zip(
        *(
            compression(mesh, axis, replay=None if paths is None else paths[axis])
            for axis in AXES
        ),
        strict=True,
    )
    objective = np.einsum("i,ijk->jk", WEIGHTS, np.stack(derivatives))
    return Design(
        sheet,
        np.stack(loads),
        elastic.tensor,
        np.stack([objective, *constraints]),
        protected,
    )


def projected(design: Design) -> tuple[np.ndarray, np.ndarray]:
    """Relative derivatives and smooth volume-preserving steps on the spline grid."""
    scale = np.r_[design.objective, design.moduli[list(design.protected)]]
    return project_gradients(design.sheet, design.gradients / scale[:, None, None])


def multipliers(block: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve the small dual problem by enumerating active stiffness limits."""
    count = len(rhs)
    for k in range(count + 1):
        for subset in combinations(range(count), k):
            active = list(subset)
            dual = np.zeros(count)
            if active:
                dual[active] = np.linalg.lstsq(
                    block[np.ix_(active, active)], rhs[active], rcond=None
                )[0]
            if np.all(dual >= 0) and np.all(block @ dual >= rhs - 1.0e-12):
                return dual
    msg = "No feasible active set"
    raise ValueError(msg)


def constrained_direction(current: Design, reference: Design) -> np.ndarray:
    """Project the weighted gradient against the stiffness constraints.

    Reserve headroom for remeshing when a modulus is close to its floor.
    Enumerate the active sets of the linearized inequalities. Acceptance
    always uses the measured moduli after remeshing.
    """
    if current.protected != reference.protected:
        msg = "Expected gradients for every protected modulus"
        raise ValueError(msg)
    loads, steps = projected(current)
    indices = list(reference.protected)
    slack = 1 - reference.moduli[indices] / current.moduli[indices]
    # At the floor, target a fractional stiffness gain proportional to
    # the predicted score gain. A stiffer design can spend its surplus.
    margin = 1.5
    size = 1 + len(indices)
    basis = np.eye(size)
    basis[1:, 0] = -margin
    metric = loads.reshape(size, -1) @ steps.reshape(size, -1).T
    reduced = basis @ metric @ basis.T
    slack = slack * np.max(abs(steps[0])) / MAX_STEP
    dual = multipliers(reduced[1:, 1:], -slack - reduced[1:, 0])
    change = np.einsum("i,ijkl->jkl", np.r_[1, dual] @ basis, steps)
    scale = np.max(abs(change))
    if not scale > 0:
        msg = "No feasible ascent direction"
        raise ValueError(msg)
    return change / scale


def perforated() -> np.ndarray:
    """Seed intersecting periodic walls with circular through-holes on each axis."""
    grid = np.indices((SIZE,) * 3) / SIZE
    walls = []
    for axis, width in enumerate((1.1, 1.1, 0.8)):
        distance = np.minimum(grid[axis], 1 - grid[axis])
        a, b = np.delete(grid, axis, axis=0) - 0.5
        window = 0.14 - np.hypot(a, b)
        walls.append(np.maximum(distance / width - 0.08, window))
    return 8 * np.min(np.stack(walls), axis=0)


def channel() -> np.ndarray:
    """Seed a through-channel along z with two intersecting periodic walls."""
    grid = np.indices((SIZE,) * 3)[:2] / SIZE
    return 8 * np.min(np.minimum(grid, 1 - grid), axis=0)


@dataclass
class Geometry:
    """Restrict shape proposals and validate the geometry after volume fitting."""

    admissible: Callable[[Sheet], bool]
    movable: np.ndarray

    def restrict(self, change: np.ndarray) -> np.ndarray:
        """Normalize over movable controls. The volume fit still shifts all controls."""
        direction = np.where(self.movable, change, 0.0)
        scale = np.max(abs(direction))
        if not scale > 0:
            msg = "No movable ascent direction"
            raise ValueError(msg)
        return direction / scale


def iterate(
    reference: Design,
    n: int,
    iterations: int,
    *,
    start: Design | None = None,
    geometry: Geometry | None = None,
) -> Iterator[Design]:
    """Backtrack until a fresh periodic mesh improves the constrained score.

    Yields:
        Feasible designs in order of increasing weighted compression.

    """
    current = reference if start is None else start
    if not current.feasible(reference):
        msg = "Initial design violates the volume or stiffness limits"
        raise ValueError(msg)
    if geometry is not None and not geometry.admissible(current.sheet):
        msg = "Initial design violates the geometry constraint"
        raise ValueError(msg)
    for index in range(iterations):
        change = constrained_direction(current, reference)
        if geometry is not None:
            change = geometry.restrict(change)
        for step in (MAX_STEP, MAX_STEP / 2, MAX_STEP / 4):
            LOGGER.info("Update %d at step %g", index + 1, step)
            sheet = fit(
                current.sheet.design + step * change,
                n,
                reference.sheet.volume,
                DIAMETER,
            )
            if sheet is None:
                continue
            try:
                screen(sheet)
            except ValueError:
                continue
            if geometry is not None and not geometry.admissible(sheet):
                continue
            candidate = evaluate(sheet, reference.protected)
            LOGGER.info(
                "Score %.6f MPa, E %s MPa", candidate.objective, candidate.young
            )
            if (
                candidate.feasible(reference)
                and candidate.objective > current.objective
            ):
                current = candidate
                yield current
                break
        else:
            return


def remesh(
    field: np.ndarray, n: int, budget: float, protected: tuple[int, ...] = TRANSVERSE
) -> Design:
    """Evaluate the actual solid after adjusting the threshold on the selected mesh."""
    sheet = fit(field, n, budget, DIAMETER)
    if sheet is None:
        msg = "Could not fit a connected cell within the volume and wall limits"
        raise ValueError(msg)
    screen(sheet)
    return evaluate(sheet, protected)


def report(label: str, design: Design) -> None:
    """Show normal responses in x, y, z order and shear in xy, xz, yz order."""
    LOGGER.info(
        "%s: solid %.6f, stress %s MPa, score %.6f MPa, E %s MPa, G %s MPa",
        label,
        design.sheet.volume,
        design.stress[:, -1],
        design.objective,
        design.young,
        design.moduli[3:],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=3)
    seeds = {"gyroid": initial, "perforated": perforated, "channel": channel}
    parser.add_argument("--start", choices=seeds, default="gyroid")
    parser.add_argument("--verify-cells", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations < 0:
        parser.error("The iteration count must be nonnegative")
    fd.ModelingSpace("3D")
    original = remesh(initial(), args.cells, 0.39)
    report("Reference", original)
    best = (
        remesh(seeds[args.start](), args.cells, original.sheet.volume)
        if args.start != "gyroid"
        else original
    )
    report("Seed", best)
    for accepted in iterate(original, args.cells, args.iterations, start=best):
        report("Accepted", accepted)
        best = accepted
    if args.verify_cells is not None:
        refined = remesh(initial(), args.verify_cells, 0.39)
        final = remesh(best.sheet.design, args.verify_cells, refined.sheet.volume)
        report("Refined reference", refined)
        report("Refined candidate", final)
        if (
            screen(final.sheet) != screen(best.sheet)
            or not final.feasible(refined)
            or final.objective <= refined.objective
        ):
            parser.error(
                "Refined design failed topology, stiffness or score verification"
            )
        best = final
    if args.output:
        np.save(args.output, best.sheet.design)
