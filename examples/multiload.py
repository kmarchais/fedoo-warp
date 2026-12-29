"""Optimize a periodic Tet4 cell under three independent compressive loads."""

import argparse
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import fedoo as fd
import numpy as np

from examples.gyroid_shape import DEPTHS
from examples.level_set import Sheet
from examples.nonlinear_adjoint import BULK, SHEAR, edges, scatter
from examples.nucleation import DIAMETER, PROPERTIES, screen
from examples.periodic_topology import AXES, SIZE, fit, initial, project_gradients
from fedoo_warp.periodic import (
    periodic_elastic_fields,
    periodic_mapping,
    periodic_rve_solve,
)

LOGGER = logging.getLogger(__name__)
WEIGHTS = np.array([0.2, 0.2, 0.6])
MAX_STEP = 0.14


def compression(mesh: fd.Mesh, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Start from virgin material and constrain both transverse macro strains."""
    history = np.zeros((len(DEPTHS), 3, 3))
    history[:, axis, axis] = -DEPTHS
    result = periodic_rve_solve(
        mesh,
        "EPICP",
        PROPERTIES,
        np.zeros(mesh.n_elements, dtype=np.int32),
        history,
        axial_sensitivity=True,
        sensitivity_axis=axis,
    )
    return -result["macro_stress"][:, axis], result["axial_coordinates"]


def modulus_gradient(
    mesh: fd.Mesh, fields: np.ndarray, macro: np.ndarray
) -> np.ndarray:
    r"""Differentiate elastic energy at unit extension and zero lateral stress.

    The strain vector is the normalized compliance column S[:, i] / S[i, i].
    Its other components and the periodic fluctuation are stationary in
    the energy, leaving the volume and inverse-Jacobian terms.
    """
    cells = np.asarray(mesh.elements)
    shape = edges(mesh.nodes, cells)
    inverse = np.linalg.inv(shape)
    mapped, _ = periodic_mapping(mesh)
    fluctuation = np.einsum("i,ijk->jk", macro, fields)
    gradient = edges(fluctuation, mapped) @ inverse
    total = gradient + np.diag(macro[:3])
    total[:, (0, 0, 1), (1, 2, 2)] += macro[3:]
    strain = 0.5 * (total + total.transpose(0, 2, 1))
    trace = np.trace(strain, axis1=1, axis2=2)
    stress = 2 * SHEAR * strain + (BULK - 2 * SHEAR / 3) * trace[
        :, None, None
    ] * np.eye(3)
    energy = np.sum(strain * stress, axis=(1, 2))
    pullback = (
        energy[:, None, None] * np.eye(3) - 2 * gradient.transpose(0, 2, 1) @ stress
    )
    volume = np.abs(np.linalg.det(shape)) / 6
    terms = volume[:, None, None] * (pullback @ inverse.transpose(0, 2, 1))
    return scatter(terms, cells, mesh.n_nodes).reshape(-1, 3)


@dataclass
class Design:
    """Hold the three load histories, elastic response and nodal derivatives."""

    sheet: Sheet
    stress: np.ndarray
    tensor: np.ndarray
    gradients: np.ndarray

    @property
    def objective(self) -> float:
        """Weighted final compressive stress in MPa."""
        return float(WEIGHTS @ self.stress[:, -1])

    @property
    def young(self) -> np.ndarray:
        """Young's moduli under uniaxial stress in MPa."""
        return 1 / np.diag(np.linalg.inv(self.tensor))[:3]

    def feasible(self, reference: "Design") -> bool:
        """Check each transverse modulus separately against the original gyroid."""
        return bool(
            self.sheet.volume <= reference.sheet.volume
            and np.all(self.young[:2] >= reference.young[:2])
        )


def evaluate(sheet: Sheet) -> Design:
    """Compute the weighted objective, both constraints and their shape gradients."""
    mesh = sheet.mesh
    if mesh.elm_type != "tet4":
        msg = "Shape sensitivities require Tet4 elements"
        raise ValueError(msg)
    tensor, fields = periodic_elastic_fields(
        mesh, np.tile([BULK, SHEAR], (mesh.n_elements, 1))
    )
    np.testing.assert_allclose(tensor, tensor.T, atol=1.0e-5, rtol=1.0e-8)
    np.linalg.cholesky(tensor)
    compliance = np.linalg.inv(tensor)
    transverse = [
        modulus_gradient(mesh, fields, compliance[:, i] / compliance[i, i])
        for i in (0, 1)
    ]
    loads, derivatives = zip(*(compression(mesh, axis) for axis in AXES), strict=True)
    objective = np.einsum("i,ijk->jk", WEIGHTS, np.stack(derivatives))
    return Design(sheet, np.stack(loads), tensor, np.stack([objective, *transverse]))


def projected(design: Design) -> tuple[np.ndarray, np.ndarray]:
    """Relative derivatives and smooth volume-preserving steps on the spline grid."""
    scale = np.r_[design.objective, design.young[:2]]
    return project_gradients(design.sheet, design.gradients / scale[:, None, None])


def constrained_direction(current: Design, reference: Design) -> np.ndarray:
    """Project the weighted gradient against the two stiffness constraints.

    Reserve headroom for remeshing when a modulus is close to its floor.
    Enumerate the four possible active sets of the linearized inequalities.
    Actual acceptance always uses both measured moduli.
    """
    loads, steps = projected(current)
    slack = (current.young[:2] - reference.young[:2]) / current.young[:2]
    # At the floor, target a fractional stiffness gain proportional to
    # the predicted score gain. A stiffer design can spend its surplus.
    margin = 1.5
    basis = np.eye(3)
    basis[1:, 0] = -margin
    metric = loads.reshape(3, -1) @ steps.reshape(3, -1).T
    reduced = basis @ metric @ basis.T
    slack = slack * np.max(abs(steps[0])) / MAX_STEP
    for active in ([], [0], [1], [0, 1]):
        dual = np.zeros(2)
        block = reduced[1:, 1:]
        rhs = -slack - reduced[1:, 0]
        if active:
            dual[active] = np.linalg.lstsq(
                block[np.ix_(active, active)], rhs[active], rcond=None
            )[0]
        if np.all(dual >= 0) and np.all(block @ dual >= rhs - 1.0e-12):
            change = np.einsum("i,ijkl->jkl", np.r_[1, dual] @ basis, steps)
            scale = np.max(abs(change))
            if scale > 0:
                return change / scale
    msg = "No feasible ascent direction"
    raise ValueError(msg)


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


def iterate(
    reference: Design, n: int, iterations: int, *, start: Design | None = None
) -> Iterator[Design]:
    """Backtrack until a fresh periodic mesh improves the constrained score.

    Yields:
        Feasible designs in order of increasing weighted compression.

    """
    current = reference if start is None else start
    if not current.feasible(reference):
        msg = "Initial design violates the volume or stiffness limits"
        raise ValueError(msg)
    for index in range(iterations):
        change = constrained_direction(current, reference)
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
            candidate = evaluate(sheet)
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


def remesh(field: np.ndarray, n: int, budget: float) -> Design:
    """Evaluate the actual solid after adjusting the threshold on the selected mesh."""
    sheet = fit(field, n, budget, DIAMETER)
    if sheet is None:
        msg = "Could not fit a connected cell within the volume and wall limits"
        raise ValueError(msg)
    screen(sheet)
    return evaluate(sheet)


def report(label: str, design: Design) -> None:
    """Show normal responses in x, y, z order and the unconstrained xy shear modulus."""
    shear_xy = 1 / np.linalg.inv(design.tensor)[3, 3]
    LOGGER.info(
        "%s: solid %.6f, stress %s MPa, score %.6f MPa, E %s MPa, Gxy %.6f MPa",
        label,
        design.sheet.volume,
        design.stress[:, -1],
        design.objective,
        design.young,
        shear_xy,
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
