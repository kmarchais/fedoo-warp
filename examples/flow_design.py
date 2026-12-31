"""Shape derivatives of permeability along a periodic EPICP load path."""

from collections.abc import Iterator
from dataclasses import InitVar, dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import OptimizeResult, linprog
from scipy.sparse.linalg import spsolve

from examples import multiload as ml
from examples import periodic_topology as pt
from examples.design import Transport, Trial
from examples.level_set import Sheet
from examples.pore_fem import Harmonic, Solve, TetGrid
from examples.pore_gradient import hydraulic_gradient, motion_gradient
from examples.pore_motion import Motion

if TYPE_CHECKING:
    from examples import loaded_design as ld


@dataclass
class Surface:
    """Linearize the periodic zero level set on the active wall vertices."""

    field: np.ndarray
    grid: TetGrid
    wall: InitVar[np.ndarray | None] = None

    def __post_init__(self, wall: np.ndarray | None) -> None:
        self.skin = np.unique(self.grid.interface()) if wall is None else wall
        points = self.grid.nodes[self.skin]
        self.matrix = pt.transfer(points, len(self.field))
        self.velocity = pt.surface_velocity(self.field, points)

    def push(self, change: np.ndarray) -> np.ndarray:
        """Map coefficient changes to nodal shifts for a directional check."""
        shift = np.zeros_like(self.grid.nodes)
        shift[self.skin] = self.velocity * (self.matrix @ change.ravel())[:, None]
        return shift

    def pull(self, gradient: np.ndarray) -> np.ndarray:
        """Accumulate the physical shape derivative into periodic coefficients."""
        normal_work = np.sum(self.velocity * gradient[self.skin], axis=1)
        return (self.matrix.T @ normal_work).reshape(self.field.shape)


@dataclass(frozen=True)
class Case:
    """One pressure gradient at one accepted compression state."""

    load: int
    step: int
    flow: int

    @property
    def scale(self) -> np.ndarray:
        """Diagonal of the prescribed deformation gradient."""
        factors = np.ones(3)
        factors[self.load] -= ml.DEPTHS[self.step]
        return factors


@dataclass
class Response:
    """Log sensitivities separate the loaded value from its denominator."""

    unloaded: float
    loaded: float
    initial_gradient: np.ndarray
    loaded_gradient: np.ndarray

    @property
    def retention_gradient(self) -> np.ndarray:
        """Differentiate the log of the fractional permeability retained."""
        return self.loaded_gradient - self.initial_gradient


@dataclass(frozen=True)
class HydraulicReplay:
    """Keep the reference solve and one limiting state per flow direction."""

    motion: Motion
    system: Harmonic
    unloaded: np.ndarray
    limiting: tuple[np.ndarray, ...]


@dataclass
class Coupled:
    """Differentiate the discrete response before remeshing a proposed shape."""

    sheet: Sheet
    motion: Motion
    solve: Solve = spsolve

    def __post_init__(self) -> None:
        self.solid = Surface(self.sheet.design, self.motion.solid, self.motion.skin)
        fluid = self.motion.fluid
        self.pore = Surface(self.sheet.design, fluid.grid, fluid.skin)
        self.labels = ml.labels_for(self.sheet.mesh)

    def hydraulic(
        self,
        nodes: np.ndarray,
        volume: float,
        axis: int,
        *,
        response: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[float, np.ndarray]:
        """Compute axial K and its log derivative on the current grid."""
        fluid = self.motion.fluid
        tensor, x = response or fluid.response(nodes, volume, self.solve)
        value = tensor[axis, axis]
        if value <= 0:
            msg = "Expected positive axial permeability"
            raise ValueError(msg)
        return value, hydraulic_gradient(fluid, nodes, volume, x, axis) / value

    def differentiate(self, case: Case, fluctuation: np.ndarray) -> Response:
        """Reverse Stokes, mesh motion, plastic history and the implicit surface."""
        return self._differentiate(
            case, fluctuation, self.motion.fluid.harmonic(), None
        )

    def _differentiate(  # ruff: ignore[too-many-parameters] - The solid history and Stokes solution can be replayed independently.
        self,
        case: Case,
        fluctuation: np.ndarray,
        system: Harmonic,
        reference: tuple[np.ndarray, np.ndarray] | None,
        *,
        history: np.ndarray | None = None,
        solution: np.ndarray | None = None,
    ) -> Response:
        points = self.motion.fluid.grid.nodes
        initial, initial_bar = self.hydraulic(
            points, 1.0, case.flow, response=reference
        )
        lifted = self.motion.lift(fluctuation, system)
        moved = points * case.scale + lifted
        volume = float(np.prod(case.scale))
        response = self.motion.fluid.response(
            moved, volume, self.solve, replay=solution
        )
        value, bar = self.hydraulic(moved, volume, case.flow, response=response)
        back = motion_gradient(
            self.motion, fluctuation, lifted, case.scale, bar, system=system
        )
        # Shared face copies contribute to the same fluctuation unknown.
        seed = np.zeros((len(ml.DEPTHS), int(self.labels.max() + 1), 3))
        np.add.at(seed[case.step], self.labels, back.fluctuation)
        result = ml.load_path(
            self.sheet.mesh,
            case.load,
            seed=seed.transpose(0, 2, 1),
            record=True,
            replay=history,
        )
        replay = result["fluctuation_history"][case.step].T[self.labels]
        np.testing.assert_allclose(replay, fluctuation, rtol=1.0e-7, atol=1.0e-11)
        solid = back.solid + result["fluctuation_coordinates"]
        return Response(
            initial,
            value,
            self.pore.pull(initial_bar),
            self.solid.pull(solid) + self.pore.pull(back.pore),
        )

    def critical(
        self,
        flow: Transport,
        fluctuation: np.ndarray,
        *,
        replay: HydraulicReplay | None = None,
    ) -> list[Response]:
        """Differentiate the lowest loaded K for each flow direction."""
        paths = ml.reduced_history(self.labels, fluctuation)
        if replay is not None and replay.motion is not self.motion:
            msg = "Hydraulic replay requires the original mesh pair"
            raise ValueError(msg)
        fluid = self.motion.fluid
        system = fluid.harmonic() if replay is None else replay.system
        reference = fluid.response(
            fluid.grid.nodes,
            1.0,
            self.solve,
            replay=None if replay is None else replay.unloaded,
        )
        responses = []
        for axis in range(3):
            load, step = np.unravel_index(
                np.argmin(flow.axial[:, :, axis]), flow.axial.shape[:2]
            )
            case = Case(int(load), int(step), axis)
            result = self._differentiate(
                case,
                fluctuation[load, step],
                system,
                reference,
                history=paths[load],
                solution=None if replay is None else replay.limiting[axis],
            )
            np.testing.assert_allclose(
                [result.unloaded, result.loaded],
                [flow.unloaded[axis, axis], flow.capacity[axis]],
                rtol=1.0e-7,
                atol=1.0e-11,
            )
            responses.append(result)
        return responses


LP_INFEASIBLE = 2


class NoAscentError(ValueError):
    """The constraints leave no improving move."""


def _ascent(result: OptimizeResult) -> np.ndarray:
    if result.status == LP_INFEASIBLE or (result.success and result.x[-1] <= 0):
        msg = "No joint ascent step"
        raise NoAscentError(msg)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x[:-1]


def maximin(
    loads: np.ndarray,
    steps: np.ndarray,
    slack: np.ndarray,
    rate: np.ndarray,
    limit: float,
) -> np.ndarray:
    """Maximize joint predicted gain in a basis of smooth volume-neutral steps.

    Each row requires slack + gradient @ change >= rate * gain.
    The box bound applies to each of the spline coefficients, independently.
    """
    if not limit > 0 or not np.any(rate > 0):
        msg = "Expected a positive move limit and at least one objective"
        raise ValueError(msg)
    basis = steps.reshape(len(steps), -1)
    # Orthonormalize the smooth search span before applying the trust region.
    _, singular, modes = np.linalg.svd(basis, full_matrices=False)
    directions = modes[singular > 1.0e-12 * singular.max()].T
    slopes = loads.reshape(len(loads), -1) @ directions
    lower = np.column_stack((-slopes, rate))
    box = np.column_stack((directions, np.zeros(len(directions))))
    result = linprog(
        np.r_[np.zeros(directions.shape[1]), -1.0],
        A_ub=np.vstack((lower, box, -box)),
        b_ub=np.r_[slack, np.full(2 * len(directions), limit)],
        bounds=(None, None),
    )
    return (directions @ _ascent(result)).reshape(loads.shape[1:])


def filtered_maximin(
    loads: np.ndarray,
    volume: np.ndarray,
    slack: np.ndarray,
    rate: np.ndarray,
    limit: float,
) -> np.ndarray:
    """Search all controls, smoothing the update before it moves the wall.

    The periodic Gaussian filter G is symmetric. For a raw update z, the
    slope along Gz is (G gradient) dot z. Only the constraint rows need
    filtering. A bound on z also bounds Gz, a weighted average.
    """
    if not limit > 0 or not np.any(rate > 0):
        msg = "Expected a positive move limit and at least one objective"
        raise ValueError(msg)
    slopes = gaussian_filter(loads, (0, 0.65, 0.65, 0.65), mode="wrap")
    constraint = gaussian_filter(volume, 0.65, mode="wrap").ravel()
    result = linprog(
        np.r_[np.zeros(volume.size), -1.0],
        A_ub=np.column_stack((-slopes.reshape(len(loads), -1), rate)),
        b_ub=slack,
        A_eq=np.r_[constraint, 0.0][None, :],
        b_eq=[0.0],
        bounds=[(-limit, limit)] * volume.size + [(0.0, None)],
    )
    return gaussian_filter(_ascent(result).reshape(volume.shape), 0.65, mode="wrap")


def propose(
    current: ml.Design,
    stiffness: np.ndarray,
    responses: list[Response],
    limit: float,
    *,
    full_space: bool = False,
) -> np.ndarray:
    """Seek higher minimum K and smaller peak loss without reducing stress.

    Keep half the modulus surplus in reserve for the independent remesh.
    Equal relative gains in minimum K and reductions in worst loss have the
    same priority. No acceptance decision uses these linear predictions.
    """
    if current.protected != ml.WITH_SHEAR or len(responses) != len(ml.WEIGHTS):
        msg = "Expected five stiffness floors and three directional flow responses"
        raise ValueError(msg)
    selected = list(ml.WITH_SHEAR)
    scale = np.r_[current.objective, current.moduli[selected]]
    hydraulic = np.stack(
        [r.loaded_gradient for r in responses]
        + [r.retention_gradient for r in responses]
    )
    project = pt.control_gradients if full_space else pt.project_gradients
    loads, basis_or_volume = project(
        current.sheet,
        current.gradients / scale[:, None, None],
        spline_gradients=hydraulic,
    )
    capacity = np.array([r.loaded for r in responses])
    retained = capacity / np.array([r.unloaded for r in responses])
    slack = np.r_[
        0.0,
        stiffness / 2,
        np.log(capacity / capacity.min()),
        np.log(retained / retained.min()),
    ]
    rate = np.r_[
        np.zeros(len(scale)), np.ones(3), np.full(3, max(0.0, 1 / retained.min() - 1))
    ]
    if full_space:
        # Target a small stiffness reserve in the prediction. The exact
        # acceptance checks on both meshes are unchanged.
        slack[1 : len(scale)] = (stiffness - 0.001) / 2
        rate[0] = 0.5
        return filtered_maximin(loads, basis_or_volume, slack, rate, limit)
    return maximin(loads, basis_or_volume, slack, rate, limit)


def better(a: Trial, b: Trial) -> bool:
    """Require a joint improvement over the last accepted geometry."""
    return bool(
        a.stress >= b.stress
        and a.flow.worst > b.flow.worst
        and a.flow.capacity.min() > b.flow.capacity.min()
    )


def improve(
    study: "ld.Study",
    start: "ld.Measurement",
    iterations: int,
    *,
    full_space: bool = False,
    reuse_wall: bool = False,
) -> Iterator["ld.Measurement"]:
    """Propose coefficient updates and check every state on new meshes.

    Yields:
        Designs that improve minimum K and retention while keeping the
        weighted compressive stress and all geometric and elastic limits.

    """
    current = start
    for _ in range(iterations):
        coupled = Coupled(current.sheet, current.motion, study.solve)
        gradients = coupled.critical(
            current.flow, current.fluctuation, replay=current.replay
        )
        mechanics = ml.evaluate(
            current.sheet,
            ml.WITH_SHEAR,
            fluctuation=current.fluctuation,
            elastic=current.elastic,
        )
        for attempt, limit in enumerate((0.075, 0.035, 0.015)):
            try:
                change = propose(
                    mechanics,
                    current.stiffness_slack(study.limits),
                    gradients,
                    limit,
                    full_space=full_space,
                )
            except NoAscentError:
                # A smaller box cannot restore feasibility or improve the optimum.
                return
            field = current.sheet.design + change
            # A successful first proposal needs a fresh solve anyway.
            # Reserve the cheaper screen for backtracking.
            if study.reuse_tets and attempt > 0:
                proposal = study.preview(field, current)
                if (
                    proposal is not None
                    and proposal.reused
                    and better(proposal.trial, current.trial)
                ):
                    # Only a rebuilt candidate can become the next anchor.
                    proposal = study.evaluate(field, anchor=current)
            else:
                proposal = study.evaluate(
                    field, anchor=current if reuse_wall or study.reuse_tets else None
                )
            if (
                proposal is not None
                and better(proposal.trial, current.trial)
                and study.verify(proposal)
            ):
                current = proposal
                yield current
                break
        else:
            return
