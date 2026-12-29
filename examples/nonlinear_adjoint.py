"""FP64 discrete adjoint for prescribed compression of a Tet4 J2 solid."""

import logging
from dataclasses import dataclass
from itertools import permutations

import fedoo as fd
import numpy as np
import simcoon_warp as sw
import warp as wp
from scipy.sparse import coo_matrix, csr_matrix

import fedoo_warp as fw

YOUNG = 70000.0
POISSON = 0.3
HARDENING = 1000.0
SHEAR = YOUNG / (2 * (1 + POISSON))
BULK = YOUNG / (3 * (1 - 2 * POISSON))
Real = wp.float64
Matrix = wp.mat33d
LOGGER = logging.getLogger(__name__)


@wp.kernel  # ty: ignore[dynamic-function-decorator-return]  # Warp JIT returns a kernel.
def replay(  # ruff: ignore[too-many-parameters, too-many-positional-parameters] - One buffer per input and output on the tape.
    shape: wp.array[Matrix],
    motion: wp.array[Matrix],
    strength: wp.array[Real],
    plastic: wp.array[Matrix],
    accumulated: wp.array[Real],
    forces: wp.array[Matrix],
    updated: wp.array[Matrix],
    equivalent: wp.array[Real],
) -> None:
    """Replay only the converged return in tensor notation, with no mutable history."""
    i = wp.tid()
    inverse = wp.inverse(shape[i])
    gradient = motion[i] * inverse
    elastic = Real(0.5) * (gradient + wp.transpose(gradient)) - plastic[i]
    eye = wp.identity(n=3, dtype=Real)
    trace = wp.trace(elastic)
    trial = Real(2.0) * Real(SHEAR) * (elastic - trace / Real(3.0) * eye)
    squared = Real(1.5) * wp.ddot(trial, trial)
    radius = strength[0] + Real(HARDENING) * accumulated[i]
    correction = Matrix()
    change = Real(0.0)
    if squared > radius * radius:
        mises = wp.sqrt(squared)
        change = (mises - radius) / (Real(3.0) * Real(SHEAR) + Real(HARDENING))
        correction = (Real(1.5) * change / mises) * trial
    stress = trial - Real(2.0) * Real(SHEAR) * correction + Real(BULK) * trace * eye
    forces[i] = (  # ty: ignore[invalid-assignment]  # Writable device array.
        (wp.abs(wp.determinant(shape[i])) / Real(6.0)) * stress * wp.transpose(inverse)
    )
    updated[i] = plastic[i] + correction  # ty: ignore[invalid-assignment]  # Device write.
    equivalent[i] = accumulated[i] + change  # ty: ignore[invalid-assignment]  # Device write.


def edges(field: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Columns are vectors from vertex zero to vertices one through three."""
    points = field.reshape(-1, 3)[cells]
    return (points[:, 1:] - points[:, :1]).transpose(0, 2, 1).copy()


def scatter(values: np.ndarray, cells: np.ndarray, size: int) -> np.ndarray:
    """Transpose the edge difference operator."""
    result = np.zeros((size, 3))
    np.add.at(result, cells[:, 1:], values.transpose(0, 2, 1))
    np.add.at(result, cells[:, 0], -values.sum(axis=2))
    return result.ravel()


def history(state: np.ndarray) -> np.ndarray:
    """Convert Simcoon's engineering plastic shear to tensor components."""
    normal = state[2:5].T
    shear = state[5:8].T / 2
    tensor = np.zeros((len(normal), 3, 3))
    tensor[:, range(3), range(3)] = normal
    tensor[:, [0, 0, 1], [1, 2, 2]] = shear
    tensor[:, [1, 2, 2], [0, 0, 1]] = shear
    return tensor


@dataclass
class Step:
    """One converged state and its reduced tangent."""

    displacement: np.ndarray
    initial: np.ndarray
    state: np.ndarray
    force: np.ndarray
    tangent: csr_matrix


class Solid:
    """Node-major Tet4 assembly, with both platens fixed laterally."""

    def __init__(self, mesh: fd.Mesh) -> None:
        self.cells = np.array(mesh.elements, dtype=np.int64)
        self.shape = edges(mesh.nodes, self.cells)
        self.volume = np.abs(np.linalg.det(self.shape)) / 6
        gradients = np.linalg.inv(self.shape)
        gradients = np.concatenate(
            [-gradients.sum(axis=1, keepdims=True), gradients], axis=1
        )
        self.operator = np.zeros((len(self.cells), 6, 12))
        for row, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            self.operator[:, row, i::3] = gradients[:, :, j]
            if i != j:
                self.operator[:, row, j::3] = gradients[:, :, i]
        self.indices = (3 * self.cells[:, :, None] + np.arange(3)).reshape(-1, 12)
        z = mesh.nodes[:, 2]
        top = np.isclose(z, z.max())
        self.free = np.repeat(~(top | np.isclose(z, z.min())), 3)
        self.load = np.zeros(len(self.free))
        self.load[2::3] = -top.astype(float)

    def advance(self, previous: Step | None, depth: float, strength: float) -> Step:
        """Start each Newton trial from the committed plastic state."""
        initial = previous.state if previous else np.zeros((8, len(self.cells)))
        old = previous.displacement if previous else np.zeros_like(self.load)
        strain = self.strain(old)

        def trial(
            displacement: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            # EPICP stress depends on total strain and plastic history. Work is unused.
            stress, state, _, tangent = sw.solid_umat(
                strain,
                self.strain(displacement) - strain,
                np.zeros_like(strain),
                initial,
                np.zeros((4, len(self.cells))),
                YOUNG,
                POISSON,
                strength,
                HARDENING,
                1.0,
            )
            local = self.operator.transpose(0, 2, 1) * self.volume[:, None, None]
            force = np.zeros_like(self.load)
            np.add.at(force, self.indices, np.einsum("ijk,ki->ij", local, stress))
            return force, state, tangent

        # Begin in elastic equilibrium instead of localizing all strain at the platen.
        displacement = old.copy()
        displacement[~self.free] = depth * self.load[~self.free]
        if previous is None:
            elastic = self.assemble(trial(old)[2])
            displacement[self.free] = fw.solve(
                elastic[self.free][:, self.free], -(elastic @ displacement)[self.free]
            )
        force, state, tangent = trial(displacement)
        for _ in range(30):
            reduced = self.assemble(tangent)[self.free][:, self.free]
            residual = force[self.free]
            norm = np.linalg.norm(residual)
            if norm <= 1.0e-10 * max(1.0, np.linalg.norm(force)):
                return Step(displacement, initial, state, force, reduced)
            direction = fw.solve(reduced, residual)
            for power in range(15):
                candidate = displacement.copy()
                candidate[self.free] -= direction * 0.5**power
                force, state, tangent = trial(candidate)
                if np.linalg.norm(force[self.free]) < norm:
                    displacement = candidate
                    break
            else:
                msg = f"Newton stagnated at depth {depth}, residual {norm}"
                raise RuntimeError(msg)
        msg = "EPICP step did not converge"
        raise RuntimeError(msg)

    def assemble(self, tangent: np.ndarray) -> csr_matrix:
        """Assemble the current consistent material tangent."""
        local = self.operator.transpose(0, 2, 1) * self.volume[:, None, None]
        blocks = local @ tangent.transpose(2, 0, 1) @ self.operator
        rows = np.broadcast_to(self.indices[:, :, None], blocks.shape)
        return csr_matrix(
            coo_matrix(
                (blocks.ravel(), (rows.ravel(), rows.transpose(0, 2, 1).ravel())),
                shape=(len(self.load), len(self.load)),
            )
        )

    def strain(self, displacement: np.ndarray) -> np.ndarray:
        """Engineering strains in Simcoon order."""
        return np.einsum("ijk,ik->ji", self.operator, displacement[self.indices])

    def path(self, depths: np.ndarray, strength: float) -> list[Step]:
        """Accept only equilibrated states."""
        steps: list[Step] = []
        for depth in depths:
            steps.append(self.advance(steps[-1] if steps else None, depth, strength))
        return steps

    def backward(
        self, steps: list[Step], strength: float, weights: np.ndarray
    ) -> tuple[float, np.ndarray]:
        """Differentiate weighted reactions through all previous states."""
        coordinates = np.zeros_like(self.load)
        derivative = 0.0
        carry = (np.zeros_like(self.shape), np.zeros(len(self.cells)))
        for step, weight in reversed(list(zip(steps, weights, strict=True))):
            local = Replay(self, step, strength)
            seed = weight * self.load
            direct = local.reverse(seed, carry)
            rhs = scatter(direct[1], self.cells, len(self.load) // 3)
            seed[self.free] -= fw.solve(step.tangent.T.tocsr(), rhs[self.free])
            shape, _, parameter, plastic, equivalent = local.reverse(seed, carry)
            derivative += float(parameter[0])
            coordinates += scatter(shape, self.cells, len(self.load) // 3)
            carry = plastic, equivalent
        return derivative, coordinates.reshape(-1, 3)


class Replay:
    """A one-increment tape reused for the direct seed and equilibrium correction."""

    def __init__(self, model: Solid, step: Step, strength: float) -> None:
        self.cells = model.cells
        self.inputs = [
            wp.array(data, dtype=dtype, requires_grad=True, device="cuda:0")
            for data, dtype in (
                (model.shape, Matrix),
                (edges(step.displacement, self.cells), Matrix),
                (np.array([strength]), Real),
                (history(step.initial), Matrix),
                (step.initial[1], Real),
            )
        ]
        self.outputs = [
            wp.empty_like(self.inputs[i], requires_grad=True) for i in (0, 3, 4)
        ]
        with wp.Tape() as self.tape:
            wp.launch(
                replay,
                len(self.cells),
                inputs=self.inputs,
                outputs=self.outputs,
                device="cuda:0",
            )
        force, plastic, equivalent = [field.numpy() for field in self.outputs]
        np.testing.assert_allclose(
            scatter(force, self.cells, len(model.load) // 3), step.force, atol=1.0e-8
        )
        np.testing.assert_allclose(plastic, history(step.state), atol=1.0e-11)
        np.testing.assert_allclose(equivalent, step.state[1], atol=1.0e-11)

    def reverse(
        self, seed: np.ndarray, carry: tuple[np.ndarray, np.ndarray]
    ) -> list[np.ndarray]:
        """Return independent host copies before clearing the tape again."""
        self.tape.zero()
        self.tape.backward(
            grads={
                out: wp.array(data, dtype=out.dtype, device="cuda:0")
                for out, data in zip(
                    self.outputs, (edges(seed, self.cells), *carry), strict=True
                )
            }
        )
        return [field.grad.numpy().copy() for field in self.inputs]


def cube() -> fd.Mesh:
    """Split each Cartesian cell into six conforming tetrahedra."""
    grid = np.indices((4, 4, 4)).reshape(3, -1).T
    offsets = np.array([16, 4, 1])
    cells = [
        point @ offsets + np.cumsum((0, *order))
        for point in grid
        if np.all(point < grid[-1])
        for order in permutations(offsets)
    ]
    connectivity = np.array(cells)
    flip = np.linalg.det(edges(grid, connectivity)) < 0
    connectivity[flip] = connectivity[flip][:, [0, 2, 1, 3]]
    return fd.Mesh(grid / 3, connectivity, "tet4")


def reference(mesh: fd.Mesh, depths: np.ndarray, strength: float) -> np.ndarray:
    """Compare with the standard Fedoo assembly and Simcoon C++ material."""
    props = np.array([YOUNG, POISSON, 0.0, strength, HARDENING, 1.0])
    law = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh)
    problem = fd.problem.NonLinear(assembly)
    z = mesh.nodes[:, 2]
    top = np.flatnonzero(np.isclose(z, 1.0))
    problem.bc.add("Dirichlet", np.flatnonzero(np.isclose(z, 0.0)), "Disp", 0.0)
    problem.bc.add(
        "Dirichlet",
        top,
        "Disp",
        [0.0, 0.0, -1.0],
        time_func=lambda t: np.interp(
            t, np.linspace(0.0, 1.0, len(depths) + 1), np.r_[0.0, depths]
        ),
    )
    problem.set_solver("direct_scipy")
    problem.set_nr_criterion("Force")
    reactions: list[float] = []

    def record(*_: object) -> None:
        reactions.append(-problem.get_ext_forces().reshape(3, -1)[2, top].sum())

    problem.nlsolve(
        dt=1.0 / len(depths),
        tmax=1.0,
        update_dt=False,
        tol_nr=1.0e-8,
        max_subiter=30,
        print_info=0,
        callback=record,
    )
    return np.array(reactions)


def example() -> None:
    """Check a reversed path, including an elastic unloading step."""
    fd.ModelingSpace("3D")
    mesh = cube()
    model = Solid(mesh)
    depths = np.array([0.002, 0.005, 0.008, 0.007, -0.002, -0.006])
    weights = np.array([0.0, 0.0, 0.25, 0.0, 0.0, 1.0])
    strength = 200.0
    steps = model.path(depths, strength)
    derivative, _ = model.backward(steps, strength, weights)
    reactions = np.array([model.load @ step.force for step in steps])
    cpu = reference(mesh, depths, strength)
    LOGGER.info(
        "Peak absolute difference vs Fedoo CPU %.8g N", np.max(np.abs(cpu - reactions))
    )
    np.testing.assert_allclose(reactions, cpu, rtol=1.0e-7)

    def response(value: float) -> float:
        return float(
            weights
            @ np.array([model.load @ step.force for step in model.path(depths, value)])
        )

    delta = 0.001
    difference = (response(strength + delta) - response(strength - delta)) / (2 * delta)
    np.testing.assert_allclose(derivative, difference, rtol=1.0e-5)
    LOGGER.info(
        "Reactions %s, dJ/dY %.9g, centered %.9g",
        [float(model.load @ step.force) for step in steps],
        derivative,
        difference,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    example()
