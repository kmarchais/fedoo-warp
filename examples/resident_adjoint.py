"""Discrete nonlinear adjoint using the plugin's resident Tet4 Newton engine."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import fedoo as fd
import numpy as np
import warp as wp

from examples.material_replay import backstrain, epcha, neohc
from examples.nonlinear_adjoint import (
    BULK,
    HARDENING,
    POISSON,
    YOUNG,
    Matrix,
    Real,
    edges,
    replay,
    scatter,
)
from fedoo_warp.solid_kernels import (
    IndexField,
    ScalarArray,
    ScalarField,
    TensorArray,
    VectorArray,
    WarpSolidEngine,
)

if TYPE_CHECKING:
    from collections.abc import Callable
kernel = cast("Callable[[Callable[..., None]], wp.Kernel]", wp.kernel)

Vector = wp.vec3d
DIMENSION = 3


@kernel
def gather(cells: IndexField, field: VectorArray, result: TensorArray) -> None:
    """Form the three edge columns for each tetrahedron."""
    i = wp.tid()
    base = field[cells[i, 0]]
    a = field[cells[i, 1]] - base
    b = field[cells[i, 2]] - base
    c = field[cells[i, 3]] - base
    result[i] = Matrix(a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2])


@kernel
def unpack(state: ScalarField, plastic: TensorArray, equivalent: ScalarArray) -> None:
    """Convert engineering plastic strain to a symmetric tensor."""
    i = wp.tid()
    xy = Real(0.5) * state[5, i]
    xz = Real(0.5) * state[6, i]
    yz = Real(0.5) * state[7, i]
    plastic[i] = Matrix(state[2, i], xy, xz, xy, state[3, i], yz, xz, yz, state[4, i])
    equivalent[i] = state[1, i]


@kernel
def seed_force(
    load: VectorArray,
    weight: Real,
    adjoint: VectorArray,
    result: VectorArray,
) -> None:
    """Seed the weighted reaction minus the equilibrium correction."""
    i = wp.tid()
    result[i] = weight * load[i] - adjoint[i]


@kernel
def restrict(force: VectorArray, free: VectorArray, rhs: VectorArray) -> None:
    """Mask the adjoint right hand side on constrained nodes."""
    i = wp.tid()
    rhs[i] = wp.cw_mul(force[i], free[i])


@kernel
def accumulate(total: TensorArray, change: TensorArray) -> None:
    """Sum coordinate sensitivities over accepted increments."""
    i = wp.tid()
    total[i] += change[i]


@kernel
def add_solution(total: VectorArray, change: VectorArray) -> None:
    """Accumulate preconditioned corrections to the transpose solve."""
    i = wp.tid()
    total[i] += change[i]


@dataclass
class Snapshot:
    """Committed history at entry and converged displacement and tangent."""

    displacement: wp.array[Any]
    initial: wp.array[Any] | None
    tangent: wp.array[Any]


class Resident:
    """One prescribed-load history per instance, on the current CUDA device."""

    def __init__(
        self, mesh: fd.Mesh, strength: float, *, law: str = "EPICP", mixed: bool = False
    ) -> None:
        if mesh.elm_type != "tet4" or mesh.nodes.shape[1] != DIMENSION:
            msg = "The resident adjoint needs a 3D Tet4 mesh"
            raise ValueError(msg)
        self.cells = np.asarray(mesh.elements)
        z = mesh.nodes[:, 2]
        top = np.isclose(z, z.max())
        self.fixed = np.tile(top | np.isclose(z, z.min()), 3)
        self.load = np.zeros_like(mesh.nodes, dtype=np.float64)
        self.load[top, 2] = -1.0
        self.history_types: tuple[type, ...] = (Matrix, Real)
        self.replay = replay
        props = np.array([YOUNG, POISSON, 0.0, strength, HARDENING, 1.0])
        if law == "EPCHA":
            self.history_types = (Matrix, Real, Matrix, Matrix)
            self.replay = epcha
            props = np.array([
                YOUNG,
                POISSON,
                0.0,
                strength,
                100.0,
                10.0,
                5000.0,
                50.0,
                2000.0,
                20.0,
            ])
        elif law == "NEOHC":
            self.history_types = ()
            self.replay = neohc
            props = np.array([strength, BULK])
        elif law != "EPICP":
            raise ValueError(law)
        self.engine = WarpSolidEngine(
            mesh.nodes,
            self.cells,
            "tet4",
            law,
            props,
            mixed_precision=mixed,
        )
        self.shape = wp.array(
            edges(mesh.nodes, self.cells), dtype=Matrix, requires_grad=True
        )
        self.strength = wp.array([strength], dtype=Real, requires_grad=True)
        self.steps: list[Snapshot] = []

    def advance(self, depth: float, *, save: bool) -> float:
        """Checkpoint a converged trial before commit swaps the tangent buffers."""
        engine = self.engine
        ok, _, error = engine.advance(
            fixed_dof=self.fixed,
            u_bc_flat=(depth * self.load.T).ravel(),
            ext_force_flat=np.zeros(self.fixed.size),
            dt=1.0,
            tol_nr=1.0e-10,
            max_subiter=30,
        )
        if not ok:
            msg = f"Newton failed at {depth}, error {error}"
            raise RuntimeError(msg)
        if save:
            self.steps.append(
                Snapshot(
                    wp.clone(engine.trial_u, requires_grad=True),
                    wp.clone(engine.old_state) if self.history_types else None,
                    wp.clone(engine.tang21 if self.history_types else engine.tang81),
                )
            )
        engine.commit()
        return float(np.sum(self.load * engine.fint.numpy()))

    def backward(self, weights: np.ndarray) -> tuple[float, np.ndarray]:
        """Differentiate the force functional through all committed increments."""
        engine = self.engine
        total = wp.zeros_like(self.shape, requires_grad=False)
        derivative = 0.0
        carry = [wp.zeros(engine.n_elem, dtype=t) for t in self.history_types]
        for step, weight in zip(reversed(self.steps), reversed(weights), strict=True):
            # A fresh tape has no registered gradients to clear on its first pass.
            self.shape.grad.zero_()
            self.strength.grad.zero_()
            step.displacement.grad.zero_()
            local = Local(self, step)
            local.solve_transpose(step, float(weight), carry)
            wp.launch(accumulate, engine.n_elem, inputs=[total, self.shape.grad])
            derivative += float(self.strength.grad.numpy()[0])
            carry = [wp.clone(field.grad) for field in local.history]
        return derivative, scatter(total.numpy(), self.cells, engine.n_nodes).reshape(
            -1, 3
        )


class Local:
    """Rebuild one tape and let the transpose of gather sum nodal contributions."""

    def __init__(self, model: Resident, step: Snapshot) -> None:
        self.engine = model.engine
        count = self.engine.n_elem
        self.load = wp.array(model.load, dtype=Vector)
        self.history = [
            wp.empty(count, dtype=t, requires_grad=True) for t in model.history_types
        ]
        if step.initial is not None:
            wp.launch(unpack, count, inputs=[step.initial], outputs=self.history[:2])
            for start, field in zip((8, 14), self.history[2:], strict=False):
                wp.launch(
                    backstrain, count, inputs=[step.initial, start], outputs=[field]
                )
        motion = wp.empty_like(model.shape, requires_grad=True)
        self.outputs = [
            wp.empty(count, dtype=t, requires_grad=True)
            for t in (Matrix, *model.history_types)
        ]
        flags = [wp.zeros(1, dtype=wp.int32)] if model.replay is epcha else []
        with wp.Tape() as self.tape:
            wp.launch(
                gather,
                count,
                inputs=[self.engine.cells, step.displacement],
                outputs=[motion],
            )
            wp.launch(
                model.replay,
                count,
                inputs=[model.shape, motion, model.strength, *self.history],
                outputs=[*self.outputs, *flags],
            )
        if flags and flags[0].numpy()[0]:
            msg = "Chaboche replay exceeded its static iteration budget"
            raise RuntimeError(msg)

    def solve_transpose(
        self, step: Snapshot, weight: float, carry: list[wp.array[Any]]
    ) -> None:
        """Use tape products for the exact nonsymmetric Chaboche transpose."""
        engine = self.engine
        estimate = wp.zeros_like(self.load)
        self.reverse(weight, carry, estimate)
        scale = 0.0
        for iteration in range(12):
            wp.launch(
                restrict,
                engine.n_nodes,
                inputs=[step.displacement.grad, engine.free, engine.rhs],
            )
            if engine.law_name == "EPCHA":
                norm = float(np.linalg.norm(engine.rhs.numpy()))
                if iteration == 0:
                    scale = norm
                if norm <= 1.0e-9 * scale:
                    return
            engine.solve_adjoint_correction(step.tangent)
            wp.launch(add_solution, engine.n_nodes, inputs=[estimate, engine.du])
            self.reverse(weight, carry, estimate)
            if engine.law_name != "EPCHA":
                return
        msg = "Chaboche transpose iteration did not converge"
        raise RuntimeError(msg)

    def reverse(
        self, weight: float, carry: list[wp.array[Any]], correction: wp.array[Any]
    ) -> None:
        """Seed the force with the direct load weight minus the equilibrium adjoint."""
        self.tape.zero()
        engine = self.engine
        seed = wp.empty_like(self.load)
        wp.launch(
            seed_force,
            engine.n_nodes,
            inputs=[self.load, weight, correction],
            outputs=[seed],
        )
        force = wp.empty_like(self.outputs[0], requires_grad=False)
        wp.launch(gather, engine.n_elem, inputs=[engine.cells, seed], outputs=[force])
        self.tape.backward(grads=dict(zip(self.outputs, [force, *carry], strict=True)))


def solve(  # ruff: ignore[too-many-parameters] - Keep material and precision keyword-only.
    mesh: fd.Mesh,
    depths: np.ndarray,
    strength: float,
    weights: np.ndarray | None,
    *,
    law: str = "EPICP",
    mixed: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return reactions and derivatives w.r.t. yield (NEOHC shear) and coordinates."""
    if depths.ndim != 1 or not depths.size or not np.isfinite(depths).all():
        msg = "Expected a finite nonempty vector of prescribed depths"
        raise ValueError(msg)
    if weights is not None and (
        weights.shape != depths.shape or not np.isfinite(weights).all()
    ):
        msg = "Provide one finite reaction weight per load step"
        raise ValueError(msg)
    if not np.isfinite(strength) or strength <= 0:
        msg = "Material parameter must be positive and finite"
        raise ValueError(msg)
    with wp.ScopedDevice("cuda:0"):
        model = Resident(mesh, strength, law=law, mixed=mixed)
        reactions = np.array([
            model.advance(depth, save=weights is not None) for depth in depths
        ])
        if weights is None:
            return reactions, 0.0, np.zeros_like(mesh.nodes)
        derivative, gradient = model.backward(weights)
        return reactions, derivative, gradient
