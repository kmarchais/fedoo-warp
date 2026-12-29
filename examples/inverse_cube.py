"""Identify Young's modulus from a 3D compression reaction with Fedoo and Warp."""

import logging

import fedoo as fd
import numpy as np
import warp as wp
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

import fedoo_warp as fw


def stiffness(mesh: fd.Mesh, poisson: float) -> csr_matrix:
    """Assemble a unit-modulus stiffness in Fedoo's component-major order."""
    law = fd.constitutivelaw.ElasticIsotrop(1.0, poisson)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh)
    fd.problem.Linear(assembly)
    return csr_matrix(assembly.get_global_matrix())


@wp.kernel  # ty: ignore[dynamic-function-decorator-return]  # Warp JIT returns a kernel.
def energy(
    moduli: wp.array[wp.float64],
    quadratic: wp.array[wp.float64],
    result: wp.array[wp.float64],
) -> None:
    """Twice the strain energy at fixed displacements."""
    region = wp.tid()
    wp.atomic_add(result, 0, moduli[region] * quadratic[region])  # ty: ignore[invalid-argument-type]  # Warp device array overload.


class Compression:
    """Clamp the base and impose unit axial motion on the top surface."""

    def __init__(self, nodes: np.ndarray, matrices: list[csr_matrix]) -> None:
        self.matrices = matrices
        height = nodes[:, 2]
        bottom = np.isclose(height, height.min())
        top = np.isclose(height, height.max())
        self.free = ~np.concatenate([bottom, bottom, bottom | top])
        self.motion = np.zeros(3 * len(nodes))
        self.motion[2 * len(nodes) :][top] = -1.0

    def response(self, moduli: np.ndarray) -> tuple[float, np.ndarray]:
        """Return stiffness and dK_eff/dE by stationarity of the elastic energy."""
        if len(moduli) != len(self.matrices) or np.any(moduli <= 0):
            msg = "Provide one positive modulus per region"
            raise ValueError(msg)
        matrix = self.matrices[0] * moduli[0]
        for part, value in zip(self.matrices[1:], moduli[1:], strict=True):
            matrix += part * value
        free = self.free
        motion = self.motion.copy()
        motion[free] = fw.solve(matrix[free][:, free], -(matrix @ motion)[free])
        # u_free is stationary, so the du_free/dE term vanishes.
        terms = np.array([motion @ (part @ motion) for part in self.matrices])
        parameters = wp.array(
            moduli, dtype=wp.float64, requires_grad=True, device="cuda:0"
        )
        quadratic = wp.array(terms, dtype=wp.float64, device="cuda:0")
        value = wp.zeros(1, dtype=wp.float64, device="cuda:0", requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(
                energy,
                len(terms),
                inputs=[parameters, quadratic],
                outputs=[value],
                device="cuda:0",
            )
        tape.backward(value)
        reaction = self.motion @ (matrix @ motion)
        np.testing.assert_allclose(value.numpy(), reaction, rtol=1.0e-8)
        return float(reaction), parameters.grad.numpy().copy()


def identify() -> float:
    """Recover E from the analytical force E A |u| / L for a unit cube at nu=0."""
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=5, ny=5, nz=5, elm_type="hex8")
    cube = Compression(mesh.nodes, [stiffness(mesh, 0.0)])
    target = 210.0
    shortening = 0.001

    def loss(x: np.ndarray) -> tuple[float, np.ndarray]:
        force, gradient = cube.response(x)
        residual = shortening * force - target
        return residual**2 / 2, residual * shortening * gradient

    start = np.array([150000.0])
    difference = (loss(start + 1.0)[0] - loss(start - 1.0)[0]) / 2
    np.testing.assert_allclose(loss(start)[1], difference, rtol=1.0e-6)
    result = minimize(loss, start, jac=True, bounds=[(1.0, None)], tol=1.0e-10)
    np.testing.assert_allclose(result.x, 210000.0, rtol=1.0e-7)
    return float(result.x[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info("Identified E %.4f MPa", identify())
