"""Save converged J2 fields for a perforated plate or a compressed gyroid."""

import argparse
import logging
from pathlib import Path

import fedoo as fd
import numpy as np
import simcoon_warp as sw


def plate() -> fd.Mesh:
    """Stretch a 100 mm square with a 40 mm hole in plane strain."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.hole_plate_mesh(
        nr=25, nt=25, length=100, height=100, radius=20, elm_type="tri3"
    )
    if not isinstance(mesh, fd.Mesh):
        msg = "Expected a Fedoo mesh"
        raise TypeError(msg)
    return mesh


def gyroid() -> fd.Mesh:
    """Mesh one graded sheet in a unit cube. Only this case needs Meshers."""
    from examples.graded_gyroid import mesh_sheet  # ruff: ignore[import-outside-top-level]  # Optional mesh generator.

    fd.ModelingSpace("3D")
    nodes, cells = mesh_sheet(12)
    mesh = fd.Mesh(nodes, cells, "tet4")
    mesh.node_sets["bottom"] = np.flatnonzero(np.isclose(nodes[:, 2], 0))
    mesh.node_sets["top"] = np.flatnonzero(np.isclose(nodes[:, 2], 1))
    return mesh


def solve(mesh: fd.Mesh, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Record displacement and accumulated plastic strain at every accepted load."""
    # E (MPa), Poisson ratio, thermal expansion, yield stress (MPa), H (MPa), exponent.
    props = [210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0]
    law = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2, umat=sw.umat)
    form = fd.weakform.StressEquilibrium(law)
    points = 1 if mesh.elm_type == "tri3" else 4
    problem = fd.problem.NonLinear(fd.Assembly.create(form, mesh, n_elm_gp=points))
    sets = mesh.node_sets
    if mesh.elm_type == "tri3":
        problem.bc.add("Dirichlet", sets["left"], "Disp", 0.0)
        problem.bc.add("Dirichlet", sets["right"], "DispX", 0.3)
    else:
        problem.bc.add("Dirichlet", sets["bottom"], "Disp", 0.0)
        problem.bc.add("Dirichlet", sets["top"], "Disp", [0.0, 0.0, -0.006])

    # The initial frame is unloaded. Copy history before the next trial reuses it.
    displacement = [np.zeros_like(mesh.nodes)]
    plastic = [np.zeros(mesh.n_elements)]

    def record(*_args: object) -> None:
        displacement.append(problem.get_disp().T.copy())
        # Fedoo stores all elements for each quadrature point in sequence.
        strain = np.asarray(problem.assembly.sv["Statev"])[1]
        plastic.append(strain.reshape(points, mesh.n_elements).mean(axis=0))
        logging.getLogger(__name__).info("Step %d/%d", len(plastic) - 1, steps)

    problem.set_nr_criterion("Force")
    problem.nlsolve(
        dt=1 / steps,
        tmax=1.0,
        tol_nr=1e-8,
        max_subiter=30,
        update_dt=False,
        increment_solver="wp_newton",
        callback=record,
        print_info=0,
    )
    return np.stack(displacement), np.stack(plastic)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("plate", "gyroid"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=48)
    args = parser.parse_args()
    if args.steps < 1 or args.output.exists():
        parser.error("Choose a positive step count and a new output file")
    model = plate() if args.case == "plate" else gyroid()
    u, p = solve(model, args.steps)
    with args.output.open("xb") as stream:
        np.savez(
            stream, nodes=model.nodes, cells=model.elements, displacement=u, plastic=p
        )
