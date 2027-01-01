"""Record the field histories used in the documentation, before rendering."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import fedoo as fd
import numpy as np
import simcoon_warp as sw

from examples import fields
from examples.simcoon_chaboche import PROPS, reversal

if TYPE_CHECKING:
    from pathlib import Path

    from examples.level_set import Sheet

PALETTE = [
    [68, 1, 84],
    [71, 44, 122],
    [59, 82, 139],
    [44, 114, 142],
    [33, 145, 140],
    [40, 174, 128],
    [94, 201, 98],
    [173, 220, 48],
    [253, 231, 37],
]


def chaboche(output: Path) -> None:
    """Collect shear reactions and average the eight integration points per Hex8."""
    steps = 128
    law = fd.constitutivelaw.Simcoon(
        "EPCHA", PROPS, tangent_mode=2, umat=sw.SubsteppedChaboche(0.004)
    )
    problem = reversal(law, 17)
    problem.set_nr_criterion("Force")
    mesh = problem.assembly.mesh
    xyz = np.asarray(mesh.nodes)[:, :3].copy()
    cells = np.array(mesh.elements)
    top = mesh.node_sets["top"]
    disps = [np.zeros_like(xyz)]
    fractions = [np.zeros(len(cells))]
    forces = [np.zeros(3)]
    peaks = [0.0]

    def record(*_args: object) -> None:
        disp = problem.get_disp().T.copy()
        p = np.asarray(problem.assembly.sv["Statev"])[1].reshape(8, -1)
        np.testing.assert_array_less(-1e-10, p)
        np.testing.assert_allclose(disp[mesh.node_sets["bottom"]], 0, atol=1e-12)
        np.testing.assert_allclose(disp[top] - disp[top[0]], 0, atol=1e-12)
        disps.append(disp)
        fractions.append(p.mean(axis=0))
        peaks.append(p.max())
        forces.append(problem.get_ext_forces().reshape(3, -1)[:, top].sum(axis=1))
        logging.getLogger(__name__).info("Step %d/%d", len(disps) - 1, steps)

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
    np.testing.assert_equal(len(disps), steps + 1)
    u = np.array(disps)
    np.testing.assert_allclose(
        u[::32, top[0], :2],
        [[0, 0], [0.012, 0], [0.012, 0.008], [-0.012, 0], [0, -0.008]],
        atol=1.0e-11,
    )
    np.testing.assert_array_less(-1e-10, np.diff(fractions, axis=0))
    np.savez(
        output,
        frames=steps + 1,
        fps=16,
        palette=PALETTE,
        scale=18,
        cap=0.041,
        nodes=xyz,
        cells=cells,
        displacement=u,
        plastic=fractions,
        load=u[:, top[0], :2],
        force=forces,
        peak=peaks,
    )


def shape(output: Path) -> None:
    """Save only accepted, unloaded geometries and their measured reactions."""
    from examples.resident_shape import optimize

    history: list[tuple[np.ndarray, float]] = []
    mesh = optimize(12, 3, 7, history=history)
    nodes = np.stack([xyz for xyz, _ in history])
    force = np.array([reaction for _, reaction in history])
    np.testing.assert_array_less(0.0, np.diff(force))
    np.testing.assert_array_equal(nodes[-1], mesh.nodes)
    fixed = (np.isclose(nodes[0], 0) | np.isclose(nodes[0], 1)).any(axis=1)
    np.testing.assert_array_equal(np.diff(nodes[:, fixed], axis=0), 0.0)
    # Interpolate coordinates for playback only. Each integer is one verified design.
    intervals = 14
    np.savez(
        output,
        nodes=nodes,
        cells=mesh.elements,
        force=force,
        palette=PALETTE[2:],
        cap=np.linalg.norm(nodes - nodes[0], axis=2).max(),
        frames=1 + intervals * (len(nodes) - 1),
        intervals=intervals,
        fps=20,
    )


def gradient(output: Path) -> None:
    """Sample the fixed-mass path from uniform density to the optimum."""
    from examples.graded_gyroid import Gyroid, optimize

    initial, best, optimum = optimize()
    model = Gyroid()
    contrast = optimum * (1 - np.cos(np.linspace(0, np.pi, 91))) / 2
    density = 0.65 + contrast[:, None] * model.direction
    stiffness, derivative = np.array([model.evaluate(c) for c in contrast]).T
    np.testing.assert_allclose(stiffness[[0, -1]], [initial, best], rtol=1e-8)
    # Convert dK/d(contrast) to dK/d(upper density) along the mass constraint.
    slope = derivative / model.direction[1]
    check = np.gradient(stiffness, density[:, 1], edge_order=2)
    np.testing.assert_allclose(check, slope, atol=1e-3 * abs(slope[0]))
    beyond = np.linspace(optimum, -0.29, 22)
    extension = np.array([
        (0.65 + c * model.direction[1], model.evaluate(c)[0]) for c in beyond
    ])
    np.savez(
        output,
        frames=len(contrast),
        fps=15,
        nodes=model.nodes,
        cells=model.cells,
        lower=model.lower,
        palette=PALETTE,
        limits=[0.54, 0.78],
        history=np.column_stack((density, stiffness, slope)),
        extension=extension,
    )


def remesh(output: Path) -> None:
    """Archive each accepted mesh separately and verify the change in topology."""
    from examples.periodic_topology import optimize

    fd.ModelingSpace("3D")
    history = []
    optimize(16, 5, "EPICP", 0.06, history=history)
    save_remesh(output, history)


def save_remesh(output: Path, history: list[tuple[Sheet, float]]) -> None:
    """Check the periodic solid on a second grid before exporting its meshes."""
    from examples.periodic_topology import euler, mesh_euler, raster, seed

    arrays = {}
    counts = []
    for index, (sheet, _) in enumerate(history):
        arrays[f"nodes_{index}"] = sheet.mesh.nodes
        arrays[f"cells_{index}"] = sheet.mesh.elements
        arrays[f"field_{index}"] = sheet.design
        characteristic = mesh_euler(sheet.mesh)
        np.testing.assert_equal(characteristic, euler(raster(sheet.design, 128) < 0))
        counts.append((sheet.mesh.n_elements, sheet.volume, characteristic))
    force = np.array([reaction for _, reaction in history])
    np.testing.assert_array_less(0.0, np.diff(force))
    if len(counts) <= 1 or counts[0][2] == counts[1][2]:
        msg = "The proposed bridge did not change the periodic topology"
        raise RuntimeError(msg)
    # Volume fitting may shift the seed by a constant. A rejected seed must
    # never give the first accepted surface update the bridge caption.
    shift = history[1][0].design - seed(history[0][0].design)
    np.testing.assert_allclose(shift, shift.flat[0], atol=1e-14, rtol=0)
    intervals = 24
    np.savez(
        output,
        force=force,
        metrics=counts,
        frames=intervals * len(history),
        intervals=intervals,
        fps=18,
        allow_pickle=False,
        **arrays,
    )


def topology(output: Path) -> None:
    """Rebuild the two saved designs at 28 subdivisions without rerunning the search."""
    from examples.gyroid.compare import DATA
    from examples.periodic_topology import mesh_field

    fd.ModelingSpace("3D")
    arrays = {}
    for key in ("reference", "reserve"):
        with np.load(DATA / f"{key}.npz") as saved:
            mesh = mesh_field(saved["field"], 28).mesh
        arrays[key + "_nodes"] = mesh.nodes
        arrays[key + "_cells"] = mesh.elements
    np.savez(output, frames=85, fps=15, allow_pickle=False, **arrays)


def pore_slice(field: np.ndarray, center: np.ndarray) -> tuple[int, np.ndarray]:
    """Colour a horizontal slice by connected components of the 3D periodic void."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    from examples.periodic_topology import phase_samples
    from examples.porosity import pore_patches

    size = 128
    patches, count, seams = pore_patches(phase_samples(field, size) > 0)
    links = csr_matrix(
        (np.ones(len(seams)), (seams[:, 0], seams[:, 1])), shape=(count, count)
    )
    networks, labels = connected_components(links, directed=False)
    x, y, z = np.rint(center * size).astype(int)
    section = np.r_[0, labels + 1][patches[:, :, z]]
    half = size // 2
    return networks, np.roll(section, (half - x, half - y), axis=(0, 1)).T[::-1]


def save_pores(output: Path) -> None:
    """Archive each remesh and its pore labels at the chosen opening."""
    from examples.pore_nucleation import optimize

    fd.ModelingSpace("3D")
    center, designs = optimize()
    arrays = {}
    slices = []
    metrics = []
    for index, design in enumerate(designs):
        sheet = design.sheet
        count, section = pore_slice(sheet.design, center)
        np.testing.assert_equal(count, 1 if index else 2)
        arrays[f"nodes_{index}"] = sheet.mesh.nodes
        arrays[f"cells_{index}"] = sheet.mesh.elements
        arrays[f"field_{index}"] = sheet.design
        slices.append(section)
        metrics.append((sheet.mesh.n_elements, sheet.volume, design.objective))
        logging.getLogger(__name__).info("Step %d: %s", index, metrics[-1])
    intervals = 30
    np.savez(
        output,
        metrics=metrics,
        slices=slices,
        center=center,
        frames=intervals * len(designs),
        intervals=intervals,
        fps=18,
        allow_pickle=False,
        **arrays,
    )


def record(case: str, output: Path) -> None:
    """Run the same load path, quadrature and material as the example."""
    if case == "pareto":
        from .coupled import save_pareto

        save_pareto(output, np.array(PALETTE))
    elif case == "coupled":
        from .coupled import save_coupled

        save_coupled(output, np.array(PALETTE))
    elif case == "flow":
        from .flow import save_flow

        save_flow(output, np.array(PALETTE))
    elif case == "pores":
        save_pores(output)
    elif case == "remesh":
        remesh(output)
    elif case == "shape":
        shape(output)
    elif case == "gradient":
        gradient(output)
    elif case == "chaboche":
        chaboche(output)
    elif case == "topology":
        topology(output)
    else:
        plate = case == "plate"
        mesh = fields.plate() if plate else fields.gyroid()
        displacement, plastic = fields.solve(mesh, 48)
        top = mesh.node_sets["right" if plate else "top"]
        np.savez(
            output,
            frames=49,
            fps=10,
            nodes=mesh.nodes,
            cells=mesh.elements,
            displacement=displacement,
            plastic=plastic,
            load=displacement[:, top].mean(axis=1),
            scale=25 if plate else 15,
            cap=0.026 if plate else 0.04,
            palette=PALETTE,
        )
