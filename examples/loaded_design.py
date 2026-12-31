"""One-way deformation-to-flow coupling for connected periodic cells."""

import argparse
import logging
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import fedoo as fd
import meshers
import numpy as np
from scipy.sparse.linalg import spsolve

from examples import multiload as ml
from examples import periodic_topology as pt
from examples.design import (
    Limits,
    Transport,
    Trial,
    moduli,
    search,
    strongest_retention,
)
from examples.flow_design import HydraulicReplay, improve
from examples.level_set import Sheet
from examples.mesh_jobs import schedule
from examples.nucleation import DIAMETER, stiffness
from examples.pore_fem import AXES, Harmonic, Pores, Solve, TetGrid
from examples.pore_motion import Motion
from examples.porosity import connected_samples, connected_surface
from examples.tet_motion import RemeshRequiredError, TetMotion

LOGGER = logging.getLogger(__name__)
ENDPOINTS = 2


def mechanics(
    mesh: fd.Mesh, elastic: ml.ElasticFields | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Measure stresses and accepted periodic fluctuations in physical node order."""
    labels = ml.labels_for(mesh)
    paths = []
    stress = []
    for i in AXES:
        predictor = None if elastic is None else -ml.DEPTHS[0] * elastic.fields[i]
        result = ml.load_path(mesh, i, record=True, predictor=predictor)
        stress.append(-result["macro_stress"][:, i])
        paths.append(result["fluctuation_history"].transpose(0, 2, 1)[:, labels])
    return np.stack(stress), np.stack(paths)


def _coupled_fields(
    sheet: Sheet, fluid: Pores, elastic: ml.ElasticFields | None, *, parallel: bool
) -> tuple[np.ndarray, np.ndarray, Motion, Harmonic]:
    """Prepare the reference pore mesh independently of the solid GPU solve."""

    def prepare() -> tuple[Motion, Harmonic]:
        return Motion(_tet_grid(sheet), fluid), fluid.harmonic()

    # Only the lift needs the accepted displacements. The reference wall
    # projection and Laplacian are CPU work independent of all three loads.
    if not parallel:
        stress, path = mechanics(sheet.mesh, elastic)
        motion, system = prepare()
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(prepare)
            stress, path = mechanics(sheet.mesh, elastic)
            motion, system = pending.result()
    return stress, path, motion, system


def pores(field: np.ndarray, n: int, model: type[Pores] = Pores) -> Pores:
    """Count components after periodic pairing, since cuts can split a channel."""
    mesh = pt.mesh_field(-field, n, expected_components=None).mesh
    return model(TetGrid(mesh.nodes, np.asarray(mesh.elements)))


def track(
    motion: Motion,
    fluctuation: np.ndarray,
    solve: Solve = spsolve,
    *,
    system: Harmonic | None = None,
) -> tuple[Transport, np.ndarray]:
    """Solve Stokes at equilibrium after each independent J2 increment."""
    extended = motion.lift(fluctuation, system)
    fluid = motion.fluid
    baseline = fluid.permeability(fluid.grid.nodes, 1.0, solve)
    loaded, defects = _track_loaded(motion, fluctuation, extended, solve)
    return Transport(baseline, loaded), defects


def _keep_minima(
    minima: np.ndarray,
    limiting: list[np.ndarray],
    tensor: np.ndarray,
    fields: np.ndarray,
) -> None:
    """Keep only the first minimizing solution for each pressure direction."""
    improved = np.flatnonzero(tensor.diagonal() < minima)
    if improved.size:
        saved = fields.copy()
        for direction in improved:
            minima[direction] = tensor[direction, direction]
            limiting[direction] = saved


def track_with_replay(
    motion: Motion,
    fluctuation: np.ndarray,
    solve: Solve = spsolve,
    *,
    system: Harmonic | None = None,
) -> tuple[Transport, np.ndarray, HydraulicReplay]:
    """Retain the first minimum per axis, matching argmin in the gradient pass."""
    fluid = motion.fluid
    system = system or fluid.harmonic()
    extended = motion.lift(fluctuation, system)
    baseline, unloaded = fluid.response(fluid.grid.nodes, 1.0, solve)
    # A solver can overwrite its output buffer on the next call.
    unloaded = unloaded.copy()
    limiting = [unloaded] * 3
    loaded, defects = _track_loaded(motion, fluctuation, extended, solve, limiting)
    replay = HydraulicReplay(motion, system, unloaded, tuple(limiting))
    return Transport(baseline, loaded), defects, replay


def _track_loaded(
    motion: Motion,
    fluctuation: np.ndarray,
    extended: np.ndarray,
    solve: Solve,
    limiting: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Only keep velocity and pressure fields when a shape step follows."""
    fluid = motion.fluid
    minima = np.full(3, np.inf)
    loaded = np.empty((3, len(ml.DEPTHS), 3, 3))
    defects = np.empty(loaded.shape[:2])
    for axis in AXES:
        for index, depth in enumerate(ml.DEPTHS):
            scale = np.ones(3)
            scale[axis] -= depth
            nodes = fluid.grid.nodes * scale + extended[axis, index]
            solid = motion.solid.nodes * scale + fluctuation[axis, index]
            defects[axis, index] = motion.closure(solid, nodes, 1 - depth)
            tensor, fields = fluid.response(nodes, 1 - depth, solve)
            loaded[axis, index] = tensor
            if limiting is not None:
                _keep_minima(minima, limiting, tensor, fields)
    return loaded, defects


@dataclass
class Measurement:
    """An evaluated periodic solid with all nine deformed flow states."""

    sheet: Sheet
    tensor: np.ndarray
    stress: np.ndarray
    flow: Transport
    closure: np.ndarray
    solid_cells: int
    fluid_cells: int
    motion: Motion
    fluctuation: np.ndarray
    replay: HydraulicReplay | None = None
    elastic: ml.ElasticFields | None = None
    fine: Sheet | None = None
    fine_cells: int | None = None
    reused: bool = False
    quadratic_ratios: np.ndarray | None = None

    @property
    def trial(self) -> Trial:
        """Only the coefficients and objectives cross into the search."""
        return Trial(
            self.sheet.design, float(ml.WEIGHTS @ self.stress[:, -1]), self.flow
        )

    def stiffness_slack(self, limits: Limits) -> np.ndarray:
        """Return the log surplus shared by both displacement orders."""
        selected = list(limits.protected)
        ratios = moduli(self.tensor)[selected] / moduli(limits.tensor)[selected]
        if self.quadratic_ratios is not None:
            ratios = np.minimum(ratios, self.quadratic_ratios[selected])
        return np.log(ratios) - np.log1p(limits.margin)

    def save(self, path: Path) -> None:
        """Preserve the accepted design and the individual load measurements."""
        extra = {}
        if self.quadratic_ratios is not None:
            extra["quadratic_ratios"] = self.quadratic_ratios
        np.savez(
            path,
            allow_pickle=False,
            field=self.sheet.design,
            volume=self.sheet.volume,
            tensor=self.tensor,
            stress=self.stress,
            compression=ml.DEPTHS,
            weights=ml.WEIGHTS,
            darcy=self.flow.unloaded,
            loaded=self.flow.loaded,
            closure=self.closure,
            solid_cells=self.solid_cells,
            fluid_cells=self.fluid_cells,
            **extra,
        )


def _tet_grid(sheet: Sheet) -> TetGrid:
    return TetGrid(sheet.mesh.nodes, np.asarray(sheet.mesh.elements))


def screened_tensor(sheet: Sheet, limits: Limits) -> np.ndarray | None:
    """Test the volume, network, wall and elastic floors on the same solid mesh."""
    tensor, _, _ = _screened_fields(sheet, limits, retain=False)
    return tensor


def _lattice_euler(field: np.ndarray) -> int | None:
    """Check the spline independently of either fitted mesh."""
    samples = connected_samples(field)
    if samples is None:
        return None
    solid = samples < 0
    return pt.euler(solid) if pt.wall_fits(solid, DIAMETER) else None


def checked_euler(sheet: Sheet, expected_euler: int | None = None) -> int | None:
    """Check wall thickness, connectivity and agreement with the spline lattice."""
    if expected_euler is None:
        expected_euler = _lattice_euler(sheet.design)
    if expected_euler is None:
        return None
    cell = pt.PeriodicCell(sheet.mesh)
    if not connected_surface(cell) or cell.euler() != expected_euler:
        return None
    return expected_euler


def _screened_fields(
    sheet: Sheet, limits: Limits, *, retain: bool, expected_euler: int | None = None
) -> tuple[np.ndarray | None, ml.ElasticFields | None, int | None]:
    if sheet.volume > limits.volume:
        return None, None, None
    expected_euler = checked_euler(sheet, expected_euler)
    if expected_euler is None:
        return None, None, None
    elastic = ml.ElasticFields(sheet.mesh) if retain else None
    tensor = stiffness(sheet.mesh) if elastic is None else elastic.tensor
    if not limits.accepts(sheet.volume, tensor):
        return None, None, None
    return tensor, elastic, expected_euler


def quadratic_moduli(sheet: Sheet) -> np.ndarray:
    """Use the independent CPU solver only for the optional acceptance check."""
    from examples.gyroid.check_linear import stiffness as independent_stiffness  # ruff: ignore[import-outside-top-level] - Keep scikit-fem optional.

    mesh = sheet.mesh
    tensor = independent_stiffness(
        mesh.nodes, np.asarray(mesh.elements), quadratic=True
    )
    np.linalg.cholesky((tensor + tensor.T) / 2)
    return moduli(tensor)


@dataclass
class Study:
    """Fedoo and Meshers adapter for the retention search."""

    reference: ml.Design
    cells: int
    fluid_cells: int
    solve: Solve = spsolve
    pore_model: type[Pores] = Pores
    verify_cells: int | None = None
    retain_fields: bool = True
    mesh_pool: ProcessPoolExecutor | None = None
    # Only the main solid uses this factory. Workers stay independent of CUDA.
    spline_factory: pt.SplineFactory | None = None
    reuse_tets: bool = False
    stiffness_margin: float | None = None

    def __post_init__(self) -> None:
        if self.reference.protected != ml.WITH_SHEAR:
            msg = "Expected five stiffness limits"
            raise ValueError(msg)
        reference = self.reference.sheet
        margin = self.stiffness_margin or 0.0
        self.limits = Limits(
            reference.volume, self.reference.tensor, ml.WITH_SHEAR, margin
        )
        self.quadratic_reference: np.ndarray | None = None
        if self.verify_cells is not None:
            if self.verify_cells <= self.cells:
                msg = "Verification needs a finer solid mesh"
                raise ValueError(msg)
            # Keep the physical level set fixed. Refitting either volume
            # would compare different geometries on the two grids.
            ref = pt.mesh_field(self.reference.sheet.design, self.verify_cells)
            self.verification = Limits(
                ref.volume, stiffness(ref.mesh), ml.WITH_SHEAR, margin
            )

    def verify(self, result: Measurement) -> bool:
        """Check the five floors again on a fresh mesh with quadratic displacements."""
        if result.reused or result.solid_cells != self.cells:
            msg = "Verification requires a fresh solid at the search resolution"
            raise ValueError(msg)
        if self.stiffness_margin is None:
            return True
        if self.quadratic_reference is None:
            LOGGER.info("Quadratic stiffness of the reference")
            self.quadratic_reference = quadratic_moduli(self.reference.sheet)
        LOGGER.info("Quadratic stiffness of the candidate")
        ratios = quadratic_moduli(result.sheet) / self.quadratic_reference
        result.quadratic_ratios = ratios
        accepted = bool(
            np.all(ratios[list(ml.WITH_SHEAR)] >= 1 + self.stiffness_margin)
        )
        LOGGER.info(
            "Quadratic margins in %%   Ex Ey Gxy Gxz Gyz   %s   %s",
            np.round(100 * (ratios[list(ml.WITH_SHEAR)] - 1), 5),
            "pass" if accepted else "reject",
        )
        return accepted

    def measure(self, sheet: Sheet | np.ndarray) -> Measurement | None:
        """Measure a fitted field or reuse the coarse mesh from volume fitting."""
        field = sheet.design if isinstance(sheet, Sheet) else sheet
        with ExitStack() as tasks:
            fine = None
            if self.verify_cells is not None:
                fine = schedule(self.mesh_pool, tasks, field, self.verify_cells, 1)
            fluid = schedule(self.mesh_pool, tasks, -field, self.fluid_cells, None)
            # The first idle mesh worker can check both lattices while the
            # parent finishes meshing. Only a scalar crosses the process boundary.
            lattice = None
            if self.mesh_pool is not None and not isinstance(sheet, Sheet):
                lattice = self.mesh_pool.submit(_lattice_euler, field.copy())
                tasks.callback(lattice.cancel)
            if not isinstance(sheet, Sheet):
                sheet = pt.mesh_field(
                    field, self.cells, spline_factory=self.spline_factory
                )
            expected = None
            if lattice is not None:
                expected = lattice.result()
                if expected is None:
                    return None
            return self._measure(
                sheet, fine, lambda: self.pore_model(_tet_grid(fluid())), expected
            )

    def _measure(
        self,
        sheet: Sheet,
        verification: Callable[[], Sheet] | None,
        build_pores: Callable[[], Pores],
        expected: int | None,
    ) -> Measurement | None:
        # On large meshes reuse the unit-strain solves even for a forward
        # trial. Only an adjoint needs the fields after the plastic paths.
        tensor, elastic, characteristic = _screened_fields(
            sheet,
            self.limits,
            retain=self.retain_fields or bool(ml.grid_for(sheet.mesh)),
            expected_euler=expected,
        )
        if tensor is None:
            return None
        fine = None
        if verification is not None:
            try:
                fine = verification()
            except meshers.MeshingError as error:
                LOGGER.info("Rejected verification mesh %s", error)
                return None
            # Only the spline lattice is shared. Check both fitted surfaces,
            # mesh Euler counts, volumes and stiffness tensors independently.
            if not np.array_equal(fine.design, sheet.design):
                msg = "Verification requires the same spline coefficients"
                raise ValueError(msg)
            checked, _, _ = _screened_fields(
                fine, self.verification, retain=False, expected_euler=characteristic
            )
            if checked is None:
                LOGGER.info("Rejected at solid resolution %d", self.verify_cells)
                return None
        fluid = build_pores()
        if fluid.networks != 1:
            msg = "Pore discretization does not resolve the connected network"
            raise ValueError(msg)

        stress, path, motion, system = _coupled_fields(
            sheet, fluid, elastic, parallel=self.mesh_pool is not None
        )
        if self.retain_fields:
            flow, defects, replay = track_with_replay(
                motion, path, self.solve, system=system
            )
        else:
            flow, defects = track(motion, path, self.solve, system=system)
            replay = None
        return Measurement(
            sheet,
            tensor,
            stress,
            flow,
            defects,
            self.cells,
            self.fluid_cells,
            motion,
            path,
            replay,
            elastic if self.retain_fields else None,
            fine,
            self.verify_cells,
        )

    def preview(self, field: np.ndarray, anchor: Measurement) -> Measurement | None:
        """Screen a proposal on the last accepted meshes, with fresh fallback."""
        resolution = anchor.solid_cells, anchor.fluid_cells, anchor.fine_cells
        if (
            anchor.reused
            or type(anchor.motion.fluid) is not self.pore_model
            or resolution != (self.cells, self.fluid_cells, self.verify_cells)
        ):
            return self.evaluate(field)
        source = anchor.sheet.design
        motion = anchor.motion
        solid = TetMotion(source, motion.solid, motion.skin)

        def verify() -> Sheet:
            if anchor.fine is None:
                raise RemeshRequiredError
            grid = _tet_grid(anchor.fine)
            return TetMotion(source, grid, np.unique(grid.interface())).build(
                sheet.design
            )

        def pores() -> Pores:
            fluid = motion.fluid
            moved = TetMotion(-source, fluid.grid, fluid.skin).build(-sheet.design)
            model = fluid.moved(moved.mesh.nodes)
            if model is None:
                raise RemeshRequiredError
            return model

        try:
            fitted = pt.fit_volume(
                field, self.reference.sheet.volume, DIAMETER, solid.build
            )
            if fitted is None:
                return self.evaluate(field, anchor=anchor)
            sheet = fitted
            trial = self._measure(
                sheet, verify if self.verify_cells is not None else None, pores, None
            )
        except RemeshRequiredError:
            LOGGER.info("Rebuilding meshes after failed tetrahedron motion")
        else:
            if trial is not None:
                trial.reused = True
                return trial
        # A failed screen may mean the topology or a stiffness floor changed.
        return self.evaluate(field, anchor=anchor)

    def evaluate(
        self, field: np.ndarray, *, anchor: Measurement | None = None
    ) -> Measurement | None:
        """Refit a proposed level set to the reference volume."""

        def build(shifted: np.ndarray) -> Sheet:
            return pt.mesh_field(
                shifted, self.cells, spline_factory=self.spline_factory
            )

        sheet = pt.fit_volume(
            field,
            self.reference.sheet.volume,
            DIAMETER,
            build,
            anchor=None if anchor is None else (anchor.sheet, anchor.motion.faces),
        )
        return None if sheet is None else self.measure(sheet)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "designs",
        nargs="+",
        type=Path,
        help="Fitted candidate NPZ files, excluding the reference",
    )
    parser.add_argument("--cells", type=int, default=24)
    parser.add_argument("--fluid-cells", type=int, default=16)
    parser.add_argument(
        "--verify-cells",
        type=int,
        help="Recheck geometry and stiffness limits on a finer solid mesh",
    )
    search_mode = parser.add_mutually_exclusive_group()
    search_mode.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Blend the first two fields around the gyroid compression target",
    )
    search_mode.add_argument(
        "--shape-steps",
        type=int,
        default=0,
        help="Optimize all periodic spline coefficients of one fitted design",
    )
    parser.add_argument("--output", type=Path, required=True)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--gpu-flow",
        action="store_true",
        help="Assemble Stokes on CUDA and solve the three pressure gradients together",
    )
    backend.add_argument(
        "--pardiso", action="store_true", help="Use the optional CPU dependency group"
    )
    args = parser.parse_args()
    if args.verify_cells is not None and args.verify_cells <= args.cells:
        parser.error("--verify-cells must exceed --cells")
    if args.steps < 0 or (args.steps and len(args.designs) < ENDPOINTS):
        parser.error("Use two endpoints for a positive number of search steps")
    if args.shape_steps < 0 or (args.shape_steps and len(args.designs) != 1):
        parser.error("Use one starting design for a positive number of shape steps")
    return args


def _study(args: argparse.Namespace) -> Study:
    fd.ModelingSpace("3D")
    reference = ml.remesh(pt.initial(), args.cells, 0.39, ml.WITH_SHEAR)
    study = Study(
        reference,
        args.cells,
        args.fluid_cells,
        verify_cells=args.verify_cells,
        retain_fields=bool(args.shape_steps),
    )
    if args.pardiso:
        # Keep the optional x86 solver out of the default SciPy path.
        from pypardiso import spsolve as pardiso  # ruff: ignore[import-outside-top-level]

        study.solve = pardiso
    if args.gpu_flow:
        # Import CUDA kernels only when the device solver is requested.
        from examples.pore_assembly import WarpPores  # ruff: ignore[import-outside-top-level]
        from examples.pore_gpu import WarpMinres  # ruff: ignore[import-outside-top-level]

        study.solve = WarpMinres()
        study.pore_model = WarpPores
    return study


def main() -> None:
    """Compare fitted candidates or optimize the connected pore geometry."""
    args = _arguments()
    study = _study(args)
    reference = study.reference
    args.output.mkdir(parents=True, exist_ok=True)
    trials = []

    def record(result: Measurement) -> Trial:
        trial = result.trial
        result.save(args.output / f"trial-{len(trials)}.npz")
        LOGGER.info(
            "Trial %d, stress %.6f MPa, minimum retention %.6f, minimum K/L² %s",
            len(trials),
            trial.stress,
            trial.flow.worst,
            trial.flow.capacity,
        )
        trials.append(trial)
        return trial

    for path in args.designs:
        with np.load(path, allow_pickle=False) as data:
            sheet = pt.mesh_field(data["field"], args.cells)
        measured = study.measure(sheet)
        if measured is None:
            msg = f"{path} failed the design constraints"
            raise ValueError(msg)
        record(measured)
        if args.shape_steps:
            for improved in improve(study, measured, args.shape_steps):
                record(improved)
    if args.steps:

        def evaluate(field: np.ndarray) -> Trial | None:
            measurement = study.evaluate(field)
            return None if measurement is None else record(measurement)

        search(trials[0], trials[1], reference.objective, evaluate, args.steps)
    for floor in (0.0, reference.objective):
        if any(t.stress >= floor for t in trials):
            best = strongest_retention(trials, floor)
            index = next(i for i, t in enumerate(trials) if t is best)
            LOGGER.info(
                "Best above %.6f MPa (inclusive) is trial %d at %.4f%% retention",
                floor,
                index,
                100 * best.flow.worst,
            )
        else:
            LOGGER.info("No trial reaches %.6f MPa", floor)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
