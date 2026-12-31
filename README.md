# fedoo-warp

Build the mesh, material, loads and boundary conditions in Fedoo. Choose a Warp solver on the same Fedoo problem. Fedoo controls the load steps and provides the results.

[Documentation](docs/index.md) · [Gyroid example](examples/gyroid/README.md) · [Numerical validation](docs/validation.md)

Build the documentation locally with `uvx zensical@0.1.8 build --strict`. Open `site/index.html` to read it. Zensical is only needed to build the site.

## Linear problems with stock Fedoo

Install from this checkout with `uv pip install .`. For a real symmetric positive definite system, select the solver before calling `solve`.

```python
import fedoo_warp as fw

problem.set_solver(fw.solve, device="cuda:0")
problem.solve()
```

Fedoo assembles the matrix on the CPU. Warp solves the reduced system with conjugate gradients. For repeated right-hand sides with an unchanged matrix, reuse `fw.PreparedCG(matrix)`. Compare with a cached CPU factorization if it fits in memory. Reusing the matrix on the GPU still requires a new iterative solve for each load.

## Nonlinear static problems

The [Fedoo integration branch](https://github.com/kmarchais/fedoo/tree/feat/warp-tryout) combines the proposed increment hook, solver discovery, material callback, element operators and Newton routines. This example uses the released Simcoon wheel. It needs a CUDA device and Git.

```sh
uv venv --python 3.12
uv pip install "fedoo @ git+https://github.com/kmarchais/fedoo.git@feat/warp-tryout" "simcoon==2.7.1" "simcoon-warp @ git+https://github.com/kmarchais/simcoon-warp.git@main" "fedoo-warp[plasticity] @ git+https://github.com/kmarchais/fedoo-warp.git@main"
```

Run the next two blocks together in that environment. The first run compiles the kernels. For timing, repeat the calculation on a fresh problem in the same process.

Keep your Fedoo material and assembly. For example, define J2 plasticity with the usual Simcoon properties.

```python
import fedoo as fd
import numpy as np

fd.ModelingSpace("2Dplane")
mesh = fd.mesh.rectangle_mesh(33, 33, elm_type="tri3")
props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
material = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
weak_form = fd.weakform.StressEquilibrium(material)
assembly = fd.Assembly.create(weak_form, mesh, n_elm_gp=1)
problem = fd.problem.NonLinear(assembly)
problem.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
problem.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.0015)
```

On a fresh problem with loads and boundary conditions already defined, select a force criterion and pass the solver to Fedoo.

```python
problem.set_nr_criterion("Force")
problem.nlsolve(
    dt=0.25,
    tmax=1.0,
    tol_nr=1e-8,
    increment_solver="wp_newton",
)
print(np.max(np.abs(problem.get_disp())))
```

Fedoo checks each trial and controls the load steps. Warp keeps assembly, the linear solve and material history on the device. Call `problem.invalidate_increment_solver()` before editing a mesh, material, callback dependency or mutable solver option in place. Use `problem.reset()` to start a new analysis after changing a resident model. Ordinary load changes can reuse the same solver.

The solver calls the Simcoon Warp kernels directly. To select a solver object explicitly, use `import fedoo_warp as fw`.

- **`fw.resident_solver`** keeps material history on the device. Fedoo checks the displacement constraints and force residual using Warp's internal forces. Read fields through the original assembly or `problem.get_results` and copy arrays to keep snapshots. Host stiffness and displacement gradients are unavailable. Calling `problem.reset()` restores the CPU assembly and clears the solution.
- **`fw.verified_solver`** asks Fedoo to recompute the material response on the CPU for an independent check. Use it in place of `fw.resident_solver` on a fresh problem.

Both require a single stress equilibrium assembly and zero initial state. For Tri3 plane strain, set `n_elm_gp=1` when you create the assembly. For Hex8, Hex20, Tet4 and Tet10 solids, use the default quadrature. For a stateless custom plane strain material, use `fw.PlaneStrainLaw`. General Python material callbacks, multipoint constraints, plane stress and dynamics need a different solver.

The [increment interface](https://github.com/3MAH/fedoo/pull/123) manages acceptance and rollback. This plugin also uses the proposed [element operators](https://github.com/3MAH/fedoo/pull/129) and [Newton controller](https://github.com/3MAH/fedoo/pull/130). The integration branch includes all three. Tested solid cases include EPICP, EPCHA, total Lagrangian NEOHC and ZENER_closed. The current Fedoo constructor cannot read the PRONK_closed branch count from a single property column.

By default, unsupported problems raise an error. Pass `fallback="cpu"` to either solver to warn and let Fedoo handle an unsupported configuration. Missing dependencies and numerical failures still raise errors.

## Select a solver without importing the plugin

This option requires experimental solver discovery in Fedoo. The integration branch includes it. Stock Fedoo can use the explicit linear solver above. Installing the plugin leaves Fedoo's default solver unchanged.

For a real symmetric positive definite system, select diagonally preconditioned conjugate gradients.

```python
problem.set_solver("wp_cg", device="cuda:0")
problem.solve()
```

For a supported nonlinear static problem, install the plasticity dependencies above and start with a fresh Fedoo problem.

```python
problem.set_nr_criterion("Force")
problem.nlsolve(dt=0.25, tmax=1.0, increment_solver="wp_newton")
```

By default, Fedoo checks the residual using internal forces computed on the device. To have Fedoo recompute the material response on the CPU, pass `increment_solver_options={"verify": "cpu"}` to the same call. The Newton iterations still run on the GPU.

For repeated loads on a fixed matrix, call `problem.set_reuse_factorization(True)` after selecting `wp_cg`. See [matrix reuse and invalidation](docs/solvers.md#multiple-loads-on-a-fixed-matrix).

Fedoo looks up `wp_cg` in the `fedoo.linear_solvers` entry point group and `wp_newton` in `fedoo.increment_solvers`. It loads only the requested solver. The existing callable interfaces work with or without discovery.

## Pair a Simcoon batch with a resident point law

After the [nonlinear setup](#nonlinear-static-problems), run the [J2 plate and cube](examples/simcoon_j2.py), the [Chaboche shear reversal](examples/simcoon_chaboche.py) or the [elastic and viscoelastic cubes](examples/simcoon_linear.py) from this checkout.

```sh
uv run --no-project python -m examples.simcoon_j2
uv run --no-project python -m examples.simcoon_chaboche
uv run --no-project python -m examples.simcoon_chaboche --steps-per-leg 2 --max-equivalent-increment 0.004
uv run --no-project python -m examples.simcoon_linear
```

With [Fedoo #128](https://github.com/3MAH/fedoo/pull/128) and released Simcoon, you can select the material batch explicitly. Replace the material definition in the example above before building the assembly.

```python
import simcoon_warp as sw

material = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2, umat=sw.umat)
```

- With ordinary Fedoo Newton iterations, each batch returns arrays to the CPU.
- With `increment_solver="wp_newton"`, Fedoo initializes the material through the batch. The solver then uses the matching Warp point update on the GPU. You can omit `umat` to initialize through CPU Simcoon instead. Both routes use the same GPU point update during the solve.

For 3D solids the explicit batch supports `EPICP`, `EPCHA`, `ELISO`, `ZENER_closed` and `PRONK_closed` with homogeneous properties, zero thermal expansion and `tangent_mode=2`. Plane strain supports the explicit batch for linear-hardening `EPICP` only. Install both plugins from matching revisions.

For `EPCHA`, the batch returns the full derivative of the cutting-plane update. The GPU solver uses its symmetric part for conjugate gradients. For [local material substeps](docs/solvers.md#chaboche-substeps), pass `umat=sw.SubsteppedChaboche(0.004)`.

[Compare the solvers](benchmarks/simcoon_linear.py) on a cube with 24 elements per edge. Each run includes four increments and the final displacement, stress, state, work and reaction fields. Meshing and kernel warm-up are excluded. Add `--include-batch` to time the CPU solver with just the Warp material batch.

```sh
uv run --no-project python -m benchmarks.simcoon_linear --cells 24
uv run --no-project python -m benchmarks.simcoon_linear --material EPCHA --cells 24
```

[Compare local and global refinement](benchmarks/chaboche_substeps.py) on the shear reversal. Each reported error is the largest final absolute difference divided by the peak magnitude of that field in a 128-increment solve on the same mesh. The 64-increment result shows how much the reference still changes.

```sh
uv run --no-project python -m benchmarks.chaboche_substeps --cells 16 --repeats 4
```

For the default batch, pass `sw.umat` directly. The [Simcoon integration branch](https://github.com/kmarchais/simcoon/tree/feat/warp-tryout) also exposes it as `sim.get_umat("wp_umat")`. For a custom return map, pass a matching batch and point function together as `umat`.

| Problem | Pair | Warp point signature |
| --- | --- | --- |
| Plane strain, Tri3 with one point, linear hardening | `fw.PlaneJ2(batch, point)` | `simcoon_warp.plasticity.epicp_plane_point` |
| 3D solids, linear or square-root hardening | `fw.SolidJ2(batch, point)` | `simcoon_warp.plasticity.epicp_3d_point` |

Both functions must implement the same small-strain EPICP law with an isotropic elastic predictor, symmetric tangent and `tangent_mode=2`. Start with ordinary Fedoo to check the Simcoon-format batch. Then select `wp_newton` to call the Warp `@wp.func` at each integration point. It reads committed history and returns trial values. Fedoo decides when to accept the step.

The plane solver assumes hardening energy \(H p^2 / 2\). The 3D point returns its own four work increments along with stress, plastic history and the full tangent. An unrecognized callback makes the resident solver raise or use the requested CPU fallback.

The [plane](examples/plane_j2.py) and [solid](examples/solid_j2.py) examples raise yield stress by 25% in both functions. Run them as modules from the checkout.

## Load reversals and custom J2 updates

For a difficult load reversal, first run Fedoo with its energy line search.
It scales the Newton correction by looking at the work of the residual force
along the update direction. The load history and force tolerance stay fixed.

```python
problem.set_nr_criterion("Force")
problem.add_line_search(mode="minimize", method="Energy")
problem.nlsolve(dt=0.25, tmax=1.0, update_dt=False, tol_nr=1e-8, max_subiter=30)
```

On a fresh problem, `wp_newton` checks the full correction and backtracks if
needed. It recomputes each trial from committed history. Unstructured Tri3
and 3D solids use double precision by default. On CUDA, set
`mixed_precision=True` to run conjugate gradients in FP32. Newton updates,
stress, history and the final equilibrium check stay in FP64.

```python
problem.set_nr_criterion("Force")
problem.nlsolve(
    dt=0.25,
    tmax=1.0,
    update_dt=False,
    tol_nr=1e-8,
    max_subiter=30,
    increment_solver="wp_newton",
    increment_solver_options={"mixed_precision": True},
)
```

For mixed Tet4 solves, try a two-level preconditioner by setting
`increment_solver_options={"mixed_precision": True, "aggregate_size": 0.12}`.
The size is the edge length of a spatial bin in mesh units. Nodes in a bin
share a coarse displacement correction. Nodes with any prescribed component
stay on the fine level. Choose a size that groups a few neighboring nodes.
Check the solve time on your mesh, since the coarse correction adds work
to each iteration. Omit `aggregate_size` to use block Jacobi alone.

For unstructured Tri3, Warp sums the 2×2 stiffness blocks in FP64 before
rounding each block to FP32. This option supports up to 32 triangles per
node. The regular Tri3 grid solver already uses FP32 conjugate gradients.

On a regular Hex8 grid in Fedoo box order, the solver uses an FP32 stencil
and a multilevel preconditioner when each edge has the same odd number of
nodes, at least nine, and the aspect ratio is at most two.

Other supported solid meshes use sparse 3×3 blocks. Warp assembles and sums
the blocks in FP64, then rounds them to FP32 for conjugate gradients with a
block Jacobi preconditioner. The solver caches the connectivity and updates
the coefficients when the tangent or constraints change. Create a fresh
solver after remeshing. Check convergence on poorly conditioned meshes.

To change the material in Python, write one Warp point function and pass
`umat=fw.SolidJ2.from_point(point)` or `umat=fw.PlaneJ2.from_point(point)`.
Fedoo can use the generated batch with its ordinary solver. The resident
solver calls the same point during Newton iteration. The batch runs on
`cuda:0` by default. Pass `device="cpu"` to run the batch through Warp on CPU.

For custom hardening parameters the 3D point can take six arguments
`(strain, previous_strain, previous_stress, equivalent, plastic_strain, props)`.
Set `property_count` to check the length of the property vector before launch.
Use the same eight state variables, four work increments and symmetric
algorithmic tangent as EPICP. The Voce example defines its own
`MechanicalUMAT` with `SolidJ2.from_point(..., mechanical=True)`.
The tests compare its loading and unloading response with Simcoon EPCHA
with both backstresses disabled.

[Run the Voce example](examples/solid_voce.py) with `uv run -m examples.solid_voce` from the checkout.

## Other interfaces

Periodic homogenization helpers live in `fedoo_warp.periodic`. The hybrid solvers and `attach` in `fedoo_warp.experimental` require the separate Fedoo execution fork. Existing explicit imports from `fedoo_warp` still work.

The standalone transient and static research solvers moved to `benchmarks.experiments` in this checkout. The wheel contains only the plugin. For research scripts, replace the `fedoo_warp` prefix on imports of `explicit`, `implicit`, `mesh` and `multilevel` with `benchmarks.experiments`.

## Local checks

Use the Fedoo integration branch with callable solver annotations. To type-check all examples, install Meshers and PhysicsNeMo as shown below. The optional CPU benchmark group supplies PyPardiso on x86-64 Windows and Linux.

```sh
uv pip install --group dev --group cpu meshers==0.4.1 nvidia-physicsnemo==2.3.0
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check .
uv run --no-sync python -m pytest -q
```

## Differentiable elasticity

Run from this checkout with Python 3.12 and a CUDA device. These examples use
the same Fedoo integration revision as the public simulation scripts.

```sh
uv venv --python 3.12
uv pip install . "fedoo @ https://github.com/kmarchais/fedoo/archive/278eb52f1aec0c4769d96122be43f0b083da28b7.zip"
uv run --no-project python -m examples.inverse_cube
uv pip install meshers==0.4.1
uv run --no-project python -m examples.graded_gyroid
uv pip install nvidia-physicsnemo==2.3.0
uv run --no-project python -m examples.surrogate
```

- [Cube](examples/inverse_cube.py) recovers Young’s modulus from the analytical
  reaction of a unit cube compressed by 0.001 mm at zero Poisson ratio.
- [Gyroid](examples/graded_gyroid.py) redistributes material between two layers.
  Each layer has modulus 70,000 ρ³ MPa. Volume-weighted mean density stays at
  0.65. The tetrahedra and outer surface stay fixed.
- [PhysicsNeMo](examples/surrogate.py) trains a small CPU network on five
  density contrasts and checks eight interleaved designs. Paired runs use the
  same initialization with and without slope labels. A fresh finite element
  solve checks each predicted optimum.

Fedoo assembles one unit-modulus matrix per region. Warp CG solves for free
displacements. For unit imposed motion, stiffness equals twice the strain
energy. Its derivative with respect to a regional modulus is uᵀ K_region u,
since the free displacements are at equilibrium. Warp differentiates this
energy with the converged displacement held fixed. Both inverse examples
check their gradients against centered differences of complete solves.
This shortcut applies to this linear elastic energy objective. Other outputs
can require a separate adjoint solve.

## Nonlinear reaction gradients and gyroid shape

Start with the Python 3.12 environment above. Both examples need CUDA.
PhysicsNeMo is optional.

```sh
uv pip install "simcoon-warp @ https://github.com/kmarchais/simcoon-warp/archive/ede9c9647858005596c89e1c609da647dbe1bfbd.zip" simcoon==2.7.1 meshers==0.4.1
uv run --no-project python -m examples.nonlinear_adjoint
uv run --no-project python -m examples.gyroid_shape --output gyroid.vtu
```

[Load reversal](examples/nonlinear_adjoint.py) solves six displacement increments
on a 3D cube. It compares reactions against Fedoo with the C++ Simcoon law and
checks the yield stress derivative of 0.25 R₃ + R₆ by centered differences.
Positive reaction means compression.

The example uses a Fedoo mesh, a separate Tet4 assembly in NumPy/SciPy,
simcoon-warp EPICP updates and fedoo-warp CG. At each accepted step it saves
the plastic state and constrained tangent. In reverse order, Warp replays
the converged return, checks the forces and history, and propagates the
next step’s history derivatives. A transposed tangent solve accounts for the
change in equilibrium. This implementation assumes small strains, linear
isotropic hardening and fixed displacement constraints. A gradient at a
yield transition can be one-sided.

[Shape optimization](examples/gyroid_shape.py) maximizes the compressive
reaction at 0.006 mm. It projects the coordinate gradient onto smooth
x motions that vanish on the box faces and conserve total solid volume.
With only x varying, each signed tetrahedral volume is affine in the step.
The line search rejects inversions and volumes below 60% of their original
value. Connectivity and material properties stay fixed.

The optional VTU stores the optimized coordinates. Subtract the point field
`shape_change_mm` to reconstruct the initial mesh. The point field
`reaction_gradient_N_per_mm` holds the final raw gradient before projection.
The cell field `volume_ratio` gives final divided by initial element volume.

## Resident nonlinear adjoint

Use the plasticity dependencies above and install this checkout with
`uv pip install .` so the Newton engine includes the FP64 adjoint solve.

```sh
uv run --no-project python -m examples.resident_shape --cells 20 --order 3 --iterations 3 --output optimized.vtu
uv run --no-project python -m benchmarks.adjoint --cells 10 16 20
```

[Resident J2](examples/resident_adjoint.py) keeps each accepted displacement,
incoming material state and packed tangent on the GPU. The backward pass
replays one increment at a time. Its linear solves use FP64 even when Newton
uses mixed precision. Memory for checkpoints grows with the number of load
increments. The host still controls the loop, reads reactions and assembles
the final coordinate gradient from edge derivatives.

[Shape ascent](examples/resident_shape.py) moves nodes in three directions.
Order 3 supplies 27 sine fields per axis. The first projection removes the
volume derivative. Each trial then corrects the actual volume, holds the
six box faces fixed and checks every tetrahedron before solving. The first
direction is checked with two perturbed nonlinear load histories.

[Comparison](benchmarks/adjoint.py) times setup, three compression increments
and the backward pass, excluding mesh generation and compilation. It compares
the original NumPy/SciPy assembly with Warp CG against resident FP64 and
mixed Newton. The original also checks its replay fields at each step.
Errors use the peak absolute difference divided by the peak reference
magnitude for each returned quantity. A yield transition can change the
active set during a finite-difference check.

For Chaboche and finite strain, compare mixed Newton against resident FP64.

```sh
uv run --no-project python -m benchmarks.adjoint --law EPCHA --cells 20 28
uv run --no-project python -m benchmarks.adjoint --law NEOHC --cells 20 28
```

Pass `law="EPCHA"` to differentiate the reaction with respect to the initial
yield stress. The replay carries both backstrains through load reversals.
It uses the symmetric Newton matrix to correct the residual of the full
transpose system. A failed return or transpose iteration stops the example.

For `law="NEOHC"`, the third argument is the shear modulus. The bulk modulus
stays fixed. This example uses a compressible neo-Hookean solid. Both examples
return the coordinate gradient for fixed connectivity and boundary sets.

## Adaptive Tet4 refinement

```sh
uv run --no-project python -m examples.adaptive_shape --law EPCHA --cells 16 --iterations 3
```

[Adaptive shape optimization](examples/adaptive_shape.py) refines the gyroid
before each design step. An edge is eligible if every tetrahedron that shares
it selects it as its longest edge. The example splits the quarter of eligible
edges with the largest differences in endpoint reaction gradients.

Each trial restarts the full load history. During a line search the selected
edges stay fixed. Each new midpoint sends half its coordinate gradient to
each endpoint. A centered finite difference checks this derivative at every
step. The final comparison applies the same cuts to the original geometry.

This changes mesh connectivity between design steps. It keeps the solid's
topology and does not differentiate the discrete edge ranking or transfer
plastic history between meshes during loading.

## Implicit gyroid design

```sh
uv run --no-project python -m examples.level_set --law EPICP --cells 16 --iterations 3 --verify-cells 28 --output design.npy
```

[Level-set optimization](examples/level_set.py) changes the width of the
gyroid band with one grading term and eight Fourier coefficients. A tenth
coefficient shifts the whole band width to keep the measured solid volume
at or below the starting volume. Band width is a field threshold, so its
physical thickness varies with the local gradient.

The Warp adjoint supplies nodal reaction gradients. The example projects
them onto the implicit surface normals to propose a design. Meshers then
generates a fresh Tet4 mesh and the solver repeats the load history. Only
a measured reaction increase within the material budget passes. The
derivative is local to the current mesh and omits discrete meshing decisions.

The verification run measures the original and saved designs on a finer
grid, then adjusts only the uniform offset to respect that grid's volume
budget. The saved NumPy array contains the design-grid coefficients, with
the offset first. Use it with `Sheet.build(n, design)` after initializing
a 3D Fedoo modeling space.

### Spatial wall-width controls

```sh
uv run --no-project python -m examples.level_set --controls 16 --cells 16 --iterations 3 --verify-cells 28 --law EPICP --output spatial.npy
```

`--controls 16` places 4,096 width offsets on a 16 × 16 × 16 grid over the
unit cube. The mesh resolution can change independently. Each surface
point distributes its sensitivity to eight grid corners using the same
trilinear weights as the width field. One adjoint per load history gives
all nodal sensitivities. The updated field still needs fresh trial solves.

The optimizer smooths the force and volume sensitivities with a Gaussian
of one grid spacing. It removes the first-order volume change and corrects
the measured volume after remeshing by shifting all offsets equally.
The saved array uses axis order x, y, z. It contains the design-grid result
before the verification correction.

Meshers samples this field through a NumPy callback. The controls can vary
independently on opposite faces, so the resulting cell need not tile
periodically. The sheet still follows the gyroid centre surface.

## Periodic topology changes

```sh
uv run --no-project python -m examples.periodic_topology --cells 16 --iterations 3 --diameter 0.06 --verify-cells 24 --output periodic.npy
```

[Periodic design](examples/periodic_topology.py) starts from a uniform
gyroid sheet. The solid is the negative region of a periodic cubic spline
with 4,096 coefficients. The surface can move away from the gyroid, merge
or open. The example first proposes one axial bridge at a prescribed
location. The adjoint then updates the field. Each trial gets a new mesh
and a fresh load history. Only a higher final reaction within the starting
material budget qualifies.

Meshers pairs opposite faces in all three directions. The mechanical test
still compresses the cell between prescribed end faces. It measures the
reaction of that specimen, not a homogenized modulus.

The diameter is a fraction of the cell side. On a periodic 96³ lattice,
the wall screen erodes the solid by half that diameter and checks how
far the original solid extends beyond balls swept over the surviving core.
It allows one voxel of uncovered depth. Verification repeats this check
at 128³ and compares the periodic Euler characteristic of the sampled
solid and the tetrahedral mesh. This screen can miss subvoxel features
and thin junctions. It cannot certify a manufacturing limit.

The saved coefficients reproduce the design before verification.
Verification refits the uniform threshold on the finer mesh to keep the
material budget.

## Automatic nucleation under periodic loading

```sh
uv run --no-project python -m examples.nucleation --cells 16 --verify-cells 24 --output cell.npy
```

[Automatic search](examples/nucleation.py) prescribes axial compression of
0.2%, 0.4% and 0.6% with all other average strains zero. Paired nodes have
equal displacement fluctuations. The objective is the magnitude of the
last volume-averaged axial J2 stress.

The search ranks axial bridges near high-strain material and bores in
low-strain regions. It screens up to three candidate locations per feature,
evaluates the first feasible topology change and retains it only if the
objective improves. The location comes from the current solution. The
cylinder axis and radius are prescribed. This heuristic does not compute
a topological derivative.

Six separate elastic solves give the effective stiffness matrix in MPa.
C33 measures constrained axial stiffness. The axial Young modulus is the
reciprocal of entry 33 of the compliance matrix. The fine-grid check
refits the level threshold to the reference volume budget.

## Three compression loads with transverse stiffness limits

```sh
uv run --no-project python -m examples.multiload --cells 16 --iterations 3 --verify-cells 24
```

Each axis starts with a fresh J2 material history. At 0.6% compression,
the objective weights the magnitudes of the mean normal stresses by
20% in x, 20% in y and 60% in z. All other mean strains stay zero during
each test.

The optimizer uses the three plastic adjoints and two elastic energy
gradients to move the periodic surface. It remeshes each trial and checks
the solid volume and both transverse Young’s moduli against the original
gyroid. Each modulus must retain at least 100% of its reference value.
These limits allow the plastic stresses in x and y to decrease.

Use `--start channel` or `--start perforated` to try a different initial
topology under the same limits. With `--verify-cells`, the example checks
the final design against a freshly meshed gyroid and saves the refined
spline coefficients if you specify `--output`.

## Automatic nucleation with shear limits

```sh
uv run --no-project python -m examples.shear_design --cells 16 --iterations 2 --verify-cells 24
```

The same three compression tests drive the search. Five moduli must each
match or exceed the original gyroid’s value. They are Ex, Ey, Gxy, Gxz
and Gyz, computed from the diagonal of the inverse homogenized stiffness
matrix using engineering shear strains.

The search compares the gyroid with two periodic Voronoi wall layouts.
The layouts grow from body-centered and face-centered pore nuclei and
can enclose sealed cavities. Use `--local` to skip this comparison and
begin with bore and bridge proposals on the gyroid.

For each feature type, the optimizer ranks 768 positions and directions
by their alignment with the constrained shape update. It tries the first
topology change by default. Increase `--attempts` to try more. Each trial
must change the periodic Euler characteristic, pass the sampled wall check
and improve the weighted stress within the volume and stiffness limits.
The final shape updates can preserve topology. The optional finer mesh
checks the selected design against a gyroid at that resolution.

## Compression and flow through connected pores

```sh
uv run --no-project python -m examples.coupled_design --cells 16 --flow-grid 48 --verify-cells 24 --verify-flow 96
```

The sheet gyroid has two separate pore networks. Each alternative must
connect the entire void across all three periodic directions. The solid
volume cap, wall thickness screen, five stiffness limits and 20/20/60
compression weights stay in force.

The search opens passages between chambers or through the gyroid sheet.
It uses the lowest axial permeability to choose another opening size.
It then compares weighted stress, Kxx, Kyy and Kzz independently. A design
drops out if another matches or improves every value and improves at least
one. The search repeats the checks on finer solid and flow grids.

The Stokes solver takes a cubic boolean pore mask and returns K/L², where
L is the cell length. It averages flux over the whole cell under three
independent pressure gradients. Flow uses the unloaded geometry. Fluid
pressure does not load the solid. Check narrow passages at more than one
flow resolution. Use `--output` with a directory to save each verified
design's spline, volume, stress histories, elastic tensor and permeability.

## Permeability under compression

Use two fitted solid fields from the connected pore study. Put the chamber
that exceeds the gyroid’s weighted stress first and the more open chamber
that falls below it second. Each input is an NPZ with a cubic array of
periodic spline coefficients under `field`.

```sh
uv run --no-project python -m examples.loaded_design "$medium" "$larger" --output "$results" --cells 24 --fluid-cells 16 --steps 1
```

With `--steps 0` the example only measures the supplied designs. A search
step proposes a blend near the reference stress, refits its solid volume
and repeats the geometry, stiffness, J2 and flow solves. The stress score
weights the final x, y and z compression tests by 20%, 20% and 60%.
The search maximizes the lowest Kii(t)/Kii(0) over three flow directions
and all three loading paths at 0.2%, 0.4% and 0.6% strain. Compare the
absolute minima too. A narrow channel can retain most of a small flow.

Warp saves the periodic displacement after each converged step. The example
moves the pore walls with the solid, extends the fluctuations harmonically
and solves steady no-slip Stokes flow on the moved mesh. This assumes open
pores with fixed connectivity and no pressure feedback. It does not model
contact or pore closure. The default CPU solver uses SciPy. On supported
hosts with the optional CPU dependencies, use `--pardiso` for larger meshes.
Repeat with `--fluid-cells 24` to check sensitivity to pore resolution.

### Design library boundary

- `examples.design` uses NumPy for stiffness limits, retention, Pareto
  ranking and search. A callback takes spline coefficients and returns
  a measured `Trial` or rejects the geometry with `None`.
- `examples.loaded_design.Study` handles Meshers, Fedoo, the constitutive
  model and the transfer from solid to pore mesh. The flow solver takes
  NumPy arrays and a sparse solve function.
- `load_trials` reads accepted measurements without importing a simulator.
  It checks the load schedule, weights and mesh resolutions before ranking.
  Compare trials from the same material and boundary conditions.

```python
from examples.design import load_trials, strongest_retention

trials = load_trials(measurement_paths)
best = strongest_retention(trials, minimum=gyroid_stress)
print(best.flow.worst, best.flow.capacity)
```

### Permeability gradients

```sh
uv run --no-project python -m examples.loaded_design "$sheet" --output "$results" --shape-steps 4 --gpu-flow
```

Start from one fitted, connected field such as the reshaped gyroid.
For each flow direction, the example differentiates the loading state
with the lowest permeability. It also differentiates the unloaded value
in the retention ratio. The gradients include the Stokes velocity bubbles,
wall interpolation, pore mesh motion and the EPICP plastic history.

The compression and flow adjoints reuse the displacements from the
accepted load paths. At each step the solver rebuilds the plastic state
and checks force balance before advancing. A new mesh needs a fresh solve.

For shape steps, the example also keeps the harmonic factorization and
up to four Stokes solutions in memory. It saves the unloaded solution
and the first state that minimizes permeability in each direction.
Before reusing a solution, it checks the residual and reciprocity on
the current geometry. Runs without shape steps skip this storage.

To reuse the fields in a script, keep the same `motion` and load history.

```python
from examples.flow_design import Coupled
from examples.loaded_design import track_with_replay

flow, defects, replay = track_with_replay(motion, fluctuations, solve)
gradients = Coupled(sheet, motion, solve).critical(flow, fluctuations, replay=replay)
```

For a separate EPICP adjoint, save the forward result with
`record_fluctuations=True` and pass its `fluctuation_history` as
`replay_fluctuations` to `periodic_rve_solve`. Keep the mesh, material
and load history identical. The returned `cg_iterations` counts forward
iterations only. Replay still solves the adjoint at every load step.

The local derivatives assume fixed mesh connectivity and an unchanged
closest wall feature. They apply to the current branch at a tie. The
optimizer moves the periodic spline coefficients within a box bound,
refits the volume and solves all 27 combinations on fresh meshes. It
accepts a step only if both minimum permeability and worst retention
increase, the weighted stress holds and all existing limits pass.
Each accepted geometry becomes the starting point for the next gradient.
The search stops early if none of the three move sizes improves the design.
The output includes the starting sheet and each accepted update. Pass the
last saved trial as the input to continue.

Add `--verify-cells 28` to check the volume, connectivity, wall and five
modulus limits on a second solid mesh before accepting a trial. The check
remeshes the same spline fields for the candidate and the reference.
Stress and flow still use the search grids. Refine both grids separately
to check small gains.

`--gpu-flow` assembles the Stokes matrices on CUDA and solves the three
pressure gradients together with FP64 MINRES. Warp differentiates the
Stokes and harmonic element energies on the GPU. The CPU handles wall
projection, harmonic solves, scaling, residual checks in physical units
and permeability reciprocity. Each new mesh gets a new sparse layout.
