# fedoo-warp

Build the mesh, material, loads and boundary conditions in Fedoo. Choose a Warp solver on the same Fedoo problem. Fedoo controls the load steps and provides the results.

[Examples and videos](https://kmarchais.github.io/fedoo-warp/examples.html) · [Make a video](https://kmarchais.github.io/fedoo-warp/gallery.html) · [Solver guide](https://kmarchais.github.io/fedoo-warp/solvers.html) · [Design and gradients](ADVANCED.md)

| Start with | What to check |
| --- | --- |
| [Linear tension](examples/linear.py) | Two loads, one square. Check every displacement against Hooke’s law on CPU or CUDA. |
| [Plasticity](examples/simcoon_j2.py) · [Reversal](examples/simcoon_chaboche.py) · [Viscoelasticity](examples/simcoon_linear.py) | Select a Simcoon material and run the nonlinear solve in Fedoo. |
| [Gyroid design](examples/gyroid/README.md) | Compare four saved cells with NumPy. Check the [stiffness and flow results](https://kmarchais.github.io/fedoo-warp/validation.html) before running a new search. |

Build the documentation locally with `uvx zensical@0.1.8 build --strict`. Open `site/index.html` to read it. Zensical is only needed to build the site.

## Linear problems with stock Fedoo

From this checkout, run [the tension example](examples/linear.py) with released Fedoo.

```sh
uv venv --python 3.12
uv pip install . "fedoo==1.3.0"
uv run --no-project python -m examples.linear --device cpu
```

Omit `--device cpu` to use CUDA. For a real symmetric positive definite system, select the solver before calling `solve`.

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

The [increment interface](https://github.com/3MAH/fedoo/pull/123) manages acceptance and rollback. This plugin also uses the proposed [element operators](https://github.com/3MAH/fedoo/pull/129) and [Newton controller](https://github.com/3MAH/fedoo/pull/130). The integration branch includes all three. Tested solid cases include EPICP, EPCHA, total Lagrangian NEOHC, ELISO, ZENER_closed and PRONK_closed. The [viscoelastic example](examples/simcoon_linear.py) defines two Prony branches in one property column.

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

For repeated loads on a fixed matrix, call `problem.set_reuse_factorization(True)` after selecting `wp_cg`. See [matrix reuse and invalidation](https://kmarchais.github.io/fedoo-warp/solvers.html#multiple-loads-on-a-fixed-matrix).

Fedoo looks up `wp_cg` in the `fedoo.linear_solvers` entry point group and `wp_newton` in `fedoo.increment_solvers`. It loads only the requested solver. The linear callable also works with released Fedoo. Nonlinear providers require the increment hook even when passed as callables.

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

For `EPCHA`, the batch returns the full derivative of the cutting-plane update. The GPU solver uses its symmetric part for conjugate gradients. For [local material substeps](https://kmarchais.github.io/fedoo-warp/solvers.html#chaboche-substeps), pass `umat=sw.SubsteppedChaboche(0.004)`.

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

Use the Fedoo integration branch with callable solver annotations. To type-check the examples and rendering tools, install Meshers, PhysicsNeMo and Pillow as shown below. The optional CPU benchmark group supplies PyPardiso on x86-64 Windows and Linux.

```sh
uv pip install --group dev --group cpu "pillow>=11" meshers==0.4.1 nvidia-physicsnemo==2.3.0
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check .
uv run --no-sync python -m pytest -q
```
