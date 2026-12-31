# Fedoo solvers

## Which interface fits?

| Model | Call | Execution |
| --- | --- | --- |
| Stock Fedoo, real symmetric positive definite system | `problem.set_solver(fw.solve, device="cuda:0")` after `import fedoo_warp as fw` | Fedoo assembles on the CPU. Warp solves the reduced system. |
| Integration branch, same linear problem | `problem.set_solver("wp_cg", device="cuda:0")` | Fedoo loads the installed plugin by name. |
| Integration branch, supported nonlinear static model | `increment_solver="wp_newton"` | Warp assembles and solves each increment. Fedoo checks the trial and controls the step size. |

The [gyroid example](gyroid.md) calls specialized periodic solvers directly. Selecting `wp_newton` on an arbitrary Fedoo problem does not enable the design search or the Stokes model.

## Multiple loads on a fixed matrix

With a Fedoo build that supports prepared solvers, enable reuse once before the load loop.

```python
problem.set_solver("wp_cg", device="cuda:0", rtol=1e-11)
problem.set_reuse_factorization(True)
```

Warp uploads the reduced matrix and builds the diagonal preconditioner on the first solve. Fedoo discards both when the matrix or constraint projection changes. After an in-place matrix edit, call `problem.invalidate_factorization()`. Leave reuse off if the matrix changes every time.

## Plane strain with Simcoon

Use the [pinned environment](gyroid.md#install-the-example) for this script. It includes a Fedoo revision with solver discovery, the released Simcoon wheel and the Warp material kernels. The example uses small-strain J2 plasticity with linear isotropic hardening.

```python
import fedoo as fd
import numpy as np

fd.ModelingSpace("2Dplane")
mesh = fd.mesh.rectangle_mesh(33, 33, elm_type="tri3")
props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
law = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
weak_form = fd.weakform.StressEquilibrium(law)
assembly = fd.Assembly.create(weak_form, mesh, n_elm_gp=1)
problem = fd.problem.NonLinear(assembly)
problem.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
problem.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.0015)
problem.set_nr_criterion("Force")
problem.nlsolve(dt=0.25, tmax=1.0, tol_nr=1e-8, increment_solver="wp_newton")
print(np.max(np.abs(problem.get_disp())))
```

For the CPU comparison, build a fresh problem and omit `increment_solver="wp_newton"`. To check trial forces with a CPU material evaluation during the GPU run, pass `increment_solver_options={"verify": "cpu"}`.

### Explicit Simcoon batch

The [plate and cube example](https://github.com/kmarchais/fedoo-warp/blob/main/examples/simcoon_j2.py) also selects the Warp batch for Fedoo's material calls. It requires the per-material `umat` option in [Fedoo #128](https://github.com/3MAH/fedoo/pull/128).

```python
import simcoon_warp as sw

law = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2, umat=sw.umat)
```

With `wp_newton`, the solver recognizes this function and uses the matching EPICP point update on the device. Run `uv run --no-project python -m examples.simcoon_linear` from the plugin checkout to try the same interface in 3D for `ELISO`, `ZENER_closed` and `PRONK_closed`. Use `uv run --no-project python -m examples.simcoon_chaboche` for 3D shear reversal with `EPCHA`. The material batch returns the full tangent. The resident solver uses its symmetric part for conjugate gradients. For a CPU reference, omit both `umat` and `increment_solver`.

### Chaboche substeps

```python
update = sw.SubsteppedChaboche(max_equivalent_increment=0.004)
law = fd.constitutivelaw.Simcoon("EPCHA", props, tangent_mode=2, umat=update)
```

Each Gauss point splits the local strain increment according to its equivalent deviatoric strain. The solver accumulates work along that straight path and uses the derivative of the complete update. It rejects trials that need more than 128 substeps.

Keep every change of load direction in the global schedule. Substeps can improve dissipation estimates, but only a global step restores equilibrium at an intermediate load. Check both resolutions against the quantity you need. Use `sw.umat` for one material update per trial.


## Load stages and precision

Use the same solver name and options for each stage. Fedoo checks the trial force and constraints before accepting the fields. With the new lifecycle hook, Warp advances its history after Fedoo publishes those fields. Reset before switching solvers.

Structured Tri3 uses FP32 corrections with FP64 equilibrium checks. Unstructured Tri3 and solid solves default to FP64. For supported mixed solves, pass `increment_solver_options={"mixed_precision": True}`.

## Scope

- Start from zero state with one stress-equilibrium assembly. The plane-strain Tri3 solver expects one quadrature point. Supported solid paths use the default quadrature for Hex8, Hex20, Tet4 or Tet10.
- Material support depends on the element and formulation. The example above uses EPICP. A general Python material callback cannot run inside a GPU kernel.
- Plane stress, dynamics and multipoint constraints require a different solver. Unsupported problems raise an error by default.
- Invalidate cached state with `problem.invalidate_increment_solver()` before changing mesh or material data in place. Use `problem.reset()` to start a new analysis after changing the model.
