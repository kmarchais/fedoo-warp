# fedoo-warp

Build the mesh, material, loads and boundary conditions in Fedoo. Choose a Warp solver on the same Fedoo problem. Fedoo controls the load steps and provides the results.

## Linear problems with stock Fedoo

Install from this checkout with `uv pip install .`. For a real symmetric positive definite system, select the solver before calling `solve`.

```python
import fedoo_warp

problem.set_solver(fedoo_warp.solve, device="cuda:0")
problem.solve()
```

Fedoo assembles the matrix on the CPU. Warp solves the reduced system with conjugate gradients. For repeated right-hand sides with an unchanged matrix, reuse `fedoo_warp.PreparedCG(matrix)`.

## Nonlinear static problems

The nonlinear plugin needs [Fedoo’s increment hook](https://github.com/3MAH/fedoo/pull/123) and [simcoon-warp](https://github.com/kmarchais/simcoon-warp). Clone both Warp packages next to each other. From the fedoo-warp checkout, install the tested revision in an active Python 3.12 environment.

```sh
uv pip install "../simcoon-warp" ".[plasticity]" "fedoo @ git+https://github.com/3MAH/fedoo.git@de810c1fea14af4023ee8cbf676f28caeaf23d00"
```

On a fresh problem with loads and boundary conditions already defined, select a force criterion and pass the solver to Fedoo.

```python
import fedoo_warp

problem.set_nr_criterion("Force")
problem.nlsolve(
    dt=0.25,
    tmax=1.0,
    tol_nr=1e-8,
    increment_solver=fedoo_warp.resident_solver(problem),
)
```

- **`resident_solver`** keeps material history on the device. Fedoo checks the displacement constraints and force residual using Warp's internal forces. Read fields through the original assembly or `problem.get_results` and copy arrays to keep snapshots. Host stiffness and displacement gradients are unavailable. Calling `problem.reset()` restores the CPU assembly and clears the solution.
- **`verified_solver`** asks Fedoo to recompute the material response on the CPU for an independent check. Use it in place of `resident_solver` on a fresh problem.

Both require a single stress equilibrium assembly and zero initial state. For Tri3 plane strain, set `n_elm_gp=1` when you create the assembly. For Hex8, Hex20, Tet4 and Tet10 solids, use the default quadrature. For a stateless custom plane strain material, use `PlaneStrainLaw`. General Python material callbacks, multipoint constraints, plane stress and dynamics need a different solver.

By default, unsupported problems raise an error. Pass `fallback="cpu"` to either solver to warn and let Fedoo handle an unsupported configuration. Missing dependencies and numerical failures still raise errors.

## Other interfaces

Periodic homogenization helpers live in `fedoo_warp.periodic`. The hybrid solvers and `attach` in `fedoo_warp.experimental` require the separate Fedoo execution fork. Existing explicit imports from `fedoo_warp` still work.

The standalone transient and static research solvers moved to `benchmarks.experiments` in this checkout. The wheel contains only the plugin. For research scripts, replace the `fedoo_warp` prefix on imports of `explicit`, `implicit`, `mesh` and `multilevel` with `benchmarks.experiments`.

## Local checks

With the nonlinear dependencies installed, run the checks from the checkout. The optional CPU benchmark group supplies PyPardiso on x86-64 Windows and Linux.

```sh
uv pip install --group dev --group cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check .
uv run --no-sync python -m pytest -q
```
