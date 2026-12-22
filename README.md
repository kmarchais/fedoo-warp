# fedoo-warp

Use a Warp conjugate gradient solver with Fedoo for real symmetric positive definite systems. The basic solver runs with stock Fedoo. Choose a device when setting the solver on a linear problem.

```python
import fedoo_warp

problem.set_solver(fedoo_warp.solve, device="cuda:0")
problem.solve()
```

Install the package from this checkout with `uv pip install .`. The basic solver works without the plasticity extra. To exercise the nonlinear solvers and run the test suite, clone [simcoon-warp](https://github.com/kmarchais/simcoon-warp) next to this checkout and use a Python 3.12 environment.

```sh
uv venv --python 3.12
uv pip install "../simcoon-warp" ".[plasticity]" pytest
uv run --no-sync python -m pytest -q
```

## Verified static increments

Both nonlinear providers use the external solver hook in [Fedoo #123](https://github.com/3MAH/fedoo/pull/123). Install the tested Fedoo revision in the same environment. The other Fedoo performance changes are optional.

```sh
uv pip install "fedoo @ git+https://github.com/3MAH/fedoo.git@dd5fb454ebbecd25151259b22e892da6aa0d2c21"
```

Set the loads and force convergence criterion on a fresh nonlinear problem before creating the solver.

```python
provider = fedoo_warp.verified_solver(problem, fallback="cpu")
problem.nlsolve(dt=0.25, tmax=1.0, tol_nr=1e-8, increment_solver=provider)
```

Fedoo checks constraints, material state and force equilibrium on the CPU. The provider supports selected static plane strain Tri3 and solid displacement problems. Unsupported configurations warn and use Fedoo with this fallback setting. Numerical failures propagate.

## Resident static increments

To run the same problem with GPU material updates, install the same Fedoo proposal and select the resident provider on a fresh problem.

```python
provider = fedoo_warp.resident_solver(problem)
problem.nlsolve(dt=0.25, tmax=1.0, tol_nr=1e-8, increment_solver=provider)
```

Fedoo applies boundary conditions, checks displacement constraints and tests force equilibrium using internal forces supplied by Warp. Use `verified_solver` to recompute the material response independently on the CPU. Both providers leave step acceptance and retries to Fedoo.

The resident provider installs a custom assembly. Read fields after each accepted step through the original assembly or `problem.get_results`. Copy arrays to keep snapshots. The device holds the material history, and the assembly downloads requested fields on demand. A host stiffness matrix and displacement gradients are unavailable. Call `problem.reset()` to restore the CPU assembly and clear the solution.

Use `fallback="cpu"` to warn and keep the original assembly if the provider declines an unsupported configuration before the solve. The default raises an error. Start with a static force criterion, a single stress equilibrium assembly and zero initial state. Multipoint constraints, dynamics, plane stress and general Python material callbacks require other execution paths.

The experimental `attach` interface requires the separate execution fork. Its tests skip when that API is absent.

## Local checks

With the package and its test dependencies installed in the active environment, run these checks from the repository root.

The CPU benchmark group supplies PyPardiso on x86-64 Windows and Linux. It is optional for applications. The nonlinear tests also need the plasticity extra described above.

```sh
uv pip install --group dev --group cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync ty check .
uv run --no-sync python -m pytest -q
```
