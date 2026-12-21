# fedoo-warp

Use a Warp conjugate gradient solver with Fedoo for real symmetric positive definite systems. The basic solver runs with stock Fedoo. Choose a device when setting the solver on a linear problem.

```python
import fedoo_warp

problem.set_solver(fedoo_warp.solve, device="cuda:0")
problem.solve()
```

Install the package from this checkout with `uv pip install .`. The basic solver works without the plasticity extra. To exercise the nonlinear solvers and run the test suite, clone the private [simcoon-warp](https://github.com/kmarchais/simcoon-warp) repository next to this checkout and use a Python 3.12 environment.

```sh
uv venv --python 3.12
uv pip install "../simcoon-warp" ".[plasticity]" pytest
uv run --no-sync python -m pytest -q
```

## Verified static increments

This API needs the [Fedoo increment proposal](https://github.com/kmarchais/fedoo-private/compare/upstream-base...feat/verified-increments). Install that branch of Fedoo in the same environment. Set the loads and force convergence criterion on a fresh nonlinear problem before creating the solver.

```python
provider = fedoo_warp.verified_solver(problem, fallback="cpu")
problem.nlsolve(dt=0.25, tmax=1.0, tol_nr=1e-8, increment_solver=provider)
```

Fedoo checks constraints, material state and force equilibrium on the CPU. The provider supports selected static plane strain Tri3 and solid displacement problems. Unsupported configurations warn and use Fedoo with this fallback setting. Numerical failures propagate.

The experimental `attach` interface requires the separate execution fork. Its tests skip when that API is absent.
