# A connected gyroid under compression

Compare the saved designs with NumPy, or run the optimization on an NVIDIA GPU. Run all commands from the repository root.

![Gyroid sections with solid added and removed during the search](../../docs/assets/sections.png)

## Without a GPU

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.compare
```

Compare `start` with `reserve` on the same 28/24 grid. The original sheet (`reference`) sets the stiffness and volume limits but has two pore networks. The first search (`step-2`, illustrated above) missed the Gyz floor with [quadratic displacements](../../docs/independent.md#stiffness-floor). The second search checks all five moduli with a 0.05% reserve.

[Watch the coupled optimization](https://kmarchais.github.io/fedoo-warp/examples.html#coupled-mechanical-and-hydraulic-optimization). Add `--coupled` to the comparison command to see the connected start and both accepted updates.

[Watch the Pareto comparison](https://kmarchais.github.io/fedoo-warp/examples.html#pareto-optimization) or rank the six designs from iteration 8 and its branches. The [search instructions](../../docs/gyroid.md#pareto-search) cover remeshing and quadratic stiffness checks.

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.pareto
```

## With CUDA

Start from a fresh checkout. The requirements pin the Fedoo integration revision, simcoon-warp, Meshers and the numerical dependencies.

```sh
uv venv --python 3.12
uv pip install -r examples/gyroid/requirements.txt .
uv run --no-sync python -m examples.gyroid --parallel-mesh --reuse-tets
uv run --no-sync python -m examples.gyroid.compare gyroid-results
```

The [driver](__main__.py) saves the starting point and each accepted step. Choose a new `--output` directory for another run. Use `--steps 0` to evaluate only the start.

For [quadratic verification](../../docs/gyroid.md#quadratic-verification), add the optional CPU solver. The example below requires 100.05% of each reference modulus on both linear grids and in a quadratic solve on the search grid. Use `--stiffness-margin 0` for exactly 100%.

```sh
uv pip install scikit-fem==13.1.0 pypardiso==0.4.7
uv run --no-sync python -m examples.gyroid --stiffness-margin 0.05 --parallel-mesh --reuse-tets --output verified
```

The archived scores use a finer mesh than the default search. To [repeat the comparison](../../docs/gyroid.md#check-a-design-on-another-grid) on a saved step, use the same solid and fluid subdivisions for each design.

```sh
uv run --no-sync python -m examples.gyroid.refine --grid 28 24 --candidate examples/gyroid/data/reserve.npz --output check-1
uv run --no-sync python -m examples.gyroid.compare check-1/28-24 --csv
```

[Run options](../../docs/gyroid.md) · [Physics and constraints](../../docs/model.md) · [Numerical validation](../../docs/validation.md) · [Independent solvers](../../docs/independent.md)

[Study](../loaded_design.py) evaluates each shape. [The search](../flow_design.py) proposes updates. [The NumPy functions](../design.py) compute the scores.
