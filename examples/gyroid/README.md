# A connected gyroid under compression

Compare the saved designs with NumPy, or run the optimization on an NVIDIA GPU. Run all commands from the repository root.

![Gyroid sections with solid added and removed during the search](../../docs/assets/sections.png)

## Without a GPU

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.compare
```

Read the connected start and second update together. The original sheet has two pore networks. It supplies the stiffness and volume limits but fails the connectivity test.

The second update improves the scores, but misses the Gyz floor with [quadratic displacements](../../docs/independent.md#stiffness-floor). The search uses linear tetrahedra.

## With CUDA

Start from a fresh checkout. The requirements pin the Fedoo integration revision, simcoon-warp, Meshers and the numerical dependencies.

```sh
uv venv --python 3.12
uv pip install -r examples/gyroid/requirements.txt .
uv run --no-sync python -m examples.gyroid --parallel-mesh --reuse-tets
uv run --no-sync python -m examples.gyroid.compare gyroid-results
```

The [driver](__main__.py) saves the starting point and each accepted step. Choose a new `--output` directory for another run. Use `--steps 0` to evaluate only the start.

The archived scores use a finer mesh than the default search. To [repeat the comparison](../../docs/gyroid.md#check-a-design-on-another-grid) on a saved step, use the same solid and fluid subdivisions for each design.

```sh
uv run --no-sync python -m examples.gyroid.refine --grid 28 24 --candidate gyroid-results/step-1.npz --output check-1
uv run --no-sync python -m examples.gyroid.compare check-1/28-24 --csv
```

[Run options](../../docs/gyroid.md) · [Physics and constraints](../../docs/model.md) · [Numerical validation](../../docs/validation.md) · [Independent solvers](../../docs/independent.md)

[Study](../loaded_design.py) evaluates each shape. [The search](../flow_design.py) proposes updates. [The NumPy functions](../design.py) compute the scores.
