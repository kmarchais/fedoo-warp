# Gyroid example

Run the commands from the root of the `fedoo-warp` checkout containing `examples/gyroid`. The examples live in the repository. Installing the plugin alone gives you the solvers.

## Compare saved designs

This command requires [uv](https://docs.astral.sh/uv/) and downloads NumPy. It runs without a GPU.

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.compare
```

| Design | Stress (MPa) | Minimum K/L² | Worst retention |
| --- | ---: | ---: | ---: |
| Reference | 62.0536 | 0.00119363 | 98.33982% |
| Connected start | 60.8524 | 0.00116420 | 98.34571% |
| After two updates | 61.0694 | 0.00117714 | 98.36694% |

These scores use **28 solid and 24 fluid subdivisions per axis**. Compare the last two rows. The reference sets the volume and stiffness limits, but its two separate pore networks disqualify it from the search.

The second update passed the linear tetrahedron checks used in the search. It fell short of the required Gyz in the [independent quadratic check](independent.md#stiffness-floor). Treat it as a candidate.

## Install the example

Use a fresh checkout, Python 3.12 and an NVIDIA GPU with a driver compatible with Warp 1.20.1. The requirements pin the integration revisions of Fedoo and simcoon-warp, Simcoon 2.7.1 and Meshers 0.4.1.

```sh
uv venv --python 3.12
uv pip install -r examples/gyroid/requirements.txt .
uv pip check
```

Use `--no-sync` for the following commands to keep the pinned environment. The first run compiles Warp kernels. The optional direct-solver warning from Fedoo is expected with this installation.

## Run the search

```sh
uv run --no-sync python -m examples.gyroid --parallel-mesh --reuse-tets
uv run --no-sync python -m examples.gyroid.compare gyroid-results
```

The run saves the connected start as `step-0.npz` and each accepted update in the same directory. It attempts two updates and stops early if no candidate qualifies. The comparison reads the steps in numerical order. Use `--csv` to write the scores to standard output with retention as a fraction.

The default search uses 24 solid and 16 fluid subdivisions. A second solid mesh at 28 subdivisions checks geometry and stiffness. The archived table above uses different grids.

| Option | Effect |
| --- | --- |
| `--steps 0` | Solve only the starting design. |
| `--output run-2` | Use a new directory. Existing runs are protected. |
| `--large` | Use 32 solid, 36 verification and 24 fluid subdivisions. |
| `--parallel-mesh` | Build independent meshes in two additional CPU processes. Omit this on a memory-constrained machine. |
| `--reuse-wall` | Estimate volume corrections from the previous wall, then remesh. |
| `--reuse-tets` | Include wall reuse. Screen smaller retries by moving the last accepted meshes. Confirm improvements on fresh meshes. |
| `--full-space` | Search all 4,096 spline coefficients with periodic smoothing. |

A preview can miss a marginal improvement. Omit both reuse options when comparing search paths against the original fitting procedure.

## Check a design on another grid

```sh
uv run --no-sync python -m examples.gyroid.refine --grid 28 24 --candidate gyroid-results/step-1.npz --output check-1
uv run --no-sync python -m examples.gyroid.compare check-1/28-24
```

Choose an existing step. The command reads only its spline coefficients and recomputes the reference, starting design and candidate on the requested grid. It does not refit the volume. The reference is the bundled sheet, which can differ slightly from the volume fit used during a search.

Open `check-1/summary.csv` for mesh sizes, scores, pore networks, volume, five modulus ratios and volume closure. Check both `geometry_ok` and `limits_ok`. A saved row can document a failed constraint.

To repeat the [four-grid study](validation.md#mesh-sensitivity) with the bundled designs, run the following command in a fresh output directory.

```sh
uv run --no-sync python -m examples.gyroid.refine
```

Repeat `--grid SOLID FLUID` to choose other pairs. Compare designs within one grid at a time.
