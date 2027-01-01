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
| Original search (`step-2`) | 61.0694 | 0.00117714 | 98.36694% |
| With reserve (`reserve`) | 61.0860 | 0.00117295 | 98.35916% |

All four rows use **28 solid and 24 fluid subdivisions per axis**. Compare each update with the connected start. The reference sets the volume and stiffness limits, but its two separate pore networks disqualify it from the search.

Among the connected designs in this table, the original search achieved the highest minimum permeability. Its Gyz fell below the reference in both [quadratic checks](independent.md#stiffness-floor). The [search with a reserve](validation.md#search-with-a-stiffness-reserve) gave up some of that gain to keep all five moduli above their floors.

[Watch both accepted updates](examples.md#coupled-mechanical-and-hydraulic-optimization) or add `--coupled` to the comparison command to include the intermediate design and show only the stiffness-reserve search.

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
| `--stiffness-margin 0.05` | Require an extra 0.05% on each protected modulus and [check quadratic stiffness](#quadratic-verification). |
| `--steps 0` | Solve only the starting design. |
| `--output run-2` | Use a new directory. Existing runs are protected. |
| `--large` | Use 32 solid, 36 verification and 24 fluid subdivisions. |
| `--parallel-mesh` | Build independent meshes in two additional CPU processes. Omit this on a memory-constrained machine. |
| `--reuse-wall` | Estimate volume corrections from the previous wall, then remesh. |
| `--reuse-tets` | Include wall reuse. Screen smaller retries by moving the last accepted meshes. Confirm improvements on fresh meshes. |
| `--full-space` | Search all 4,096 spline coefficients with periodic smoothing. |

A preview can miss a marginal improvement. Omit both reuse options when comparing search paths against the original fitting procedure.

## Quadratic verification

Install the optional CPU solver in the example environment. PyPardiso uses MKL. If MKL is unavailable, omit PyPardiso. The solver then uses SciPy SuperLU, which can be much slower.

```sh
uv pip install scikit-fem==13.1.0 pypardiso==0.4.7
uv run --no-sync python -m examples.gyroid --stiffness-margin 0.05 --parallel-mesh --reuse-tets --output verified
uv run --no-sync python -m examples.gyroid.compare verified
```

The option takes a **percentage**. Use `0` to enforce the original 100% floors with quadratic verification. Omit the option for the original linear search. Verification uses the bundled reference field on both solid grids so that a later check uses the same geometry. The reference solve runs once per search.

Each verified step stores `quadratic_ratios` in the order Ex, Ey, Ez, Gxy, Gxz, Gyz. Ez is recorded but unconstrained. The log shows margins for the five protected moduli. A rejected trial leaves the previous accepted step intact. [Acceptance rules](model.md#stiffness-reserve)

## Check a design on another grid

```sh
uv run --no-sync python -m examples.gyroid.refine --grid 28 24 --candidate examples/gyroid/data/reserve.npz --output check-1
uv run --no-sync python -m examples.gyroid.compare check-1/28-24
```

To check your own search, replace the bundled design with a saved step. The command reads only its spline coefficients and recomputes the reference, starting design and candidate on the requested grid. It does not refit the volume. The reference is the bundled sheet, which can differ slightly from the volume fit used during a search.

Open `check-1/summary.csv` for mesh sizes, scores, pore networks, volume, five modulus ratios and volume closure. Check both `geometry_ok` and `limits_ok`. The latter tests the volume cap and 100% linear stiffness floors. For a 0.05% reserve, also check that the five modulus ratios reach 1.0005 and [repeat the quadratic comparison](independent.md#verify-a-saved-geometry).

To repeat the [four-grid study](validation.md#mesh-sensitivity) with the original three designs, run the following command in a fresh output directory.

```sh
uv run --no-sync python -m examples.gyroid.refine
```

Repeat `--grid SOLID FLUID` to choose other pairs. Compare designs within one grid at a time.

## Pareto search

[Watch the comparison](examples.md#pareto-optimization). From the repository root, rank the saved designs with NumPy alone.

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.pareto
```

The search starts from the eighth accepted update of the connected gyroid. The original two-network gyroid still sets the volume cap and stiffness floors. We maximize three quantities.

| Objective | Measurement |
| --- | --- |
| Compression | Stress at 0.6% compression, weighted 20% x, 20% y and 60% z |
| Minimum permeability | Lowest K/L² across three compression axes, three flow axes and three compression levels (0.2%, 0.4%, 0.6%) |
| Worst retention | Smallest ratio of loaded to unloaded permeability in the same flow direction |

In the command output, **Improved K** counts the cases with higher permeability than the matching load and flow direction at iteration 8. Retention changes use percentage points (pp). Fluid pressure does not act back on the solid.

### Generate candidates

Complete the [gyroid setup](#install-the-example). Use a new directory for each command.

```sh
uv run --no-sync python -m examples.gyroid.search_pareto --output gyroid-results/branches
```

Use `--steps 1` for a short run. By default, each of four branches tries up to four updates to the 4,096 periodic spline coefficients. Three optimize one objective each. The joint branch maximizes the smaller predicted relative gain in stress and minimum permeability. Both must increase after remeshing. The midpoint averages the compression and joint endpoint coefficients, refits the volume and solves the model again.

### Verify and rank

The command below checks two designs. To repeat the full comparison, include the compression, permeability and retention files listed here in the same command. If the search stops earlier, use the filenames it produced.

| Search file | Stress change | Minimum K change | Retention change (pp) |
| --- | ---: | ---: | ---: |
| `compression-4.npz` | +0.770% | −0.414% | −0.0120 |
| `blend-1.npz` | +0.767% | +0.337% | −0.0173 |
| `joint-3.npz` | +0.422% | +0.926% | −0.0228 |
| `permeability-3.npz` | −0.167% | +1.040% | −0.0304 |
| `retention-3.npz` | −3.695% | −4.404% | +0.0540 |

```sh
uv pip install scikit-fem==13.1.0 pypardiso==0.4.7
uv run --no-sync python -m examples.gyroid.search_pareto --output gyroid-results/checked --verify gyroid-results/branches/blend-1.npz gyroid-results/branches/joint-3.npz
```

The search uses 24 solid and 16 pore subdivisions per axis. Verification uses 28 and 24. Both retain the wall thickness and connectivity checks. Each of Ex, Ey, Gxy, Gxz and Gyz must exceed its original value by at least 0.05% on both solid grids in the [independent quadratic check](independent.md#quadratic-elasticity). The fourth retention move missed the Gxz floor at +0.0458%. The third passed.

A design leaves the comparison if another matches or beats every score and improves at least one. The remaining designs form a local Pareto front among the verified candidates. This FP64 comparison measures differences on the same grids. It does not establish a global optimum or mesh independence.
