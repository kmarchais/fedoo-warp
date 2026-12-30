# A connected gyroid under compression

Start in the root of this checkout. The first command only needs [uv](https://docs.astral.sh/uv/) and runs without a GPU. It reads the saved measurements and recalculates the three scores with NumPy.

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.compare
```

| Design | Weighted stress (MPa) | Minimum loaded K/L² | Worst retention |
| --- | ---: | ---: | ---: |
| Reference sheet, two pore networks | 62.0536 | 0.00119363 | 98.33982% |
| Connected start | 60.8524 | 0.00116420 | 98.34571% |
| Connected after two updates | 61.0694 | 0.00117714 | 98.36694% |

Compared with the connected start, two updates improved minimum permeability by 1.11% and weighted stress by 0.36%. Both remain below the original sheet. The sheet supplies the volume and stiffness limits. Its two pore networks exclude it from the search.

## Run the optimization

Use an NVIDIA GPU with a CUDA driver compatible with Warp 1.20.1. The [example dependencies](requirements.txt) pin the public Fedoo integration commit with the Newton utilities, simcoon-warp and Meshers. The released Fedoo 1.3.0 lacks these Newton utilities. The command builds the plugin from this checkout.

```sh
uv run --isolated --no-project --python 3.12 --with-requirements examples/gyroid/requirements.txt --with . -m examples.gyroid
```

The [driver](__main__.py) reads only the 16³ spline coefficients from the connected starting design. It builds new periodic tetrahedral meshes, solves the reference and the initial cell and attempts two updates. The first run compiles the kernels. The optional CPU sparse solver warning from Fedoo is harmless for this workflow.

- Append `--parallel-mesh` to generate the verification and pore meshes in two CPU processes. While the GPU solves the compression paths, the CPU projects the pore wall and factors the mesh-motion system. This uses more memory and can do extra work on rejected shapes. The quality checks run in the same order.
- Append `--reuse-wall` to estimate the volume correction from the last accepted wall triangles. Meshers still builds a fresh mesh for every solve. If the estimate misses the volume or thickness target, the original fit runs from the beginning. The fitted offset and the search path can change.
- Append `--reuse-tets` to screen proposals on the previous solid, verification and pore meshes. This includes wall reuse when remeshing. Warp moves the nodes in double precision. If an element folds or loses too much quality, the code tries one local repair before rebuilding the meshes.
- A preview can rule out a close contender because the discretization affects the scores. The optimizer remeshes and solves every apparent improvement before accepting it. When most proposals improve the design, `--reuse-wall` alone avoids the extra preview.
- Append `--full-space` to search all 4,096 spline controls instead of the span of 12 gradients. The trial step uses periodic smoothing, targets a compression gain and reserves part of the predicted stiffness margin. All acceptance checks stay the same.
- Append `--steps 0` to measure the connected start only.
- Append `--large --parallel-mesh --steps 0` to measure the same connected cell on finer meshes. The solver remeshes the saved reference and starting fields at 32 solid, 36 verification and 24 fluid subdivisions per axis. The timer includes meshing the starting cell, checking both solids, solving three compression histories and computing ten flow tensors. It excludes reference setup. The large case keeps the fields needed for an optimization step.
- Append `--output second-run` to use a new directory. Each run writes the starting point and each accepted step. The search stops if no move passes.
- To inspect a completed run, use the same NumPy command with its saved files.

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.compare gyroid-results/step-0.npz gyroid-results/step-2.npz
```

## Interpretation

- **Compression.** The periodic J2 cell starts a fresh history for each axis at 0.2%, 0.4% and 0.6% compressive strain. The score weights the final compressive stresses by 20% in x, 20% in y and 60% in z. All other average strains stay zero.
- **Flow.** Stokes flow follows the deformed walls without pressure feedback or contact. For each of the 27 combinations of load, increment and flow direction, the solver measures Kᵢᵢ/L² and its ratio to the unloaded value in that direction. The two minima can occur in different cases.
- **Acceptance.** Each step must improve both hydraulic minima without reducing the weighted stress on the search grid. The solid stays within the reference volume. Ex, Ey, Gxy, Gxz and Gyz each retain at least 100% of the reference value. The search also checks pore connectivity and samples wall thickness. This sampling does not certify a manufacturing limit.

The default search uses 24 subdivisions per axis for the solid and 16 for the fluid. It checks geometry and stiffness again at 28 solid subdivisions. The table uses [independent measurements](data) at 28 solid and 24 fluid subdivisions, so its scores differ from the search output. Compare measurements at matching resolutions. The small change in retention warrants further refinement.

On meshes with at least 4,096 nodes, the example sets `multigrid="auxiliary"` for elasticity and J2 plasticity. A regular grid helps conjugate gradients correct long-range displacement errors. The tetrahedral mesh still determines the stresses, equilibrium residual and shape derivatives.

The pinned Meshers release evaluates the spline through Warp CPU callbacks. To try the native CPU evaluator, use a wheel built from [Meshers f2115c5](https://github.com/kmarchais/meshers/commit/f2115c541132f152585951639515872f7f724c2f) in place of the release wheel. The example detects `PeriodicSplineField` automatically. Both paths use float64.

On the large mesh, the first Newton guess for each compression direction comes from its elastic unit-strain solution. Later guesses extrapolate the last two equilibria. Each increment still has to satisfy the original force tolerance before the plastic history advances.

Meshers uses the analytical gradient of the periodic cubic spline to place surface nodes. The same gradient gives the normal motion used by the adjoint. This derivative applies while connectivity stays fixed. The acceptance check always uses new meshes, so the accepted design can change connectivity.

[Study](../loaded_design.py) manages the models, [improve](../flow_design.py) proposes updates, and [the NumPy functions](../design.py) can compare other designs under the same load program.
