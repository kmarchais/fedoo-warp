# Examples

Run the commands from a **fedoo-warp checkout**. The wheel contains the solvers. The checkout also includes the scripts and saved designs.

## Linear tension

[Source](https://github.com/kmarchais/fedoo-warp/blob/main/examples/linear.py) · Released Fedoo · CPU or CUDA

```sh
uv venv --python 3.12
uv pip install . "fedoo==1.3.0"
uv run --no-project python -m examples.linear --device cpu
```

A 1 mm square in plane stress carries 100 MPa, then 200 MPa. Hooke’s law gives extensions of **0.00047619 mm** and **0.00095238 mm**. The script checks both displacement components at every node. Omit `--device cpu` for CUDA.

## Fedoo with Simcoon

Use this setup for the remaining finite element examples. It replaces released Fedoo in the local environment with the [integration branch](https://github.com/kmarchais/fedoo/tree/feat/warp-tryout). Simcoon stays at 2.7.1. You need Git and a CUDA device for the nonlinear solves.

```sh
uv venv --python 3.12 --allow-existing
uv pip install ".[plasticity]" "fedoo @ git+https://github.com/kmarchais/fedoo.git@feat/warp-tryout" "simcoon==2.7.1" "simcoon-warp @ git+https://github.com/kmarchais/simcoon-warp.git@main"
```

Repeat the tension test with `uv run --no-project python -m examples.linear --reuse`. Fedoo finds `wp_cg` by name. Both loads use one prepared matrix. [When to invalidate it](solvers.md#multiple-loads-on-a-fixed-matrix)

### J2 plasticity

[Source](https://github.com/kmarchais/fedoo-warp/blob/main/examples/simcoon_j2.py) · Plane strain and 3D

```sh
uv run --no-project python -m examples.simcoon_j2
```

The plate stretches and the cube shears. Look for peak equivalent plastic strains near **0.002735** and **0.003312**, respectively. The material uses `umat=sw.umat`. Fedoo selects the GPU solver with `increment_solver="wp_newton"`. Omit both arguments on a fresh model to run CPU Simcoon and Fedoo.

### Chaboche reversal

[Source](https://github.com/kmarchais/fedoo-warp/blob/main/examples/simcoon_chaboche.py) · [Watch the reversal](gallery.md#chaboche-reversal)

```sh
uv run --no-project python -m examples.simcoon_chaboche --steps-per-leg 8 --max-equivalent-increment 0.004
```

The top face moves along x, turns towards y and reverses. Fedoo takes 32 global increments. The material can subdivide each increment locally. This run gives a peak equivalent plastic strain near **0.024051**. Changing the mesh or load steps changes the peak.

### Elasticity and viscoelasticity

[Source](https://github.com/kmarchais/fedoo-warp/blob/main/examples/simcoon_linear.py) · Same displacement history, three materials

```sh
uv run --no-project python -m examples.simcoon_linear
```

At the end of the ramp, compare the largest absolute xz shear stress. The elastic solid gives **7.150 MPa**, the Zener solid **2.148 MPa** and the two-branch Prony model **4.846 MPa**.

## Material calibration

[Source and setup](https://github.com/kmarchais/simcoon-warp#differentiable-material-calibration) · Run from the **simcoon-warp checkout** with CUDA

```sh
uv venv --python 3.12
uv pip install . scipy
uv run --no-project python -m examples.calibration
```

Fit the yield stress to synthetic measurements. The script compares a Warp gradient with centered differences and recovers **200 MPa** for J2 and Chaboche.

## Periodic gyroid

Back in the **fedoo-warp checkout**, compare four saved designs using NumPy alone.

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.compare
```

Compare `start` with `reserve` to see the effect of optimization. The original `reference` sheet sets the stiffness floors. [Run the search](gyroid.md) · [Independent verification](independent.md#stiffness-reserve)
