# Model and constraints

## One cell, three load histories

A periodic cubic B-spline with 16³ coefficients describes a unit cell. Meshers fits separate linear tetrahedral meshes to the solid and the pore space. Opposite faces share periodic degrees of freedom.

| Quantity | Value |
| --- | --- |
| Young's modulus | 70,000 MPa |
| Poisson's ratio | 0.3 |
| Initial yield stress | 200 MPa |
| Isotropic hardening slope | 1,000 MPa |
| Compressive strain magnitudes | 0.2%, 0.4%, 0.6% |
| Stress weights for x, y, z | 0.2, 0.2, 0.6 |

Each direction starts with virgin material. The solid uses small-strain J2 plasticity with linear isotropic hardening. The two transverse mean strains and the mean shear strains stay zero. This loading differs from a test with traction-free sides.

The stress score combines the **last axial stress** from each history, with compression positive. A larger value means greater resistance at the prescribed strain.

## From displacement to flow

1. Solve each compression increment to equilibrium. Transfer the periodic displacement fluctuation to the closest solid wall triangle for each pore wall node.
2. Extend the wall motion into the pore mesh with a harmonic solve. Add the affine compression and check that all tetrahedra retain their orientation.
3. Solve Stokes flow with no slip at the wall and three independent unit driving gradients. A condensed MINI element uses linear pressure and bubble-enriched velocity. Each disconnected pressure network needs its own gauge.

The calculation is one-way. Pressure does not load the solid, and the model includes neither contact nor pore closure by contact. The code evaluates the unloaded geometry and nine compressed states in double precision.

## Two flow scores

For each load direction and strain, the diagonal entries of the permeability tensor give three axial measurements. The two scores take independent minima over all 27 measurements.

| Score | Computation |
| --- | --- |
| Minimum loaded permeability | Smallest Kᵢᵢ/L², with L the original cell length. |
| Worst retention | Smallest Kᵢᵢ under load divided by the **same design's** unloaded Kᵢᵢ in that flow direction. |

Permeability uses the current total cell volume. The minimum absolute permeability and worst retention can occur in different states. The CSV stores retention as a fraction. The console displays a percentage.

## Acceptance

The search requires higher minimum permeability and higher worst retention without reducing the weighted stress. It checks all of the following.

- Volume fraction at or below the reference on each solid grid.
- Ex, Ey, Gxy, Gxz and Gyz each at least 100% of the corresponding reference modulus. The moduli come from the diagonal of the inverse homogenized stiffness, using engineering shear.
- One connected periodic pore network. The code tests lattice connectivity at 96³ and 128³ samples, the fitted interface and the pore mesh.
- A sampled wall-thickness test with diameter 0.06 L on the 128³ lattice. The filter allows one voxel of radial discrepancy. This does not certify a manufacturing tolerance.

The second solid mesh checks geometry and elastic constraints. Use [independent remeshing](gyroid.md#check-a-design-on-another-grid) to repeat the nonlinear histories and flow solves.

### Stiffness reserve

With `--stiffness-margin 0.05`, each of the five ratios must reach **1.0005** in three calculations. Warp checks linear displacements on both solid grids. For designs that improve the scores, scikit-fem checks quadratic displacements on the freshly fitted search mesh. Each check uses the reference modulus at the same resolution and displacement order. The connected start must pass too.

The optimizer uses the smaller of the linear and quadratic ratios on the search grid for each modulus. It can spend half the remaining logarithmic surplus above the requested floor in a proposed step. The final decision uses recomputed stiffness. If a trial fails, the search tries a smaller move.

The reserve is a design constraint. It does not bound discretization error. Only elastic stiffness uses quadratic displacements. The plasticity and flow calculations keep their original elements and solver tolerances.

## Derivatives and reuse

Shape derivatives apply locally while connectivity stays fixed. The search can change connectivity when it remeshes. During a preview, the solver can share the flow sparsity pattern if periodic node groups match. It recomputes matrix coefficients and numerical preconditioners. Every accepted design uses fresh meshes.

The `max_closure_drift` column records the largest absolute change in the sum of solid and pore volume fractions from the unloaded pair. It measures drift between independently fitted meshes. It does not measure stress or permeability error.

## Solver details

For meshes with at least 4,096 nodes, an auxiliary regular grid helps conjugate gradients correct long-range displacement errors. The tetrahedral mesh determines equilibrium and sensitivities. The first compression increment can use an elastic predictor. Each increment still has to satisfy the force criterion.

Meshers 0.4.1 evaluates the spline through Warp CPU callbacks. The example also recognizes the native evaluator in [Meshers f2115c5](https://github.com/kmarchais/meshers/commit/f2115c541132f152585951639515872f7f724c2f). The validation data use the pinned release.
