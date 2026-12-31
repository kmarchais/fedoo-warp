# Independent solvers

[CalculiX 2.24](https://www.dhondt.de/) and [scikit-fem 13.1.0](https://scikit-fem.readthedocs.io/en/latest/listofexamples.html) ran on the same vertices and tetrahedra as Warp. The CPU checks run in a separate Python environment. They rebuild periodic constraints by matching opposite faces and assemble their own systems.

## Results

The independent solvers reproduced the scores on matching meshes. The [higher-order check](#stiffness-floor) changes the stiffness verdict for the second update.

The two connected cells use 24 solid and 16 fluid subdivisions per axis. The starting cell has 85,775 solid and 38,378 fluid tetrahedra. The second update has 84,693 solid and 37,980 fluid tetrahedra.

| Quantity | Independent solve | Connected start | Second update |
| --- | --- | ---: | ---: |
| Axial stress, 9 values | CalculiX | 1.44 × 10⁻⁸ | 1.25 × 10⁻⁸ |
| Elastic stiffness, 36 entries | scikit-fem | 1.13 × 10⁻¹⁴ | 8.54 × 10⁻¹⁵ |
| Permeability, 90 entries | scikit-fem | 1.21 × 10⁻¹² | 6.63 × 10⁻¹³ |

Each entry is the maximum absolute difference divided by the peak absolute value from the independent solver for that quantity and design. This avoids dividing by individual shear couplings close to zero. [Download the comparison data](data/independent.csv).

### Compression

CalculiX and Warp both give **61.20256 → 61.41938 MPa** for the weighted stress. The largest absolute difference across all 18 axial stresses is 8.86 × 10⁻⁷ MPa.

- Each axis starts from virgin material. Three equal increments reach 0.6% compression with zero transverse mean strain.
- CalculiX uses C3D4 elements, small displacements and tabulated isotropic hardening. The stress increases from 200 MPa at zero equivalent plastic strain to 1,200 MPa at unit plastic strain.
- Periodic constraint equations prescribe the face displacement jump. One node fixes translation. The comparison integrates element stresses over the unit cell, including the void in the averaging volume.

CalculiX prints seven significant digits per element. Summation over many elements can give closer agreement in the average. These results do not bound local stress errors.

### Elasticity and flow

Six periodic unit strain solves give the 6 × 6 elastic stiffness by virtual work. The linear comparison uses the same displacement order as Warp. The scikit-fem runs used MKL PARDISO for the solid and fluid solves. Each right-hand side passed a relative residual check of 10⁻⁸.

For Stokes flow, scikit-fem integrates the MINI basis by quadrature and keeps all interior velocity unknowns in the system. Warp eliminates those unknowns element by element. Each solve returns the full permeability tensor for three pressure gradients. The ten states comprise one unloaded cell and three increments on each axis.

Warp and scikit-fem give a minimum loaded K/L² of 0.00113300 for the start and 0.00114596 for the update. Worst retention rises from 98.35432% to 98.37555%.

**Scope.** The flow check uses the deformed pore coordinates exported by the example. It tests the Stokes solution and volume normalization. Wall displacement transfer and mesh extension are shared inputs. The comparison gives numerical verification on fixed meshes. Experimental validation would require physical measurements.

## Stiffness floor

The table compares the second update with the **original sheet**. A positive margin means that the updated cell meets the corresponding 100% floor. Both designs use the same material and the same grid resolution. For each design we kept the geometry and tetrahedral connectivity fixed and added midpoint degrees of freedom to the displacement field.

| Grid | Displacement | Ex | Ey | Gxy | Gxz | Gyz |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16 | Linear | +0.5659% | +0.2251% | +0.2134% | +0.3759% | +0.3026% |
| 16 | Quadratic | +0.3645% | +0.0465% | +0.0207% | +0.0426% | **−0.0087%** |
| 24 | Linear | +0.3982% | +0.0764% | +0.0690% | +0.1387% | +0.0837% |
| 24 | Quadratic | +0.3394% | +0.0217% | +0.0128% | +0.0235% | **−0.0286%** |

[Download all modulus pairs and margins (CSV)](data/moduli.csv)

The Gyz margin changes sign on both meshes. At 24 subdivisions the quadratic solutions give 5,259.394 MPa for the sheet and 5,257.888 MPa for the update. The shortfall is 1.506 MPa. The other four protected moduli pass.

The quadratic space contains the linear displacement fields. On each mesh the difference between the linear and quadratic effective stiffness matrices was positive definite, consistent with the extra freedom lowering the minimum elastic energy. The margin depends on the difference between designs, so it can move in either direction.

The **connected start** passed all five quadratic checks at 24 subdivisions. Its smallest margin was +0.1976% for Ey. Its Gyz margin was +0.2859%.

**Decision.** Retain the connected start under the current requirements. The second update fails the 100% Gyz requirement in both quadratic checks. The results do not determine the exact continuum margin. The search still uses linear tetrahedra and the original thresholds.

## Reproduction

Run these commands from the repository root with the [example environment](gyroid.md#install-the-example) already installed. Create a separate Python environment for the independent solvers. Omit PyPardiso if MKL is unavailable. The SciPy SuperLU fallback can take much longer on large meshes.

```sh
uv venv --python 3.12 gyroid-validation/env
uv pip install --python gyroid-validation/env numpy==2.5.5 scipy==1.18.1 scikit-fem==13.1.0 pypardiso==0.4.7
uv run --no-sync -m examples.gyroid.export_case gyroid-validation/start.npz --design start
uv run --no-sync -m examples.gyroid.export_case gyroid-validation/update.npz
```

Run each check for both exports. Replace `<ccx>` with the absolute path to the CalculiX executable. Choose a new output directory for each run. It holds the CalculiX input decks, logs and stress histories.

```sh
uv run --no-project --python gyroid-validation/env -m examples.gyroid.calculix gyroid-validation/update.npz "<ccx>" gyroid-validation/ccx-update
uv run --no-project --python gyroid-validation/env -m examples.gyroid.check_linear gyroid-validation/update.npz
```

### Quadratic elasticity

Use `--solid-only` to skip plasticity and flow, including for the reference sheet with its two pore networks. For the connected start, use the same export with `--design start`. Repeat the original and updated pair at 16 subdivisions with fresh filenames. The quadratic check needs considerably more memory than the linear solve. For each modulus, compute the percentage margin as 100 × (design / original − 1).

```sh
uv run --no-sync -m examples.gyroid.export_case gyroid-validation/original24.npz --design reference --solid-only --solid 24
uv run --no-sync -m examples.gyroid.export_case gyroid-validation/updated24.npz --solid-only --solid 24
uv run --no-project --python gyroid-validation/env -m examples.gyroid.check_linear gyroid-validation/original24.npz --quadratic
uv run --no-project --python gyroid-validation/env -m examples.gyroid.check_linear gyroid-validation/updated24.npz --quadratic
```
