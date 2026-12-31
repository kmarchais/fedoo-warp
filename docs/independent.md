# Independent solvers

[CalculiX 2.24](https://www.dhondt.de/) and [scikit-fem 13.1.0](https://scikit-fem.readthedocs.io/en/latest/listofexamples.html) ran on the same vertices and tetrahedra as Warp. The CPU solvers rebuild periodic constraints by matching opposite faces and assemble their own systems.

## Results

The independent solvers reproduced the scores on matching meshes. The original search missed one [quadratic stiffness floor](#stiffness-floor). The [search with a reserve](#stiffness-reserve) passed all five at two resolutions.

These comparisons use 24 solid and 16 fluid subdivisions per axis. The mesh counts are 85,775 solid and 38,378 fluid tetrahedra at the start, 84,693 and 37,980 after the original search, and 86,358 and 38,158 with the reserve.

| Quantity | Independent solve | Connected start | Original search | With reserve |
| --- | --- | ---: | ---: | ---: |
| Axial stress, 9 values | CalculiX | 1.44 × 10⁻⁸ | 1.25 × 10⁻⁸ | 4.14 × 10⁻⁹ |
| Linear stiffness, 36 entries | scikit-fem | 1.13 × 10⁻¹⁴ | 8.54 × 10⁻¹⁵ | 8.24 × 10⁻¹⁵ |
| Permeability, 90 entries | scikit-fem | 1.21 × 10⁻¹² | 6.63 × 10⁻¹³ | 1.52 × 10⁻¹² |

Each entry is the maximum absolute difference divided by the peak absolute value from the independent solver for that quantity and design. This avoids dividing by individual shear couplings close to zero. [Download the comparison data](data/independent.csv).

### Compression

CalculiX and Warp both give **61.20256 → 61.40588 MPa** for the weighted stress from the connected start to the design with a reserve. Their largest absolute difference across the nine axial stresses of that design is 2.56 × 10⁻⁷ MPa.

- Each axis starts from virgin material. Three equal increments reach 0.6% compression with zero transverse mean strain.
- CalculiX uses C3D4 elements, small displacements and tabulated isotropic hardening. The stress increases from 200 MPa at zero equivalent plastic strain to 1,200 MPa at unit plastic strain.
- Periodic constraint equations prescribe the face displacement jump. One node fixes translation. The comparison integrates element stresses over the unit cell, including the void in the averaging volume.

CalculiX prints seven significant digits per element. Summation over many elements can give closer agreement in the average. These results do not bound local stress errors.

### Elasticity and flow

Six periodic unit strain solves give the 6 × 6 elastic stiffness by virtual work. The linear comparison uses the same displacement order as Warp. The scikit-fem runs used MKL PARDISO for the solid and fluid solves. Each right-hand side passed a relative residual check of 10⁻⁸.

For Stokes flow, scikit-fem integrates the MINI basis by quadrature and keeps all interior velocity unknowns in the system. Warp eliminates those unknowns element by element. Each solve returns the full permeability tensor for three pressure gradients. The ten states comprise one unloaded cell and three increments on each axis.

Warp and scikit-fem agree on minimum loaded K/L² and worst retention. With the reserve, the minimum rises from 0.00113300 to 0.00114200 and retention rises from 98.35432% to 98.36738%.

**Scope.** The flow check uses the deformed pore coordinates exported by the example. It tests the Stokes solution and volume normalization. Wall displacement transfer and mesh extension are shared inputs. The comparison gives numerical verification on fixed meshes. Experimental validation would require physical measurements.

## Stiffness floor

The table compares the second update of the original search with the **original sheet**. A positive margin means that the updated cell meets the corresponding 100% floor. Both designs use the same material and the same grid resolution. For each design we kept the geometry and tetrahedral connectivity fixed and added midpoint degrees of freedom to the displacement field.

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

## Stiffness reserve

**Select the design saved as `reserve`.** It passed the requested +0.05% margin on all five moduli. The table gives the percentage above the original sheet for the second accepted design in the new search.

| Grid | Displacement | Ex | Ey | Gxy | Gxz | Gyz |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 24 | Linear | +0.8738% | +0.1360% | +0.1186% | +0.2020% | +0.1449% |
| 24 | Quadratic | +0.8639% | +0.1143% | **+0.0791%** | +0.1195% | +0.0818% |
| 28 | Linear | +0.9116% | +0.1838% | +0.1178% | +0.1906% | +0.1380% |
| 28 | Quadratic | +0.8616% | +0.1114% | **+0.0798%** | +0.1181% | +0.0829% |

The search checked linear stiffness on both grids and quadratic stiffness at 24 subdivisions. After selection, we rebuilt the reference and the candidate at 28 subdivisions and repeated all six unit-strain solves with quadratic displacements. Gxy was closest to the limit. It reached 5,262.991 MPa against 5,258.793 MPa for the reference.

[Download the margins (CSV)](data/reserve.csv) · [Stress and flow on both grids](validation.md#search-with-a-stiffness-reserve)

Both quadratic checks use piecewise planar boundaries. Agreement across these meshes does not establish a continuum lower bound or account for manufacturing variation.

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

### Verify a saved geometry

Pass a search step or the bundled reserve design to `--candidate`. Only its spline coefficients enter the solve. For the finer quadratic check, remesh both geometries at 28 subdivisions.

```sh
uv run --no-sync -m examples.gyroid.export_case gyroid-validation/ref28.npz --design reference --solid-only --solid 28
uv run --no-sync -m examples.gyroid.export_case gyroid-validation/reserve28.npz --candidate examples/gyroid/data/reserve.npz --solid-only --solid 28
uv run --no-project --python gyroid-validation/env -m examples.gyroid.check_linear gyroid-validation/ref28.npz --quadratic
uv run --no-project --python gyroid-validation/env -m examples.gyroid.check_linear gyroid-validation/reserve28.npz --quadratic
```

Compare each Tet10 modulus with the corresponding Tet10 reference. For this run, the required ratio is 1.0005 except for Ez. To check compression and flow, export the candidate without `--solid-only` on the default 24/16 grid and use the two commands under [Reproduction](#reproduction).
