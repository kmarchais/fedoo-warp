# Numerical validation

Two checks address different questions. [Independent solvers](independent.md) test the equations on identical meshes. Refinement tests how the results change when the same shapes are meshed more finely.

## Search with a stiffness reserve

The [search with quadratic verification](gyroid.md#quadratic-verification) used the same connected start, 20/20/60 stress weights and volume cap. All five moduli had to reach **100.05%** of their reference values. On both iterations, the first proposed move passed linear screening and failed quadratic verification. A smaller move passed.

Changes from the connected start to the second accepted design follow. Each row compares two geometries at the same resolution.

| Solid / fluid | Weighted stress | Minimum K/L² | Worst retention | Lowest linear margin |
| --- | ---: | ---: | ---: | ---: |
| 24 / 16 | +0.332% | +0.794% | +0.01306 percentage points | Gxy +0.1186% |
| 28 / 24 | +0.384% | +0.752% | +0.01344 percentage points | Gxy +0.1178% |

On the finer grid, the new design kept 68% of the original search's gain in minimum permeability. Its weighted stress was slightly higher (61.0860 versus 61.0694 MPa). Both gains are measured from the connected start. The original search missed the Gyz floor.

At 28/24 the new cell had 129,982 solid and 121,289 fluid tetrahedra, one connected pore network and a solid fraction of 38.9763% against a 38.9896% cap. The sampled wall and periodicity checks passed. [Quadratic margins by direction](independent.md#stiffness-reserve)

## Mesh sensitivity

In the original search without a reserve, the second update improved all three scores relative to the connected start on each of four mesh pairs. **It failed the Gyz floor in both [quadratic checks](independent.md#stiffness-floor).** The linear tetrahedra used for the search gave a small positive margin even at 48 subdivisions.

![Stress, permeability and retention for the connected start and the second update at four mesh resolutions](assets/refinement.png)

Each label gives the solid and fluid subdivisions per axis. The table compares the second update with the connected start **on the same mesh resolution**. Retention changes are differences between percentages. The last column compares the weakest protected modulus with the reference sheet.

| Solid / fluid | Stress | Minimum K/L² | Retention (percentage points) | Smallest stiffness margin |
| --- | ---: | ---: | ---: | ---: |
| 24 / 16 | +0.354% | +1.144% | +0.02123 | Gxy +0.0690% |
| 28 / 24 | +0.357% | +1.112% | +0.02123 | Gyz +0.0476% |
| 32 / 28 | +0.381% | +1.090% | +0.02087 | Gyz +0.0498% |
| 36 / 32 | +0.366% | +1.083% | +0.02072 | Gyz +0.0092% |

[Download all twelve measurements (CSV)](data/mesh-study.csv) · [Repeat the study](gyroid.md#check-a-design-on-another-grid)

On the finest coupled pair, the updated design used 262,909 solid and 271,159 fluid tetrahedra. Both connected designs passed the geometry, volume and stiffness checks on all four pairs. The reference retained two separate pore networks.

### Interpretation

The last refinement changed the updated design's stress by −0.306%, minimum permeability by +0.332% and retention by −0.00175 percentage points. The stress change is comparable to the improvement being measured. The paired comparisons consistently favor the update, but absolute values still depend on resolution.

These are deterministic calculations with the same three spline fields. Solid and fluid resolution change together, so this study cannot isolate their individual errors. No experimental data were used.

### Stiffness near the constraint

Two further checks used only the solid. All five protected moduli cleared their floors on both meshes. Gyz had the smallest margin in each case.

| Solid subdivisions | Updated Tet4 count | Reference Gyz (MPa) | Updated Gyz (MPa) | Margin |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 354,291 | 5,321.535 | 5,321.681 | +0.00275% |
| 48 | 592,259 | 5,302.366 | 5,302.495 | +0.00244% |

The margin shrank from 0.0476% at 28 subdivisions to 0.00244% at 48. These linear results alone would accept the design. Changing the displacement interpolation reverses that decision at 16 and 24 subdivisions.

To repeat the two checks, run the following code in the example environment. The ratios are in the order Ex, Ey, Gxy, Gxz, Gyz.

```python
import fedoo as fd
from examples.design import moduli
from examples.gyroid.refine import fields
from examples.nucleation import stiffness
from examples.periodic_topology import mesh_field

fd.ModelingSpace("3D")
designs = fields(None)
for n in (40, 48):
    values = {}
    for name in ("reference", "step-2"):
        sheet = mesh_field(designs[name], n)
        values[name] = moduli(stiffness(sheet.mesh))
    ratios = values["step-2"] / values["reference"]
    print(n, ratios[[0, 1, 3, 4, 5]])
```

## Independent checks

### Homogeneous compression

In a homogeneous periodic cube the displacement fluctuation vanishes. For monotone constrained compression of magnitude d, the equivalent trial stress is 2Gd. With shear modulus G, bulk modulus B, yield stress Y and hardening slope H, the closed-form solution is

```text
p = max(2Gd − Y, 0) / (3G + H)
q = 2Gd − 3Gp
axial compression     = Bd + 2q/3
transverse compression = Bd − q/3
```

The FP64 Tet4 solve matched the analytical stress history in all three directions, including the transition to plasticity. The largest absolute component difference divided by the peak absolute analytical stress was 1.18 × 10⁻¹⁶ or less. This checks the uniform material response. It gives no bound on geometric discretization error.

### Poiseuille flow

For a slit of height h in a unit cell, the mean flux over the **entire cell** gives K = h³/12 for unit viscosity and unit pressure gradient. Here h = 0.5. Compressing the cell normal to the slit by 0.6% makes the expected retention 0.994² = 0.988036, since the averaging volume also shrinks.

| Subdivisions per unit length | Relative error in unloaded K | Absolute error in retention |
| ---: | ---: | ---: |
| 4 | 23.929% | 1.12 × 10⁻⁴ |
| 8 | 5.982% | 2.26 × 10⁻⁵ |
| 16 | 1.496% | 5.40 × 10⁻⁶ |
| 32 | 0.374% | 1.33 × 10⁻⁶ |

Halving the mesh spacing reduced the permeability error by a factor of four on this regular slit. This convergence rate applies to the slit test only.

## Reproducibility

The [plane-strain example](solvers.md#plane-strain-with-simcoon) produced a maximum normalized displacement difference of 1.63 × 10⁻¹¹ or less between Fedoo's CPU solve and Warp. This compares the entire displacement field.

Recomputing the original three 28/24 measurements with the [pinned environment](gyroid.md#install-the-example) reproduced volume, stiffness, stress histories and unloaded and loaded permeability tensors within 3.0 × 10⁻¹⁰. Each difference uses the largest absolute discrepancy divided by the largest absolute archived value in the same quantity.

Run the checks from that environment on a CUDA machine.

```sh
uv pip install pytest
uv run --no-sync python -m pytest -q tests/test_multiload.py tests/test_pore_fem.py tests/test_gyroid_demo.py
```

To regenerate the illustrations from the archived fields and CSV, run `uv run tools/gyroid_figures.py`. The plotting dependencies are local to the script.
