# Simulation gallery

The first three films replay converged load steps. Color shows accumulated equivalent plastic strain. The displacement scale affects the display only. [Install the two plugins](examples.md#fedoo-with-simcoon) to run the models.

## Perforated plate

<video controls muted playsinline preload="none" style="width:100%;max-width:520px" aria-label="Plastic strain around the hole" poster="assets/gallery/plate.jpg" src="assets/gallery/plate.mp4"></video>

[Play MP4](assets/gallery/plate.mp4)

The left edge is fixed. The right edge moves 0.3 mm. Plastic strain concentrates above and below the hole. The film shows 9,216 plane-strain triangles and magnifies displacement 25 times.

```sh
uv run --no-project python -m examples.fields plate plate.npz
```

## Chaboche reversal

<video controls muted playsinline preload="none" style="width:100%;max-width:860px" aria-label="Plastic strain and shear stress during load reversal" poster="assets/gallery/chaboche.jpg" src="assets/gallery/chaboche.mp4"></video>

[Play MP4](assets/gallery/chaboche.mp4)

The curves track the two shear reactions divided by the top area. Color shows the element mean. The peak at an individual integration point reaches **0.050456** on this 4,096-element mesh.

```sh
uv run --no-project python -m examples.simcoon_chaboche --nodes 17 --steps-per-leg 32 --max-equivalent-increment 0.004
```

## Gyroid compression

<video controls muted playsinline preload="none" style="width:100%;max-width:520px" aria-label="Plastic strain under the top platen of a graded gyroid" poster="assets/gallery/gyroid.jpg" src="assets/gallery/gyroid.mp4"></video>

[Play MP4](assets/gallery/gyroid.mp4)

The top face moves down by 0.6% of the cell height. Each of the 12,912 tetrahedra displays the mean of four integration points. The plates illustrate the imposed boundary conditions. The model has no contact law.

```sh
uv pip install meshers==0.4.1
uv run --no-project python -m examples.fields gyroid gyroid.npz
```

[Field export](https://github.com/kmarchais/fedoo-warp/blob/main/examples/fields.py) saves the plate and gyroid histories as NumPy archives. Both start at zero load and contain 48 increments. Use a new output name for each run.

| Array | Meaning |
| --- | --- |
| `nodes`, `cells` | Undeformed coordinates and zero-based element connectivity |
| `displacement` | Nodal displacement by step, node and component |
| `plastic` | Dimensionless equivalent plastic strain by step and element |

## Periodic design

<video controls muted playsinline preload="none" style="width:100%;max-width:860px" aria-label="Reference and optimized gyroids rotating together" poster="assets/gallery/topology.jpg" src="assets/gallery/topology.mp4"></video>

[Play MP4](assets/gallery/topology.mp4)

These are two saved shapes viewed from matching angles. The reference has two pore networks. The optimized design has one. The search began from a separate connected cell. [Compare designs](gyroid.md#compare-saved-designs) · [Check all five stiffness floors](independent.md#stiffness-reserve)
