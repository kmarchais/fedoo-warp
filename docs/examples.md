# Simulation examples

Run from the fedoo-warp checkout. Each clip uses the settings in its command. Expand **Show the simulation code** to read the script.

```sh
uv venv --python 3.12
uv pip install . "fedoo==1.3.0"
```

## Linear tension

A 1 mm square stretches under 100 and 200 MPa. The right edge moves **0.47619 and 0.95238 µm**. The script checks both displacement components at every node against Hooke’s law.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="Linear tension" poster="assets/gallery/linear.jpg" src="assets/gallery/linear.mp4"></video>

```sh
uv run --no-project python -m examples.linear --device cpu
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/linear.py) · [Download MP4](assets/gallery/linear.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/linear.py"
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) once, then run this command.

    ```sh
    uv run --no-project python -m videos.gallery.make linear
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)

Omit `--device cpu` to run on CUDA. The dots mark the two solves and the unloaded state.

## Fedoo with Simcoon

The nonlinear examples use CUDA, [Fedoo’s proposed solver hooks](https://github.com/kmarchais/fedoo/tree/feat/warp-tryout) and released Simcoon. Run once in the same environment.

```sh
uv pip install ".[plasticity]" "fedoo @ git+https://github.com/kmarchais/fedoo.git@feat/warp-tryout" "simcoon==2.7.1" "simcoon-warp @ git+https://github.com/kmarchais/simcoon-warp.git@main"
```

To reuse one prepared matrix for the two tension solves, run `uv run --no-project python -m examples.linear --reuse`. [Matrix reuse](solvers.md#multiple-loads-on-a-fixed-matrix)

## J2 plasticity

Compare a stretched plane-strain plate with a sheared cube. After four increments the peak plastic strains are **0.002735** and **0.003312**.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="J2 plasticity" poster="assets/gallery/j2.jpg" src="assets/gallery/j2.mp4"></video>

```sh
uv run --no-project python -m examples.simcoon_j2
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/simcoon_j2.py) · [Download MP4](assets/gallery/j2.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/simcoon_j2.py"
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) once, then run this command.

    ```sh
    uv run --no-project python -m videos.gallery.make j2
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)

The batch uses `umat=sw.umat`. Fedoo finds the installed solver by name with `increment_solver="wp_newton"`. Omit both arguments on a fresh model to run the CPU reference.

## Perforated plate

The right edge moves 0.3 mm. Plastic strain concentrates above and below the hole. The film magnifies displacements 25 times.

<video controls muted playsinline preload="none" style="width:100%;max-width:440px" aria-label="Perforated plate" poster="assets/gallery/plate.jpg" src="assets/gallery/plate.mp4"></video>

```sh
uv run --no-project python -m examples.fields plate plate.npz
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/fields.py) · [Download MP4](assets/gallery/plate.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/fields.py"
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) once, then run this command.

    ```sh
    uv run --no-project python -m videos.gallery.make plate
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)

The archive contains undeformed nodes, connectivity, nodal displacements and equivalent plastic strain for the unloaded state and 48 increments. Choose a new filename on each run.

## Chaboche reversal

The top face changes direction twice. The curves show mean shear stress in x and y. Colors show element averages. The peak plastic strain at a single integration point reaches **0.050456**.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="Chaboche reversal" poster="assets/gallery/chaboche.jpg" src="assets/gallery/chaboche.mp4"></video>

```sh
uv run --no-project python -m examples.simcoon_chaboche --nodes 17 --steps-per-leg 32 --max-equivalent-increment 0.004
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/simcoon_chaboche.py) · [Download MP4](assets/gallery/chaboche.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/simcoon_chaboche.py"
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) once, then run this command.

    ```sh
    uv run --no-project python -m videos.gallery.make chaboche
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)

This replay uses 4,096 Hex8 elements and 128 global increments. [Local substeps](solvers.md#chaboche-substeps) refine the constitutive update within an increment.

## Elasticity and viscoelasticity

Shear the same cube with three materials. The final peak absolute xz stresses are **7.150 MPa** for the elastic solid, **2.148 MPa** for Zener and **4.846 MPa** for the two-branch Prony model.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="Elasticity and viscoelasticity" poster="assets/gallery/visco.jpg" src="assets/gallery/visco.mp4"></video>

```sh
uv run --no-project python -m examples.simcoon_linear
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/simcoon_linear.py) · [Download MP4](assets/gallery/visco.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/simcoon_linear.py"
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) once, then run this command.

    ```sh
    uv run --no-project python -m videos.gallery.make visco
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)



## Gyroid compression

The top face moves down by 0.6% of the cell height. Each Tet4 displays the mean plastic strain at four integration points. The plates illustrate the displacement constraints. The model has no contact law.

<video controls muted playsinline preload="none" style="width:100%;max-width:440px" aria-label="Gyroid compression" poster="assets/gallery/gyroid.jpg" src="assets/gallery/gyroid.mp4"></video>

```sh
uv pip install meshers==0.4.1
uv run --no-project python -m examples.fields gyroid gyroid.npz
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/fields.py) · [Download MP4](assets/gallery/gyroid.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/fields.py"
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) once, then run this command.

    ```sh
    uv run --no-project python -m videos.gallery.make gyroid
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)



## Nonlinear shape optimization

At 0.6% compression, the reaction of a 1 mm gyroid rose from **36.17 to 42.17 N (+16.6%)** at constant solid volume. The walls moved inside the unit cell. Nodes on the six outer planes stayed fixed, and the 12,912 tetrahedra kept the same connectivity.

<video controls muted playsinline preload="none" style="width:100%" aria-label="Gyroid shape updates, cross section and measured compression force" poster="assets/gallery/shape.jpg" src="assets/gallery/shape.mp4"></video>

The 3D view shows the **unloaded geometry** at true scale. Color measures how far each node moved from its initial position. At z = 0.85 mm, orange traces the original walls and teal traces the current walls. Only the geometry interpolates between updates. The graph shows the last accepted force.

After the [Fedoo with Simcoon setup](#fedoo-with-simcoon), run the seven updates on CUDA.

```sh
uv pip install meshers==0.4.1
uv run --no-project python -m examples.resident_shape --cells 12 --order 3 --iterations 7
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/resident_shape.py) · [Nonlinear adjoint](https://github.com/kmarchais/fedoo-warp/blob/main/examples/resident_adjoint.py) · [Download MP4](assets/gallery/shape.mp4)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/resident_shape.py"
    ```

??? example "Check the force and the shape derivative"

    Each design starts from virgin J2 material and undergoes three equal compression increments. Newton uses mixed precision. The FP64 adjoint differentiates the final reaction through all three increments. A centered finite difference checks the first search direction.

    The two endpoint reactions agreed with a separate Fedoo and Simcoon CPU solve to within 1.6 × 10⁻¹² relative error. The smallest element volume ratio reached 0.60003 after seven updates. An eighth search found no improving step within the quality limits. This result applies to this discretization and loading path.

    To compare the two endpoint reactions with Fedoo’s direct CPU solver and the Simcoon C++ law, run this from the same checkout.

    ```python
    import fedoo as fd

    from examples.gyroid_shape import DEPTHS, STRENGTH
    from examples.nonlinear_adjoint import reference
    from examples.resident_shape import optimize

    history = []
    mesh = optimize(12, 3, 7, history=history)
    for nodes, reaction in (history[0], history[-1]):
        design = fd.Mesh(nodes, mesh.elements, "tet4")
        cpu = reference(design, DEPTHS, STRENGTH)[-1]
        print(reaction, cpu, abs(reaction / cpu - 1))
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) for Blender, Pillow and FFmpeg.

    ```sh
    uv pip install meshers==0.4.1
    uv run --no-project python -m videos.gallery.make shape
    ```

    [Recording script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/record.py) · [Blender scene](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/scene.py) · [Plots and encoding](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/compose.py)

## Topology optimization with remeshing

A vertical bridge forms in the gyroid, then five wall updates redistribute the material. At 0.6% compression, the reaction rose from **38.63 to 51.74 N (+33.9%)**. Every design stayed within the initial solid volume.

<video controls muted playsinline preload="none" style="width:100%" aria-label="Seven independently meshed gyroids with an axial section and measured reactions" poster="assets/gallery/remesh.jpg" src="assets/gallery/remesh.mp4"></video>

The section cuts through the bridge at y = 0.125 mm. Orange traces the original walls. Teal shows the current tetrahedral mesh. Each update switches to a new mesh with its own nodes and connectivity.

After the [Fedoo with Simcoon setup](#fedoo-with-simcoon), run the search and check the endpoints on a finer mesh.

```sh
uv pip install meshers==0.4.1
uv run --no-project python -m examples.periodic_topology --cells 16 --iterations 5 --verify-cells 24
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/periodic_topology.py) · [Download MP4](assets/gallery/remesh.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/periodic_topology.py"
    ```

??? example "Check topology and force"

    The bridge location is prescribed. A nonlinear adjoint guides the next five steps. Meshers rebuilds every trial from a periodic spline. Each mesh starts a fresh three-increment J2 simulation between compression platens. Newton uses mixed precision and the adjoint uses FP64.

    The periodic Euler characteristic (χ) changed from −8 to −9 at update 1 and returned to −8 at update 5. Counts on the tetrahedral mesh and a 128³ grid agreed at all seven designs. The pore space remained disconnected. This example optimizes the reaction of a single specimen.

    | Mesh | Initial | Final | Gain |
    | --- | ---: | ---: | ---: |
    | Design, 16 subdivisions per axis | 38.63 N | 51.74 N | 33.9% |
    | Verification, 24 subdivisions per axis | 37.11 N | 50.24 N | 35.4% |

    At the design resolution, a separate Fedoo and Simcoon CPU solve matched both endpoint reactions within 3.9 × 10⁻¹² relative error. This checks solver agreement on the same meshes.

    The finer check refits the level threshold to the material budget. It uses 85,856 and 84,595 tetrahedra. Both endpoints passed the sampled 0.06 mm wall screen. This screen can miss thin features between samples.

    ```python
    import fedoo as fd

    from examples.gyroid_shape import DEPTHS, STRENGTH
    from examples.nonlinear_adjoint import reference
    from examples.periodic_topology import mesh_euler, optimize

    fd.ModelingSpace("3D")
    history = []
    optimize(16, 5, "EPICP", 0.06, history=history)
    for sheet, reaction in history:
        print(sheet.mesh.n_elements, mesh_euler(sheet.mesh), reaction)
    for sheet, reaction in (history[0], history[-1]):
        cpu = reference(sheet.mesh, DEPTHS, STRENGTH)[-1]
        print(reaction, cpu, abs(reaction / cpu - 1))
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) for Blender, Pillow and FFmpeg.

    ```sh
    uv pip install meshers==0.4.1
    uv run --no-project python -m videos.gallery.make remesh
    ```

    [Recording script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/record.py) · [Blender scene](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/scene.py) · [Plots and encoding](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/compose.py)

## Automatic nucleation with connected porosity

The optimizer opens a passage between the gyroid’s two pore networks. Four wall updates recover **57% of the lost compressive stress** on the design mesh. The passage stays open through all four updates.

<video controls muted playsinline preload="none" style="width:100%" aria-label="Two pore networks join at a new opening in a periodic gyroid. The plot tracks weighted compressive stress through four wall updates." poster="assets/gallery/pores.jpg" src="assets/gallery/pores.mp4"></video>

The circle marks the same spot in each horizontal slice. Dark blue is solid. Orange and teal identify separate pores in 3D. A single color means the pores connect across the periodic cell.

| Weighted stress at 0.6% compression | Original | Passage opened | Final |
| --- | ---: | ---: | ---: |
| Design, 16 subdivisions per axis | 63.52 MPa | 61.66 MPa | 62.72 MPa |
| Verification, 24 subdivisions per axis | 62.32 MPa | 60.21 MPa | 61.34 MPa |

The finer mesh gives **53% recovery**. The final stress is 1.6% below the disconnected original. The solid volume stays within budget and all five protected elastic moduli meet their original values.

After the [Fedoo with Simcoon setup](#fedoo-with-simcoon), run the search and finer check together.

```sh
uv pip install meshers==0.4.1
uv run --no-project python -m examples.pore_nucleation
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/pore_nucleation.py) · [Download MP4](assets/gallery/pores.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/pore_nucleation.py"
    ```

??? example "Selection and checks"

    The search ranks potential opening sites on the wall using the constrained adjoint direction. It tries up to five sites with a fixed opening profile and keeps the first feasible one. Here it selected (0, 0, 0.75) mm, on a periodic edge. The solid’s periodic Euler characteristic changed from −8 to −9.

    Each trial gets a new tetrahedral mesh. The pore space must form one network spanning x, y and z on both 96³ and 128³ grids and pass a periodic interface check on the mesh. The 0.06 mm wall screen is sampled. Connectivity alone gives no permeability estimate.

    Three independent periodic FP64 J2 solves compress the cell along x, y and z with zero transverse average strains. The score weights the final compressive stresses by 20%, 20% and 60%. Each mesh resolution uses its own original gyroid for the volume cap and the floors on Ex, Ey, Gxy, Gxz and Gyz.

??? example "Recreate this video"

    Follow the [video setup](gallery.md) for Blender, Pillow and FFmpeg.

    ```sh
    uv pip install meshers==0.4.1
    uv run --no-project python -m videos.gallery.make pores
    ```

    [Recording script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/record.py) · [Blender scene](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/scene.py) · [Plots and encoding](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/compose.py)

## Permeability under compression

At 0.6% compression along z, the [connected gyroid](#automatic-nucleation-with-connected-porosity) retains **98.34% of its permeability along z**. It retains 99.23% along x and 99.24% along y.

<video controls muted playsinline preload="none" style="width:100%" aria-label="Steady flow through a compressed gyroid with directional permeability and a plot of retention along z" poster="assets/gallery/flow.jpg" src="assets/gallery/flow.mp4"></video>

The streamlines show flow driven along z. Color gives speed relative to the fastest sample across all four states. The pulses show direction. Each load step is a separate steady flow solution. The video shows the actual deformation without magnification.

| Compression at 0.6% | Flow along x | Flow along y | Flow along z |
| --- | ---: | ---: | ---: |
| Along x | 98.36% | 99.20% | 99.24% |
| Along y | 99.21% | 98.35% | 99.24% |
| Along z | 99.23% | 99.24% | 98.34% |

Each column uses that direction’s unloaded permeability as its baseline. The script reruns the opening and four wall updates, then tests the final design along each axis.

Complete the [Fedoo with Simcoon setup](#fedoo-with-simcoon) first.

```sh
uv pip install meshers==0.4.1
uv run --no-project python -m examples.permeability
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/permeability.py) · [Download MP4](assets/gallery/flow.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/permeability.py"
    ```

??? example "Flow model and mesh checks"

    Each axis starts from virgin material. The FP64 periodic J2 solver imposes 0.2%, 0.4% and 0.6% compression at zero transverse mean strain. The wall displacement moves the pore mesh. Three no-slip Stokes solves per state give the permeability tensor. Fluid pressure does not load the solid. [Model and assumptions](model.md#from-displacement-to-flow)

    The video uses 129,621 solid and 121,103 fluid tetrahedra. The table compares two mesh pairs for the same spline. L is the original cell length.

    | Solid / pore subdivisions | Unloaded Kzz/L² | At 0.6% along z | Retained |
    | --- | ---: | ---: | ---: |
    | 24 / 16 | 0.00115021 | 0.00113127 | 98.353% |
    | 28 / 24 | 0.00118254 | 0.00116296 | 98.345% |

    Refinement shifts absolute permeability by about 2.8%. Retention changes by 0.008 percentage points. The optimizer targeted compression with a connectivity constraint. Permeability was measured afterward.

??? example "Recreate this video"

    Follow the [video setup](gallery.md) for Blender, Pillow and FFmpeg.

    ```sh
    uv run --no-project python -m videos.gallery.make flow
    ```

    [Streamline tracing](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/flow.py) · [Blender scene](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/scene.py) · [Plots and encoding](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/compose.py)

## Coupled mechanical and hydraulic optimization

Two wall updates raised compression resistance by **0.384%** and minimum permeability by **0.752%** at the same volume cap. Worst retention rose from 98.3457% to 98.3592%.

<video controls muted playsinline preload="none" style="width:100%" aria-label="Equivalent plastic strain and flow through the same gyroid at each accepted optimization step" poster="assets/gallery/coupled.jpg" src="assets/gallery/coupled.mp4"></video>

Both views show the same design under 0.6% compression along z. The left shows accumulated plastic strain. The right shows flow driven along z, with speed relative to the fastest sample across all three designs. The scores below the views cover **all three loading directions**.

Peak equivalent plastic strain rose from 1.90% to 2.12% in the z test. This local maximum depends on the mesh. The optimizer constrains stiffness and volume but puts no limit on local strain.

The baseline is the [connected start of the stiffness-reserve study](gyroid.md#compare-saved-designs). It differs from the gyroid in the preceding video.

### Compare without a GPU

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.compare --coupled
```

[Optimization script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/gyroid/__main__.py) · [Update rule](https://github.com/kmarchais/fedoo-warp/blob/main/examples/flow_design.py) · [Download MP4](assets/gallery/coupled.mp4)

??? example "Run the optimization"

    Complete the [gyroid setup](gyroid.md#install-the-example) first. Use a new output directory for each search.

    ```sh
    uv pip install scikit-fem==13.1.0 pypardiso==0.4.7
    uv run --no-sync python -m examples.gyroid --stiffness-margin 0.05 --parallel-mesh --reuse-tets --output verified
    uv run --no-sync python -m examples.gyroid.compare verified
    ```

    The search uses 24 solid and 16 pore subdivisions per axis. The video replays the saved shapes on finer 28/24 meshes. [Repeat the refinement](gyroid.md#check-a-design-on-another-grid)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/gyroid/__main__.py"
    ```

??? example "How the optimizer accepts a step"

    The search combines mechanical and hydraulic shape derivatives. Each trial must increase minimum permeability and worst retention while maintaining weighted compressive stress. The stress weights are 20% x, 20% y and 60% z.

    The pores must stay connected. The original gyroid sets the volume cap and the five stiffness floors. Both first proposals failed the quadratic stiffness check. Smaller moves kept Ex, Ey, Gxy, Gxz and Gyz at least 0.05% above their reference values.

    The two flow scores take separate minima over 27 measurements. For the final design, the lowest absolute permeability occurs along y under y compression. The lowest fraction retained occurs along z under z compression. Pressure does not feed back into the solid.

    [Model and constraints](model.md) · [Mesh sensitivity](validation.md#search-with-a-stiffness-reserve) · [Independent checks](independent.md#stiffness-reserve)

??? example "Recreate this video"

    Follow the [video setup](gallery.md) and [gyroid setup](gyroid.md#install-the-example). The recorder uses the three bundled spline fields. It solves the mechanical and flow problems again at each step.

    ```sh
    uv run --no-sync python -m videos.gallery.make coupled
    ```

    [Field recovery](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/coupled.py) · [Blender scene](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/scene.py) · [Plots and encoding](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/compose.py)

## Pareto optimization

The midpoint carries **0.77% more compressive stress** and improves permeability in **all 27 load and flow cases**. It retains 98.347% of its unloaded permeability in the worst case, down from 98.364%.

<video controls muted playsinline preload="none" style="width:100%" aria-label="Plastic strain in six gyroids alongside their compression, permeability and retention trade-offs" poster="assets/gallery/pareto.jpg" src="assets/gallery/pareto.mp4"></video>

Each point represents a separate design. Up means higher stress at the same compression. Right means higher minimum permeability. The colors show equivalent plastic strain under z compression on a fixed scale.

The baseline is **iteration 8** of the connected gyroid search. None of the five verified alternatives beats it on all three objectives. The retention design keeps a larger fraction of its initial flow capacity, but its minimum permeability drops by 4.40%.

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.pareto
```

[Run the search](gyroid.md#pareto-search) · [Recreate the film](gallery.md#pareto-video) · [Download MP4](assets/gallery/pareto.mp4)

??? example "Select the Pareto front with NumPy"

    ```{.python}
    --8<-- "examples/gyroid/pareto.py"
    ```

??? example "Optimize and verify the geometry"

    ```{.python}
    --8<-- "examples/gyroid/search_pareto.py"
    ```

## Differentiable gyroid

How much stiffness can the same mass provide? Moving material toward the thinner upper layer raises axial stiffness from **2,915 to 3,166 N/mm (+8.6%)**. The mesh stays fixed. The colors show relative density, with a volume-weighted mean of 65%.

<video controls muted playsinline preload="none" style="width:100%" aria-label="Gyroid density and axial stiffness with the gradient shown in orange" poster="assets/gallery/gradient.jpg" src="assets/gallery/gradient.mp4"></video>

The orange tangent measures the change in stiffness per percentage point of upper density. It flattens near 75.17%. The video samples 91 designs between the uniform cell and the optimum, with one FP64 solve per design.

```sh
uv pip install meshers==0.4.1
uv run --no-project python -m examples.graded_gyroid
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/graded_gyroid.py) · [Download MP4](assets/gallery/gradient.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/graded_gyroid.py"
    ```

??? example "How the gradient is computed"

    Fedoo assembles the two regional stiffness matrices. Warp solves equilibrium and differentiates the elastic energy at fixed displacements. At equilibrium the energy is stationary with respect to the free displacements. The script checks the gradient against two perturbed solves before optimization.

    ```{.python}
    --8<-- "examples/inverse_cube.py"
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) and the [Fedoo with Simcoon setup](#fedoo-with-simcoon) for the shared recorder.

    ```sh
    uv pip install meshers==0.4.1
    uv run --no-project python -m videos.gallery.make gradient
    ```

    [Recording script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/record.py)

## Periodic gyroid

Two saved geometries rotate at the same angle. The reference has two pore networks, the optimized cell has one. The search started from a separate connected cell.

<video controls muted playsinline preload="none" style="width:100%;max-width:840px" aria-label="Periodic gyroid" poster="assets/gallery/topology.jpg" src="assets/gallery/topology.mp4"></video>

```sh
uv run --isolated --no-project --with numpy -m examples.gyroid.compare
```

[Simulation script](https://github.com/kmarchais/fedoo-warp/blob/main/examples/gyroid/compare.py) · [Download MP4](assets/gallery/topology.mp4) · [Video setup](gallery.md)

??? example "Show the simulation code"

    ```{.python}
    --8<-- "examples/gyroid/compare.py"
    ```

??? example "Recreate this video"

    Follow the [video setup](gallery.md) once, then run this command.

    ```sh
    uv run --no-project python -m videos.gallery.make topology
    ```

    [Video script](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/make.py)

Compare `start` with `reserve` using NumPy alone. The reference sets the stiffness floors. [Run the search](gyroid.md) · [Quadratic verification](independent.md#stiffness-reserve)

## Material calibration

[Fit a yield stress with simcoon-warp](https://kmarchais.github.io/simcoon-warp/#material-calibration). Both laws recover 200 MPa. The video plots error against the synthetic target. Values below 10⁻⁸ MPa share the bottom of the scale.

<video controls muted playsinline preload="none" style="width:100%" aria-label="Yield stress calibration" poster="assets/gallery/calibration.jpg" src="assets/gallery/calibration.mp4"></video>

[Calibration script](https://github.com/kmarchais/simcoon-warp/blob/main/examples/calibration.py) · [Download MP4](assets/gallery/calibration.mp4) · [Video script and commands](gallery.md#material-plots)
