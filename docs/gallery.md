# Making the videos

[Watch the simulations and read their code](examples.md) · [Download the renderer source](https://github.com/kmarchais/fedoo-warp/tree/main/videos/gallery)

Run from the fedoo-warp checkout. The renderer writes a folder per case under `videos/gallery/build`. The plugin itself has no video dependencies.

## Setup

Install [the example you want to run](examples.md) and FFmpeg with libx264. Install Pillow for the labels. For 3D, put Blender on your PATH or pass `--blender` with its executable path. The scenes were tested in Blender 5.3.

```sh
uv pip install "pillow>=11"
uv run --no-project python -m videos.gallery.make linear
```

## Fedoo models

Choose one command. The first two clips plot results at the four accepted increments. The others use Blender.

```sh
uv run --no-project python -m videos.gallery.make j2
uv run --no-project python -m videos.gallery.make visco
uv run --no-project python -m videos.gallery.make plate
uv run --no-project python -m videos.gallery.make chaboche
uv pip install meshers==0.4.1
uv run --no-project python -m videos.gallery.make gyroid
uv run --no-project python -m videos.gallery.make gradient
uv run --no-project python -m videos.gallery.make shape
uv run --no-project python -m videos.gallery.make remesh
uv run --no-project python -m videos.gallery.make pores
uv run --no-project python -m videos.gallery.make flow
uv run --no-project python -m videos.gallery.make coupled
uv run --no-project python -m videos.gallery.make topology
```

For `shape` and `remesh`, keep the section archive with the frames. It contains the plane intersections used to draw the outlines. The `shape` archive stores eight sets of nodes with shared connectivity. The `remesh` archive stores a separate mesh and level set for each design.

For `pores`, the recording stores each tetrahedral mesh and a slice through the selected passage. Each color identifies one connected region of the full 3D periodic pore grid.

For `flow`, the script reconstructs the interior velocity of each fluid tetrahedron and checks the integrated flux against the permeability tensor. It traces selected paths through the steady field. Pulse timing is illustrative. The deformation is shown at physical scale.

For `coupled`, the recorder remeshes the connected start and both accepted updates. Simcoon-Warp replays all three increments along z. The recorder compares the volume integral of the axial stress with the periodic solver at every increment. Both color scales stay fixed between designs.

Cycles renders on the CPU by default. Add `--device OPTIX` for a supported NVIDIA GPU. This selects the renderer only. The nonlinear simulations still use CUDA.

Each scene keeps its measured arrays, editable Blender file, PNG frames, poster and MP4 together. You can resume an interrupted render with the same command. **Use a fresh output directory after changing the model or camera** so the renderer cannot reuse old data or frames.

```sh
uv run --no-project python -m videos.gallery.make plate --output build/second-run
```

## Pareto video

Follow the [gyroid setup](gyroid.md#install-the-example) and install [the video tools](#setup). The six designs ship with the example. Rendering them does not require running the optimizer.

```sh
uv run --no-sync python -m videos.gallery.make pareto --device OPTIX
```

The [recorder](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/coupled.py) remeshes each spline. It checks all nine stress values and the unloaded and loaded permeability tensors against the archive. Simcoon-Warp recovers the plastic strain under z compression. Blender rotates each deformed mesh at physical scale. The chart zooms in after the retention design.

To change the labels, edit the `pareto` section of the [caption file](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/texts.toml) and repeat the command with `--stage compose`.

## Material plots

Run the first command in the simcoon-warp checkout with the [material example dependencies](https://github.com/kmarchais/simcoon-warp#material-examples). Use a new archive name each time. The commands assume neighboring checkouts.

```sh
uv run --no-project python -m examples.measurements materials.npz
cd ../fedoo-warp
uv run --isolated --no-project --with numpy --with "pillow>=11" python -m videos.gallery.make calibration --materials ../simcoon-warp/materials.npz
```

Replace `calibration` with `elastic`, `cyclic` or `tangent`. The plot uses the saved measurements and needs no GPU. Points mark the sampled states. The lines guide the eye between samples.

## Edit labels

Change [the captions](https://github.com/kmarchais/fedoo-warp/blob/main/videos/gallery/texts.toml), then rebuild the MP4 from the saved frames. Keep the strain limits and displacement scales consistent with the data.

```sh
uv run --no-project python -m videos.gallery.make chaboche --stage compose
```

## Video source

??? example "Run one case"

    ```{.python}
    --8<-- "videos/gallery/make.py"
    ```

??? example "Collect Fedoo curves"

    ```{.python}
    --8<-- "videos/gallery/curves.py"
    ```

??? example "Export Blender input"

    ```{.python}
    --8<-- "videos/gallery/record.py"
    ```

??? example "Trace the velocity field under compression"

    ```{.python}
    --8<-- "videos/gallery/flow.py"
    ```

??? example "Recompute the coupled and Pareto designs"

    ```{.python}
    --8<-- "videos/gallery/coupled.py"
    ```

??? example "Build the Blender scene and render frames"

    ```{.python}
    --8<-- "videos/gallery/scene.py"
    ```

??? example "Draw labels and plots and encode with FFmpeg"

    ```{.python}
    --8<-- "videos/gallery/compose.py"
    ```

??? example "Edit titles, units and labels"

    ```{.toml}
    --8<-- "videos/gallery/texts.toml"
    ```
