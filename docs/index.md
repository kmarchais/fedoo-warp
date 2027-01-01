# Fedoo with Warp

Use Fedoo to define a simulation in Python. Choose a Warp solver for a supported linear system or nonlinear increment. Installing the plugin leaves the default solver unchanged.

| Goal | Start here | Requirements |
| --- | --- | --- |
| Run a first simulation | [Linear tension](examples.md#linear-tension) | Released Fedoo, CPU or CUDA |
| Watch the load history | [Simulation examples](examples.md) | Video playback |
| Watch the walls move | [Nonlinear shape optimization](examples.md#nonlinear-shape-optimization) | Video playback |
| Follow a topology change | [Remeshing a gyroid](examples.md#topology-optimization-with-remeshing) | Video playback |
| Join two pore networks | [Automatic nucleation](examples.md#automatic-nucleation-with-connected-porosity) | Video playback |
| Track flow under load | [Permeability under compression](examples.md#permeability-under-compression) | Video playback |
| Optimize compression and flow | [Coupled gyroid optimization](examples.md#coupled-mechanical-and-hydraulic-optimization) | Video playback |
| Compare six gyroids | [Pareto optimization](examples.md#pareto-optimization) | Video or NumPy |
| Watch a stiffness gradient | [Fixed-mass gyroid](examples.md#differentiable-gyroid) | Video playback |
| Make a video | [Rendering scripts](gallery.md) | FFmpeg, Blender for 3D |
| Inspect four measured designs | [Compare results](gyroid.md#compare-saved-designs) | NumPy |
| Accelerate an existing model | [Fedoo solvers](solvers.md) | CUDA for the GPU paths |
| Optimize a periodic cell | [Run the search](gyroid.md#run-the-search) | CUDA and the pinned example environment |
| Check another solver | [CalculiX and scikit-fem](independent.md) | CPU after exporting the meshes |
| Assess accuracy | [Numerical validation](validation.md) | Read the measurements or repeat the checks |

## Gyroid under compression

![Sections through the reference sheet, the connected starting cell and the updated cell with material changes highlighted](assets/sections.png)

The example asks whether a connected pore network can carry more load and preserve more flow under compression. Each panel cuts the same plane at z/L = 7/32. The last panel shows material changes from the connected start. Connectivity is checked in three dimensions.

The figure shows the original search. Its second update missed a [shear stiffness floor](independent.md#stiffness-floor). The [new search](validation.md#search-with-a-stiffness-reserve) checks quadratic stiffness before accepting a move.

[Model and constraints](model.md) · [Measured changes across meshes](validation.md#mesh-sensitivity)
