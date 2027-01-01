"""Build a text-free Cycles scene in a fresh background Blender process."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy  # ty: ignore[import-not-found]  # Provided by Blender.
import numpy as np
from mathutils import Vector  # ty: ignore[import-not-found]  # Provided by Blender.

TRIANGLE = 3
TETRAHEDRON = 4
SRGB_THRESHOLD = 0.04045


def material(
    name: str, rgb: tuple[float, float, float], roughness: float = 0.5
) -> bpy.types.Material:
    """Make a diffuse studio material."""
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    return m


def mesh(
    name: str,
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, ...]],
    where: bpy.types.Collection,
    m: bpy.types.Material,
) -> bpy.types.Object:
    """Build a mesh from explicit surface polygons."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    where.objects.link(o)
    return o


def box(
    name: str,
    size: tuple[float, float, float],
    where: bpy.types.Collection,
    m: bpy.types.Material,
) -> bpy.types.Object:
    """Create a rectangular platen or floor."""
    x, y, z = (v / 2 for v in size)
    verts = [
        (sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    ]
    faces = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    return mesh(name, verts, faces, where, m)


def surface(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return exterior polygons and their owners. Orient plane triangles upwards."""
    if cells.shape[1] == TRIANGLE:
        return cells.copy(), np.arange(len(cells))
    sides = (
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
        if cells.shape[1] == TETRAHEDRON
        else [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ]
    )
    faces = cells[:, sides].reshape(-1, len(sides[0]))
    _, indices, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    outer = indices[counts == 1]
    return faces[outer], outer // len(sides)


def fixtures(case: str, data: np.lib.npyio.NpzFile, rig: bpy.types.Collection) -> None:
    """Follow the prescribed displacement of the top face."""
    if case == "plate":
        return
    if case == "gyroid":
        steel = material("Ceramic", (0.30, 0.39, 0.5))
        for z in [-0.54, 0.54]:
            platen = box("Platen", (1.04, 1.04, 0.08), rig, steel)
            platen.location.z = z
            if z > 0:
                for i, disp in enumerate(data["load"]):
                    platen.location.z = z + 15 * disp[2]
                    platen.keyframe_insert("location", frame=i + 1)
        return
    steel = material("Brushed steel", (0.21, 0.26, 0.33), 0.32)
    steel.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.78
    for side in (-1, 1):
        for size, z, thick in [(1.07, 0.545, 0.09), (0.82, 0.615, 0.05)]:
            plate = box("Grip", (size, size, thick), rig, steel)
            bevel = plate.modifiers.new("Edge radius", "BEVEL")
            bevel.width = 0.012
            bevel.segments = 4
            plate.location.z = side * z
            if side == 1:
                for i, (x, y) in enumerate(data["load"][:, :2]):
                    plate.location.x = 18 * x
                    plate.location.y = 18 * y
                    plate.keyframe_insert("location", frame=i + 1)


def strain_material(*, wire: bool) -> bpy.types.Material:
    """Use a flat field on the cube and soft lighting on the curved parts."""
    field = material("Strain", (0.1, 0.2, 0.3), 0.65)
    tree = field.node_tree
    color = tree.nodes.new("ShaderNodeVertexColor")
    color.layer_name = "Viridis"
    if wire:
        emission = tree.nodes.new("ShaderNodeEmission")
        tree.links.new(color.outputs[0], emission.inputs[0])
        tree.links.new(emission.outputs[0], tree.nodes["Material Output"].inputs[0])
    else:
        bsdf = tree.nodes["Principled BSDF"]
        for target in ["Base Color", "Emission Color"]:
            tree.links.new(color.outputs["Color"], bsdf.inputs[target])
        bsdf.inputs["Emission Strength"].default_value = 0.36
        bsdf.inputs["Specular IOR Level"].default_value = 0.12
    return field


def paint(
    obj: bpy.types.Object, values: np.ndarray, corners: int, palette: np.ndarray
) -> None:
    """Assign a value per face or, with corners=1, per vertex of each face."""
    rgb = (
        np.stack(
            [
                np.interp(values, np.linspace(0, 1, len(palette)), col)
                for col in palette.T
            ],
            axis=1,
        )
        / 255
    )
    linear = np.where(
        rgb <= SRGB_THRESHOLD, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
    )
    rgba = np.column_stack((linear, np.ones(len(values))))
    attr = obj.data.color_attributes.new(
        name="Viridis", type="FLOAT_COLOR", domain="CORNER"
    )
    attr.data.foreach_set("color", np.repeat(rgba, corners, axis=0).astype("f").ravel())


def snapshots(case: str, data: np.lib.npyio.NpzFile, rig: bpy.types.Collection) -> None:
    """Display exactly one converged state per frame."""
    nodes = data["nodes"]
    faces, owner = surface(data["cells"])
    if case == "plate":
        a, b, c = nodes[faces].transpose(1, 0, 2)
        reverse = np.linalg.det(np.stack([b - a, c - a], axis=1)) < 0
        faces[reverse] = faces[reverse, ::-1]
    field = strain_material(wire=case == "chaboche")
    grid = material("Mesh lines", (0.012, 0.018, 0.03), 0.65)
    palette = data["palette"]
    cap = float(data["cap"])
    for step, (disp, plastic) in enumerate(
        zip(data["displacement"], data["plastic"], strict=True)
    ):
        moved = nodes + float(data["scale"]) * disp
        xyz = (
            np.column_stack((moved / 100, np.zeros(len(nodes))))
            if case == "plate"
            else moved - 0.5
        )
        obj = mesh(f"Step {step:03}", xyz.tolist(), faces.tolist(), rig, field)
        paint(obj, plastic[owner] / cap, faces.shape[1], palette)
        if case == "plate":
            obj.modifiers.new("Display thickness", "SOLIDIFY").thickness = 0.065
        if case == "chaboche":
            obj.data.materials.append(grid)
            wires = obj.modifiers.new("Element edges", "WIREFRAME")
            wires.thickness = 0.00185
            wires.use_replace = False
            wires.material_offset = 1
        show_step(obj, step)


def show_step(obj: bpy.types.Object, step: int) -> None:
    """Limit visibility to one frame, including after a backward seek."""
    for frame in sorted({1, max(1, step), step + 1, step + 2}):
        obj.hide_render = obj.hide_viewport = frame != step + 1
        obj.keyframe_insert("hide_render", frame=frame)
        obj.keyframe_insert("hide_viewport", frame=frame)


def section(triangles: np.ndarray, height: float) -> np.ndarray:
    """Intersect the displayed surface with a horizontal plane, one segment per face."""
    start = triangles
    end = np.roll(start, -1, axis=1)
    crosses = (start[:, :, 2] < height) != (end[:, :, 2] < height)
    origin = start[crosses]
    edge = end[crosses] - origin
    t = (height - origin[:, 2]) / edge[:, 2]
    return (origin[:, :2] + t[:, None] * edge[:, :2]).reshape(-1, 2, 2)


def shape_sweep(
    data: np.lib.npyio.NpzFile, rig: bpy.types.Collection, folder: Path
) -> None:
    """Keep the camera fixed while the unloaded mesh changes at true scale."""
    faces, _ = surface(data["cells"])
    designs = data["nodes"]
    field = strain_material(wire=False)
    field.name = "Node motion from initial design"
    height = 0.85
    sections = {}
    palette = data["palette"]
    cap = float(data["cap"])
    intervals = int(data["intervals"])
    for frame in range(int(data["frames"])):
        step, offset = divmod(frame, intervals)
        nodes = designs[step].copy()
        if offset:
            nodes += (offset / intervals) * (designs[step + 1] - nodes)
        distance = np.linalg.norm(nodes - designs[0], axis=1)
        obj = mesh(
            f"Shape {frame:03}", (nodes - 0.5).tolist(), faces.tolist(), rig, field
        )
        paint(obj, distance[faces].ravel() / cap, 1, palette)
        show_step(obj, frame)
        sections[str(frame)] = section(nodes[faces], height)
    np.savez(folder / "sections.npz", height=height, allow_pickle=False, **sections)


def density_sweep(data: np.lib.npyio.NpzFile, rig: bpy.types.Collection) -> None:
    """Color each boundary triangle by the density of its parent tetrahedron."""
    faces, owners = surface(data["cells"])
    lower = data["lower"][owners]
    vertices = (data["nodes"] - 0.5).tolist()
    field = strain_material(wire=False)
    field.name = "Relative density"
    low, high = data["limits"]
    for step, (base, top, *_) in enumerate(data["history"]):
        obj = mesh(f"Design {step:03}", vertices, faces.tolist(), rig, field)
        values = (np.where(lower, base, top) - low) / (high - low)
        paint(obj, values, TRIANGLE, data["palette"])
        obj.rotation_euler.z = math.radians(65 * step / (int(data["frames"]) - 1))
        show_step(obj, step)


def pulse_material() -> bpy.types.Material:
    """Pass light along the streamline according to the integrated travel time."""
    shade = strain_material(wire=False)
    shade.name = "Flow speed"
    tree = shade.node_tree
    travel = tree.nodes.new("ShaderNodeAttribute")
    travel.attribute_name = "Travel"
    delay = tree.nodes.new("ShaderNodeMath")
    delay.operation = "SUBTRACT"
    tree.links.new(travel.outputs["Fac"], delay.inputs[0])
    delay.inputs[1].driver_add("default_value").driver.expression = "frame / 24"
    phase = tree.nodes.new("ShaderNodeMath")
    phase.operation = "FRACT"
    tree.links.new(delay.outputs[0], phase.inputs[0])
    pulse = tree.nodes.new("ShaderNodeMath")
    pulse.operation = "POWER"
    pulse.inputs[1].default_value = 12
    tree.links.new(phase.outputs[0], pulse.inputs[0])
    brightness = tree.nodes.new("ShaderNodeMath")
    brightness.operation = "MULTIPLY_ADD"
    brightness.inputs[1].default_value = 5
    brightness.inputs[2].default_value = 0.55
    tree.links.new(pulse.outputs[0], brightness.inputs[0])
    tree.links.new(
        brightness.outputs[0], tree.nodes["Principled BSDF"].inputs["Emission Strength"]
    )
    return shade


def rings(points: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Orient the cross section normal to the local streamline tangent."""
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.cross(tangent, [1.0, 0.0, 0.0])
    normal[np.linalg.norm(normal, axis=1) == 0] = [0, 1, 0]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    other = np.cross(normal, tangent)
    disk = (
        normal[:, None] * np.cos(angles)[:, None]
        + other[:, None] * np.sin(angles)[:, None]
    )
    return (points[:, None] + 0.004 * disk).reshape(-1, 3)


def tubes(
    paths: np.ndarray, rig: bpy.types.Collection, shade: bpy.types.Material
) -> bpy.types.Object:
    """Sweep thin rings along the sampled velocities, with a phase per seed."""
    sides = 6
    angles = np.arange(sides) * (2 * np.pi / sides)
    ring = np.arange(sides)
    pair = np.column_stack((ring, np.roll(ring, -1)))
    quads = np.column_stack((pair, pair[:, ::-1] + sides))
    verts = []
    faces = []
    travel = []
    start = 0
    for index, path in enumerate(paths):
        points = path[path[:, 3] > 0, :3] - 0.5
        verts.append(rings(points, angles))
        base = start + sides * np.arange(len(points) - 1)
        faces.append((quads + base[:, None, None]).reshape(-1, 4))
        travel.append(np.arange(len(points)) / 250 + (index * 0.618) % 1)
        start += len(points) * sides
    obj = mesh(
        "Streamlines", np.vstack(verts).tolist(), np.vstack(faces).tolist(), rig, shade
    )
    attr = obj.data.attributes.new("Travel", "FLOAT", "POINT")
    attr.data.foreach_set("value", np.repeat(np.concatenate(travel), sides).astype("f"))
    return obj


def flow_scene(
    data: np.lib.npyio.NpzFile, rig: bpy.types.Collection, *, coupled: bool
) -> None:
    """Rotate the physical solid and current velocity field together."""
    shade = pulse_material()
    wall = material("Porous wall", (0.32, 0.5, 0.65))
    wall.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.18
    intervals = int(data["intervals"])
    frames = int(data["frames"])
    for step in range(frames // intervals):
        faces, owners = surface(data[f"cells_{step}"] if coupled else data["cells"])
        solid = mesh(
            "Gyroid", (data[f"nodes_{step}"] - 0.5).tolist(), faces.tolist(), rig, wall
        )
        if coupled:
            field = solid.copy()
            field.data = solid.data.copy()
            rig.objects.link(field)
            field.data.materials[0] = strain_material(wire=False)
            paint(
                field,
                data[f"plastic_{step}"][owners] / float(data["strain_cap"]),
                3,
                data["palette"],
            )
            field.location.x = -1.02
            display_state(field, step, intervals, frames)
        paths = data[f"paths_{step}"]
        lines = tubes(paths, rig, shade)
        velocity = paths[:, :, 3]
        values = np.repeat(velocity[velocity > 0] / float(data["cap"]), 6)
        indices = np.empty(len(lines.data.loops), dtype=np.int32)
        lines.data.loops.foreach_get("vertex_index", indices)
        paint(lines, values[indices], 1, data["palette"])
        for obj in (solid, lines):
            if coupled:
                obj.location.x = 1.02
            display_state(obj, step, intervals, frames)


def display_state(
    obj: bpy.types.Object, step: int, intervals: int, frames: int
) -> None:
    """Hold each measured mesh for a block of frames during a continuous orbit."""
    first = 1 + step * intervals
    for frame in sorted({1, first, first + intervals}):
        obj.hide_render = obj.hide_viewport = frame != first
        obj.keyframe_insert("hide_render", frame=frame)
        obj.keyframe_insert("hide_viewport", frame=frame)
    for frame in range(first, first + intervals):
        fraction = (frame - 1) / (frames - 1)
        obj.rotation_euler.z = math.radians(24 * math.cos(math.pi * fraction))
        obj.keyframe_insert("rotation_euler", frame=frame)


def pareto_scene(data: np.lib.npyio.NpzFile, rig: bpy.types.Collection) -> None:
    """Compare remeshed surfaces at a common strain scale."""
    shade = strain_material(wire=False)
    frames, intervals = int(data["frames"]), int(data["intervals"])
    for step in range(frames // intervals):
        faces, owners = surface(data[f"cells_{step}"])
        nodes = data[f"nodes_{step}"] - 0.5
        solid = mesh("Gyroid", nodes.tolist(), faces.tolist(), rig, shade)
        strain = data[f"plastic_{step}"][owners] / float(data["strain_cap"])
        paint(solid, strain, 3, data["palette"])
        display_state(solid, step, intervals, frames)


def remesh(data: np.lib.npyio.NpzFile, rig: bpy.types.Collection, folder: Path) -> None:
    """Switch complete meshes at a shared viewing angle and cut through the bridge."""
    shade = material("Gyroid", (0.055, 0.47, 0.45), 0.42)
    intervals = int(data["intervals"])
    height = 0.125
    sections = {}
    for step in range(int(data["frames"]) // intervals):
        xyz = data[f"nodes_{step}"]
        cells = data[f"cells_{step}"]
        faces, _ = surface(cells)
        obj = mesh(f"Remesh {step}", (xyz - 0.5).tolist(), faces.tolist(), rig, shade)
        display_state(obj, step, intervals, int(data["frames"]))
        if "slices" in data:
            continue
        # Reorder axes to intersect y = 0.125 and retain the x-z coordinates.
        points = xyz[:, [0, 2, 1]]
        sides = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
        sections[f"edges_{step}"] = section(points[sides.reshape(-1, 3)], height)
        sections[str(step)] = section(points[faces], height)
    if sections:
        np.savez(folder / "sections.npz", height=height, allow_pickle=False, **sections)


def compare(data: np.lib.npyio.NpzFile, rig: bpy.types.Collection) -> None:
    """Rotate two independently meshed periodic cells at the same rate."""
    for i, name in enumerate(["reference", "reserve"]):
        faces, _ = surface(data[name + "_cells"])
        xyz = data[name + "_nodes"] - 0.5
        shade = material(name, [(0.5, 0.57, 0.65), (0.045, 0.5, 0.44)][i])
        obj = mesh(name, xyz.tolist(), faces.tolist(), rig, shade)
        obj.location.x = 2.04 * i - 1.02
        for frame in range(1, 86):
            obj.rotation_euler.z = math.tau * (frame - 1) / 85
            obj.keyframe_insert("rotation_euler", frame=frame)


def studio(scene: bpy.types.Scene, device: str) -> None:
    """Apply the shared lighting and sampling settings."""
    scene.render.engine = "CYCLES"
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Studio")
    scene.render.use_persistent_data = True
    scene.cycles.samples = 16
    scene.cycles.denoiser = "OPTIX" if device == "OPTIX" else "OPENIMAGEDENOISE"
    scene.cycles.use_adaptive_sampling = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 6
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.view_settings.view_transform = "Standard"
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.085,
        0.12,
        0.19,
        1,
    )


def build(case: str, folder: Path, device: str) -> None:
    """Set up the studio and save the scene for later edits."""
    scene = bpy.context.scene
    rig = scene.collection
    studio(scene, device)
    with np.load(folder / "data.npz") as data:
        scene.frame_end = int(data["frames"])
        scene.render.fps = int(data["fps"])
        scene.render.resolution_x, scene.render.resolution_y = (
            (1440, 720) if case in {"topology", "coupled"} else (864, 864)
        )
        if case == "topology":
            compare(data, rig)
        elif case == "pareto":
            pareto_scene(data, rig)
        elif case in {"flow", "coupled"}:
            flow_scene(data, rig, coupled=case == "coupled")
        elif case in {"remesh", "pores"}:
            remesh(data, rig, folder)
        elif case == "shape":
            shape_sweep(data, rig, folder)
        elif case == "gradient":
            density_sweep(data, rig)
        else:
            snapshots(case, data, rig)
            fixtures(case, data, rig)
    floor = box(
        "Stage", (50, 50, 0.02), rig, material("Graphite", (0.024, 0.037, 0.06), 0.68)
    )
    floor.location.z = -0.65
    for loc, power, size, tint in [
        ((-2, -3, 4), 140, 3, (0.8, 0.91, 1)),
        ((2, 2, 2), 105, 2, (0.66, 0.82, 1)),
        ((4, -1, 1), 50, 2, (1, 0.96, 0.91)),
    ]:
        light = bpy.data.objects.new("Panel", bpy.data.lights.new("Softbox", "AREA"))
        light.location = loc
        light.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        light.data.energy = power
        light.data.size = size
        light.data.color = tint
        rig.objects.link(light)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    rig.objects.link(cam)

    cam.location, cam.data.ortho_scale = {
        "plate": ((0.45, -1.7, 7), 1.57),
        "flow": ((-3.8, -5.8, 2.4), 1.94),
        "pareto": ((-4.0, -5.5, 3.2), 1.94),
        "pores": ((-4.0, -5.5, 3.2), 2.0),
        "remesh": ((-4.0, -5.5, 3.2), 2.0),
        "shape": ((-3.8, 3.8, 2.2), 2.0),
        "gradient": ((-1.75, 5.5, 2.75), 1.94),
        "gyroid": ((-1.75, 5.5, 1.3), 2.0),
        "chaboche": ((2.6, -5.5, 2.1), 2.05),
        "topology": ((0, -6, 2.4), 4.08),
        "coupled": ((0, -6, 2.4), 4.08),
    }[case]
    cam.rotation_euler = (-Vector(cam.location)).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    scene.camera = cam
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "scene.blend"), copy=True)


def render(folder: Path, device: str) -> None:
    """Resume a partial PNG sequence without touching Blender preferences on disk."""
    scene = bpy.context.scene
    if device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = device
        for gpu in prefs.get_devices_for_type(device):
            gpu.use = gpu.type == device
        if not prefs.has_active_device():
            msg = f"No {device} device available"
            raise RuntimeError(msg)
        scene.cycles.device = "GPU"
    scene.render.image_settings.file_format = "PNG"
    info = {
        "blender": bpy.app.version_string,
        "device": device,
        "engine": "CYCLES",
        "samples": scene.cycles.samples,
        "width": scene.render.resolution_x,
        "height": scene.render.resolution_y,
        "fps": scene.render.fps,
    }
    (folder / "render.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    for frame in range(1, scene.frame_end + 1):
        output = folder / f"frame_{frame:05}.png"
        if not output.exists():
            scene.frame_set(frame)
            tmp = folder / "pending.png"
            scene.render.filepath = str(tmp)
            bpy.ops.render.render(write_still=True)
            tmp.replace(output)
        sys.stdout.write(f"Frame {frame}/{scene.frame_end}\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if not bpy.app.background:
        msg = "Use the gallery command in a fresh background process"
        raise RuntimeError(msg)
    model, directory, engine = sys.argv[sys.argv.index("--") + 1 :]
    work = Path(directory)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    build(model, work, engine)
    render(work, engine)
