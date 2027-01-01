"""Add labels and measurements to saved frames and encode an H.264 movie."""

from __future__ import annotations

import logging
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Stream RGB frames directly to FFmpeg.
import tomllib
from functools import cache
from itertools import starmap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TEXT = tomllib.loads(Path(__file__).with_name("texts.toml").read_text(encoding="utf-8"))
INK, MUTED, GRID = "#f6fafc", "#b6cadd", "#30445a"
COLORS = ("#79efe2", "#ffbd60", "#bbaaff")
BACKGROUND = "#0f1b2b"


@cache
def font(
    size: int, *, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Prefer Carlito where installed. Pillow provides a portable fallback."""
    for family in (
        "Carlito-Bold.ttf" if bold else "Carlito-Regular.ttf",
        "arialbd.ttf" if bold else "arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def bar(
    draw: ImageDraw.ImageDraw, x: int, y: int, palette: np.ndarray, width: int
) -> None:
    """Use exactly the same color stops as the Blender field."""
    channels = [
        np.interp(np.arange(width), np.linspace(0, width - 1, len(col)), col)
        for col in palette.T
    ]
    for i, rgb in enumerate(np.array(channels).T.astype(int)):
        draw.line((x + i, y, x + i, y + 18), fill=tuple(rgb))


def caption(
    case: str, frame: Image.Image, step: int, data: dict[str, np.ndarray]
) -> Image.Image:
    """Add the display scale and field legend or the two design names."""
    pair = case == "topology"
    width, height = frame.size
    out = Image.new("RGB", (width, height + (144 if pair else 192)), BACKGROUND)
    offset = 76 if pair else 104
    out.paste(frame, (0, offset))
    draw = ImageDraw.Draw(out)
    labels = TEXT["labels"]
    if pair:
        draw.text(
            (width // 4, 39), labels["left"], INK, font(34, bold=True), anchor="mm"
        )
        draw.text(
            (width * 3 // 4, 39),
            labels["right"],
            COLORS[0],
            font(34, bold=True),
            anchor="mm",
        )
        draw.text(
            (width // 2, offset + height + 33),
            labels["design"],
            MUTED,
            font(26),
            anchor="mm",
        )
        return out
    words = TEXT[case]
    last = int(data["frames"]) - 1
    draw.text((32, 34), words["title"], INK, font(37, bold=True), anchor="lm")
    draw.text((32, 74), words["meta"], MUTED, font(22), anchor="lm")
    draw.text(
        (width - 32, 36),
        f"{labels['step']}   {step:02d} / {last}",
        COLORS[0],
        font(25, bold=True),
        anchor="rm",
    )
    draw.line((0, offset - 2, int((width - 1) * step / last), offset - 2), COLORS[0], 4)
    y = offset + height + 41
    draw.text((32, y), labels["field"], INK, font(22, bold=True), anchor="lm")
    draw.text((346, y), labels["percent"], INK, font(22), anchor="rm")
    bar(draw, 362, y - 9, data["palette"], 390)
    draw.text((772, y), words["cap"], INK, font(22), anchor="lm")
    return out


def reversal(frame: Image.Image, step: int, data: dict[str, np.ndarray]) -> Image.Image:
    """Plot both reactions on the unit-area top face through the current step."""
    out = Image.new("RGB", (1536, 864), BACKGROUND)
    out.paste(frame)
    draw = ImageDraw.Draw(out)
    words = TEXT["chaboche"]
    last = int(data["frames"]) - 1
    draw.text((42, 45), words["brand"], COLORS[0], font(25, bold=True), anchor="lm")
    draw.text((821, 45), words["sub"], MUTED, font(22), anchor="rm")
    draw.text((42, 817), words["scale"], INK, font(23), anchor="lm")
    draw.text(
        (820, 817), f"{words['step']}   {step:03d} / {last}", INK, font(23), anchor="rm"
    )
    draw.line((0, 861, 864 * step / last, 861), COLORS[0], 5)
    draw.text(
        (923, 65), words["case"].upper(), COLORS[0], font(25, bold=True), anchor="lm"
    )
    draw.text((920, 121), words["title"], INK, font(48, bold=True), anchor="lm")
    draw.text((923, 224), words["field"], INK, font(26, bold=True), anchor="lm")
    draw.text((1477, 226), words["average"], MUTED, font(20), anchor="rm")
    bar(draw, 923, 259, data["palette"], 555)
    for k, value in enumerate(np.linspace(0, float(data["cap"]) * 100, 5)):
        draw.text((932 + 134 * k, 304), f"{value:g}%", MUTED, font(20), anchor="mm")
    draw.text((923, 394), words["plot"], INK, font(26, bold=True), anchor="lm")
    for y in range(-100, 101, 50):
        row = 592 - 1.23 * y
        draw.line((972, row, 1478, row), GRID if y else MUTED)
        draw.text((955, row), str(y), MUTED, font(21), anchor="rm")
    for x in (-1.2, -0.6, 0, 0.6, 1.2):
        col = 1225 + x * 195
        draw.line((col, 442, col, 742), GRID if x else MUTED)
        draw.text((col, 763), str(x), MUTED, font(21), anchor="mm")
    draw.text((1225, 812), words["horizontal"], INK, font(23), anchor="mm")
    for axis, color in enumerate(COLORS[:2]):
        draw.text(
            (1360 + 74 * axis, 394),
            words["directions"][axis],
            color,
            font(24, bold=True),
            anchor="lm",
        )
        points = np.column_stack((
            1225 + 19500 * data["load"][: step + 1, axis],
            592 - 1.23 * data["force"][: step + 1, axis],
        ))
        if step:
            draw.line(points.ravel().tolist(), color, 4)
        draw.circle(tuple(points[-1]), 8, fill=color)
    return out


def plot(case: str, step: int, data: dict[str, np.ndarray]) -> Image.Image:
    """Reveal each measured point in order. Segments between points guide the eye."""
    words = TEXT[case]
    values = data["values"]
    if case == "calibration":
        values = np.log10(np.maximum(abs(values - 200), 1e-8))
    elif case == "tangent":
        values = np.log10(values)
    count = values.shape[1]
    ticks = np.asarray(words.get("x", np.arange(count) + int(case == "tangent")))
    if case == "elastic":
        ticks = np.linspace(-0.2, 0.2, 5)
    low, high = np.nanmin(values), np.nanmax(values)
    image = Image.new("RGB", (1200, 680), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((58, 54), words["title"], INK, font(39, bold=True), anchor="lm")
    draw.text((58, 124), words["vertical"], MUTED, font(24), anchor="lm")
    for index, name in enumerate(words["series"]):
        draw.text(
            (1150 - 185 * (len(words["series"]) - 1 - index), 54),
            name,
            COLORS[index],
            font(23, bold=True),
            anchor="rm",
        )
    for y, value in zip(
        np.linspace(560, 185, 5), np.linspace(low, high, 5), strict=True
    ):
        draw.line((165, y, 1130, y), GRID, 2)
        text = (
            f"{10**value:.1e}" if case in {"calibration", "tangent"} else f"{value:.5g}"
        )
        draw.text((145, y), text, MUTED, font(23), anchor="rm")
    for x, tick in zip(np.linspace(165, 1130, len(ticks)), ticks, strict=True):
        draw.text((x, 599), f"{tick:g}", MUTED, font(22), anchor="mm")
    draw.text((648, 647), words["horizontal"], INK, font(24), anchor="mm")
    # Only the reveal position interpolates between sampled states.
    end = (count - 1) * step / (int(data["frames"]) - 1)
    for color, series in zip(COLORS, values, strict=False):
        valid = series[np.isfinite(series)]
        indices = np.minimum(np.arange(len(valid)), end)
        y = 560 - 375 * (np.interp(indices, np.arange(len(valid)), valid) - low) / (
            high - low
        )
        points = np.column_stack((165 + 965 * indices / (count - 1), y))
        draw.line(points.ravel().tolist(), color, 4)
        if case != "elastic":
            for point in points[: int(end) + 1]:
                draw.circle(tuple(point), 7, color)
        draw.circle(tuple(points[-1]), 9, color)
    return image


def gradient(frame: Image.Image, step: int, data: dict[str, np.ndarray]) -> Image.Image:
    """Plot the equilibrium stiffness and tangent at the displayed density."""
    out = Image.new("RGB", (1536, 864), BACKGROUND)
    out.paste(frame, (0, 0))
    draw = ImageDraw.Draw(out)
    words = TEXT["gradient"]
    history = data["history"]
    base, top, value, slope = history[step]
    draw.text((40, 46), words["model"], INK, font(31, bold=True), anchor="lm")
    draw.text((824, 46), words["mesh"], MUTED, font(23), anchor="rm")
    for x, label, density in [(40, "base", base), (610, "top", top)]:
        draw.text(
            (x, 808),
            f"{words[label]}   {density:.2%}",
            INK,
            font(28, bold=True),
            anchor="lm",
        )
    draw.text((917, 65), words["title"], INK, font(45, bold=True), anchor="lm")
    draw.text((918, 122), words["meta"], COLORS[0], font(27), anchor="lm")
    draw.text((918, 203), words["density"], INK, font(25, bold=True), anchor="lm")
    bar(draw, 918, 235, data["palette"], 552)
    for i, density in enumerate(np.linspace(*data["limits"], 5)):
        draw.text((930 + 132 * i, 282), f"{density:.0%}", MUTED, font(22), anchor="mm")
    draw.text((918, 360), words["plot"], INK, font(26, bold=True), anchor="lm")
    draw.text((1470, 360), f"{value:,.1f}", COLORS[0], font(30, bold=True), anchor="rm")

    def point(rho: float, stiffness: float) -> tuple[float, float]:
        return 988 + (rho - 0.65) * 2800, 655 - (stiffness - 2900) * 0.78

    for y in range(2900, 3201, 100):
        row = point(0.65, y)[1]
        draw.line((960, row, 1470, row), GRID, 2)
        draw.text((952, row), str(y), MUTED, font(20), anchor="rm")
    for x in range(65, 81, 5):
        col = point(x / 100, 2900)[0]
        draw.line((col, 421, col, 655), GRID)
        draw.text((col, 684), str(x), MUTED, font(21), anchor="mm")
    curve = np.vstack((history[:, 1:3], data["extension"]))
    points = list(starmap(point, curve))
    draw.line(points, MUTED, 4)
    draw.line(points[: step + 1], COLORS[0], 6)
    tangent = [
        point(top + dx, value + slope * dx) for dx in (max(-0.027, 0.642 - top), 0.027)
    ]
    draw.line(tangent, COLORS[1], 4)
    draw.circle(point(top, value), 11, COLORS[1], INK, 2)
    draw.text((1215, 730), words["horizontal"], INK, font(24), anchor="mm")
    draw.text(
        (918, 805),
        f"{words['slope']}   {slope / 100:z.2f}",
        COLORS[1],
        font(26, bold=True),
        anchor="lm",
    )
    draw.text((1470, 805), words["units"], MUTED, font(21), anchor="rm")
    return out


def shape(
    frame: Image.Image, folder: Path, step: int, data: dict[str, np.ndarray]
) -> Image.Image:
    """Compare actual sections and update the force only on accepted designs."""
    out = Image.new("RGB", (1536, 864), BACKGROUND)
    out.paste(frame, (0, 0))
    draw = ImageDraw.Draw(out)
    words = TEXT["shape"]
    force = data["force"]
    design, offset = divmod(step, int(data["intervals"]))
    draw.text((40, 45), words["title"], INK, font(34, bold=True), anchor="lm")
    draw.text((821, 45), words["mesh"], MUTED, font(23), anchor="rm")
    draw.text((40, 787), words["field"], INK, font(24, bold=True), anchor="lm")
    bar(draw, 40, 817, data["palette"], 460)
    draw.text(
        (517, 825),
        f"0 - {1000 * float(data['cap']):.1f} μm",
        INK,
        font(23),
        anchor="lm",
    )
    draw.text((918, 52), words["model"], INK, font(36, bold=True), anchor="lm")
    draw.text((918, 100), words["meta"], MUTED, font(24), anchor="lm")

    with np.load(folder / "sections.npz") as cuts:
        # Draw at double resolution so short triangle edges join cleanly.
        panel = Image.new("RGB", (680, 680), BACKGROUND)
        lines = ImageDraw.Draw(panel)
        for index, color in [(0, COLORS[1]), (step, COLORS[0])]:
            segments = cuts[str(index)] * [668, -668] + [6, 674]
            for segment in segments:
                lines.line(segment.ravel().tolist(), color, 6)
        height = float(cuts["height"])
    out.paste(panel.resize((340, 340), Image.Resampling.LANCZOS), (915, 153))
    draw.text((1285, 218), words["section"], INK, font(26, bold=True), anchor="lm")
    draw.text((1285, 260), f"z = {height:g} mm", MUTED, font(24), anchor="lm")
    for row, label, color in [(350, "start", COLORS[1]), (395, "now", COLORS[0])]:
        draw.line((1285, row, 1318, row), color, 5)
        draw.text((1335, row), words[label], color, font(24), anchor="lm")

    response_plot(draw, force, design, "shape")
    if offset:
        draw.text((825, 825), words["between"], MUTED, font(19), anchor="rm")
    return out


def response_plot(
    draw: ImageDraw.ImageDraw, values: np.ndarray, design: int, case: str
) -> None:
    """Plot only measured responses, holding the last value between designs."""
    words = TEXT[case]
    unit = "MPa" if case == "pores" else "N"
    draw.text((918, 552), words["force"], INK, font(25, bold=True), anchor="lm")
    draw.text(
        (1480, 552),
        f"{values[design]:.2f} {unit}",
        COLORS[0],
        font(32, bold=True),
        anchor="rm",
    )
    low = int(min(values))
    spacing = max(1, int(np.ceil((max(values) - low) / 3)))
    scale = 132 / (3 * spacing)
    for tick in range(low, low + 4 * spacing, spacing):
        row = 734 - (tick - low) * scale
        draw.line((972, row, 1478, row), GRID, 2)
        draw.text((956, row), str(tick), MUTED, font(22), anchor="rm")
    points = [
        (983 + 483 * i / (len(values) - 1), 734 - scale * (value - low))
        for i, value in enumerate(values)
    ]
    for i, (x, _) in enumerate(points):
        draw.text(
            (x, 770), str(i), INK if i == design else MUTED, font(22), anchor="mm"
        )
    draw.line(points[: design + 1], COLORS[0], 4)
    for point in points[: design + 1]:
        draw.circle(point, 6, COLORS[0])
    draw.circle(points[design], 10, COLORS[0], INK, 2)
    draw.text((1225, 818), words["axis"], INK, font(23), anchor="mm")


def gyroid_panel(
    frame: Image.Image, case: str, design: int, data: dict[str, np.ndarray]
) -> Image.Image:
    """Label the mesh and solid fraction of the displayed design."""
    out = Image.new("RGB", (1536, 864), BACKGROUND)
    out.paste(frame, (0, 0))
    draw = ImageDraw.Draw(out)
    words = TEXT[case]
    count, volume, _ = data["metrics"][design]
    draw.text((40, 46), words["title"], INK, font(34, bold=True), anchor="lm")
    draw.text(
        (822, 46), f"{int(count):,} Tet4", COLORS[0], font(26, bold=True), anchor="rm"
    )
    stage = (
        words["start"]
        if not design
        else words["bridge"]
        if design == 1
        else words["refine"].format(design - 1)
    )
    draw.text((40, 811), stage, INK, font(27, bold=True), anchor="lm")
    draw.text(
        (823, 811), f"{words['solid']}   {volume:.2%}", MUTED, font(24), anchor="rm"
    )
    return out


def remesh(
    frame: Image.Image, folder: Path, step: int, data: dict[str, np.ndarray]
) -> Image.Image:
    """Compare the current Tet4 section with the initial outline."""
    design = step // int(data["intervals"])
    out = gyroid_panel(frame, "remesh", design, data)
    draw = ImageDraw.Draw(out)
    words = TEXT["remesh"]
    characteristic = data["metrics"][design, 2]
    draw.text((918, 52), words["model"], INK, font(36, bold=True), anchor="lm")
    draw.text((918, 100), words["meta"], MUTED, font(24), anchor="lm")
    with np.load(folder / "sections.npz") as cuts:
        panel = Image.new("RGB", (1020, 1020), BACKGROUND)
        lines = ImageDraw.Draw(panel)
        for key, color, width in [
            (f"edges_{design}", "#36978f", 3),
            ("0", COLORS[1], 9),
            (str(design), COLORS[0], 7),
        ]:
            segments = cuts[key] * [996, -996] + [12, 1008]
            for segment in segments:
                lines.line(segment.ravel().tolist(), color, width)
        height = float(cuts["height"])
    out.paste(panel.resize((340, 340), Image.Resampling.LANCZOS), (915, 153))
    draw.text((1285, 190), words["section"], INK, font(25, bold=True), anchor="lm")
    draw.text((1285, 230), f"y = {height:g} mm", MUTED, font(23), anchor="lm")
    for row, label, color in [(300, "outline", COLORS[1]), (342, "current", COLORS[0])]:
        draw.line((1285, row, 1318, row), color, 5)
        draw.text((1335, row), words[label], color, font(24), anchor="lm")
    draw.text(
        (1285, 434),
        f"{words['euler']}   {int(characteristic)}",
        INK,
        font(23),
        anchor="lm",
    )
    response_plot(draw, data["force"], design, "remesh")
    return out


def pores(frame: Image.Image, step: int, data: dict[str, np.ndarray]) -> Image.Image:
    """Compare the same periodic slice before and after the wall opens."""
    design = step // int(data["intervals"])
    out = gyroid_panel(frame, "pores", design, data)
    draw = ImageDraw.Draw(out)
    words = TEXT["pores"]
    draw.text(
        (918, 52),
        words["joined" if design else "separate"],
        INK,
        font(36, bold=True),
        anchor="lm",
    )
    draw.text(
        (918, 102),
        f"{words['slice']}   z = {data['center'][2]:g} mm",
        MUTED,
        font(24),
        anchor="lm",
    )
    for x, index, label in [(918, 0, "before"), (1224, design, "now")]:
        section = data["slices"][index, 32:96, 32:96]
        palette = np.array(
            [[48, 68, 90], [121, 239, 226], [255, 189, 96]], dtype=np.uint8
        )
        tile = Image.fromarray(palette[section]).resize(
            (256, 256), Image.Resampling.NEAREST
        )
        out.paste(tile, (x, 167))
        draw.circle((x + 130, 293), 50, outline=INK, width=3)
        draw.text((x + 128, 463), words[label], INK, font(24), anchor="mm")
    response_plot(draw, data["metrics"][:, 2], design, "pores")
    return out


def flow(frame: Image.Image, step: int, data: dict[str, np.ndarray]) -> Image.Image:
    """Pair the current z streamlines with all three directional measurements."""
    out = Image.new("RGB", (1536, 864), BACKGROUND)
    out.paste(frame, (0, 0))
    draw = ImageDraw.Draw(out)
    words = TEXT["flow"]
    state = step // int(data["intervals"])
    load = data["load"]
    values = data["metrics"]
    retained = values / values[0]
    draw.text((40, 46), words["title"], INK, font(34, bold=True), anchor="lm")
    draw.text(
        (822, 46),
        f"{load[state]:.1%}   {words['strain']}",
        COLORS[0],
        font(26, bold=True),
        anchor="rm",
    )
    draw.text((40, 811), words["speed"], INK, font(24), anchor="lm")
    bar(draw, 344, 803, data["palette"], 396)
    draw.text((324, 811), "0", MUTED, font(22), anchor="rm")
    draw.text((755, 811), "100%", MUTED, font(22), anchor="lm")
    draw.text((918, 52), words["model"], INK, font(35, bold=True), anchor="lm")
    draw.text((918, 103), words["meta"], MUTED, font(24), anchor="lm")
    for x, label in [(967, "axis"), (1230, "k"), (1470, "ratio")]:
        draw.text((x, 186), words[label], MUTED, font(24), anchor="rm")
    for axis, name in enumerate("xyz"):
        y = 247 + 75 * axis
        color = COLORS[0] if name == "z" else INK
        draw.line((918, y - 37, 1473, y - 37), GRID, 2)
        draw.text((945, y), name, color, font(30, bold=True), anchor="mm")
        draw.text(
            (1230, y), f"{1000 * values[state, axis]:.5f}", color, font(29), anchor="rm"
        )
        draw.text(
            (1470, y),
            f"{retained[state, axis]:.2%}",
            color,
            font(29, bold=True),
            anchor="rm",
        )
    draw.text((918, 505), words["plot"], INK, font(27, bold=True), anchor="lm")
    retention_plot(draw, load, retained[:, 2], state)
    return out


def retention_plot(
    draw: ImageDraw.ImageDraw, load: np.ndarray, ratios: np.ndarray, state: int
) -> None:
    """Compare measured z permeability with its own unloaded value."""
    words = TEXT["flow"]
    for tick in range(98, 101):
        y = 735 - 95 * (tick - 98)
        draw.line((1005, y, 1473, y), GRID, 2)
        draw.text((990, y), f"{tick}%", MUTED, font(22), anchor="rm")
    points = []
    for i, depth in enumerate(load):
        x = 1015 + 445 * depth / load[-1]
        draw.text(
            (x, 772),
            f"{depth:.1%}",
            INK if i == state else MUTED,
            font(22),
            anchor="mm",
        )
        if i <= state:
            points.append((x, 545 + 9500 * (1 - ratios[i])))
    draw.line(points, COLORS[0], 4)
    for point in points:
        draw.circle(point, 6, COLORS[0])
    draw.circle(points[-1], 10, COLORS[0], INK, 2)
    draw.text((1238, 820), words["strain"], INK, font(23), anchor="mm")


def coupled(frame: Image.Image, step: int, data: dict[str, np.ndarray]) -> Image.Image:
    """Compare two fields at one load and the scores over every load."""
    out = Image.new("RGB", (1440, 960), BACKGROUND)
    out.paste(frame, (0, 0))
    draw = ImageDraw.Draw(out)
    words = TEXT["coupled"]
    state = step // int(data["intervals"])
    draw.text((40, 44), words["plastic"], INK, font(31, bold=True), anchor="lm")
    draw.text((720, 44), words["load"], COLORS[0], font(26, bold=True), anchor="mm")
    draw.text((1398, 44), words["flow"], INK, font(31, bold=True), anchor="rm")
    for x, limit in [(128, f"{float(data['strain_cap']):.2%}"), (848, "100%")]:
        draw.text((x, 668), "0", INK, font(23), anchor="rm")
        bar(draw, x + 20, 659, data["palette"], 380)
        draw.text((x + 420, 668), limit, INK, font(23), anchor="lm")
    draw.text((45, 757), words["title"], INK, font(27, bold=True), anchor="lm")
    for x, key in [(675, "stress"), (1030, "minimum"), (1390, "retention")]:
        draw.text((x, 757), words[key], MUTED, font(24), anchor="rm")
    for index in range(state + 1):
        y = 810 + 54 * index
        active = index == state
        color = COLORS[0] if active else MUTED
        text = font(26, bold=active)
        stress, permeability, retention = data["metrics"][index]
        draw.line((45, y - 27, 1390, y - 27), GRID, 1)
        title = words["update"].format(index) if index else words["start"]
        draw.text((45, y), title, color, text, anchor="lm")
        draw.text((675, y), f"{stress:.4f} MPa", color, text, anchor="rm")
        draw.text((1030, y), f"{permeability:.8f}", color, text, anchor="rm")
        draw.text((1390, y), f"{retention:.5%}", color, text, anchor="rm")
    return out


def tradeoffs(
    draw: ImageDraw.ImageDraw, data: dict[str, np.ndarray], state: int
) -> None:
    """Zoom after the retention extreme so nearby designs remain distinguishable."""
    words = TEXT["pareto"]
    detail = state > 1
    x_axis = (-0.75, 1.25) if detail else (-5, 1.5)
    y_axis = (-0.4, 1.0) if detail else (-4.2, 1.3)

    def point(x: float, y: float) -> tuple[float, float]:
        return float(np.interp(x, x_axis, [966, 1484])), float(
            np.interp(y, y_axis, [546, 188])
        )

    draw.text((965, 152), words["vertical"], MUTED, font(24), anchor="lm")
    if detail:
        draw.text((1484, 152), words["detail"], COLORS[1], font(22), anchor="rm")
    ticks = (-0.25, 0, 0.25, 0.5, 0.75, 1) if detail else range(-4, 2)
    for tick in ticks:
        _, y = point(0, tick)
        color = GRID if tick else MUTED
        draw.line((966, y, 1484, y), color, 2)
        draw.text((948, y), f"{tick:g}", MUTED, font(21), anchor="rm")
    for tick in (-0.5, *ticks) if detail else ticks:
        x, _ = point(tick, 0)
        draw.line((x, 188, x, 546), GRID if tick else MUTED, 2)
        draw.text((x, 566), f"{tick:g}", MUTED, font(21), anchor="mm")
    draw.text((1225, 608), words["horizontal"], MUTED, font(24), anchor="mm")
    label_limit = 1300 if detail else 1150
    for index, (stress, flow, _) in enumerate(data["metrics"]):
        if not (x_axis[0] <= flow <= x_axis[1] and y_axis[0] <= stress <= y_axis[1]):
            continue
        x, y = point(flow, stress)
        active = index == state
        draw.circle((x, y), 10 if active else 7, COLORS[0] if active else INK)
        if active:
            draw.circle((x, y), 17, outline=COLORS[0], width=2)
        if detail or active:
            left = x > label_limit
            label = words[str(data["names"][index])]
            draw.text(
                (x + (-24 if left else 24), y),
                label,
                COLORS[0] if active else MUTED,
                font(22, bold=active),
                anchor="rm" if left else "lm",
                stroke_width=3,
                stroke_fill=BACKGROUND,
            )


def pareto(frame: Image.Image, step: int, data: dict[str, np.ndarray]) -> Image.Image:
    """Keep the color scale fixed and report all three measured objectives."""
    out = Image.new("RGB", (1536, 864), BACKGROUND)
    out.paste(frame, (0, 0))
    draw = ImageDraw.Draw(out)
    words = TEXT["pareto"]
    state = step // int(data["intervals"])
    name = words[str(data["names"][state])]
    draw.text((40, 48), words["field"], INK, font(31, bold=True), anchor="lm")
    draw.text((822, 48), words["load"], MUTED, font(25), anchor="rm")
    draw.text((173, 810), "0", INK, font(25), anchor="rm")
    bar(draw, 190, 801, data["palette"], 445)
    draw.text(
        (653, 810), f"{float(data['strain_cap']):.2%}", INK, font(25), anchor="lm"
    )
    draw.text((908, 48), words["title"], INK, font(33, bold=True), anchor="lm")
    draw.text((1494, 48), name, COLORS[0], font(33, bold=True), anchor="rm")
    draw.text((908, 94), words["comparison"], MUTED, font(25), anchor="lm")
    tradeoffs(draw, data, state)
    for i, key in enumerate(("stress", "flow", "retention")):
        y = 686 + i * 60
        value = data["metrics"][state, i]
        number = (
            f"{value:+.4f} {words['points']}"
            if key == "retention"
            else f"{value:+.3f}%"
        )
        draw.line((908, y - 31, 1494, y - 31), GRID, 1)
        draw.text((908, y), words[key], INK, font(27), anchor="lm")
        draw.text(
            (1494, y),
            number,
            COLORS[0] if value >= 0 else COLORS[1],
            font(28, bold=True),
            anchor="rm",
        )
    return out


def compose(
    case: str, folder: Path, step: int, data: dict[str, np.ndarray]
) -> Image.Image:
    """Compose a frame without importing Blender or either solver."""
    if "values" in data:
        return plot(case, step, data)
    with Image.open(folder / f"frame_{step + 1:05d}.png") as raw:
        frame = raw.convert("RGB")
    panels = {
        "coupled": coupled,
        "pareto": pareto,
        "chaboche": reversal,
        "pores": pores,
        "flow": flow,
        "gradient": gradient,
    }
    if case in panels:
        return panels[case](frame, step, data)
    if case == "remesh":
        return remesh(frame, folder, step, data)
    if case == "shape":
        return shape(frame, folder, step, data)
    return caption(case, frame, step, data)


def encode(case: str, folder: Path) -> None:
    """Stream frames to FFmpeg and keep the final state as a poster."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        msg = "Install FFmpeg with libx264 support"
        raise FileNotFoundError(msg)
    with np.load(folder / "data.npz") as archive:
        data = {
            key: archive[key]
            for key in archive.files
            if key
            in {
                "frames",
                "fps",
                "values",
                "load",
                "force",
                "palette",
                "cap",
                "strain_cap",
                "history",
                "intervals",
                "metrics",
                "names",
                "slices",
                "center",
                "extension",
                "limits",
            }
        }
    frames = int(data["frames"])
    fps = int(data["fps"])
    width, height = compose(case, folder, 0, data).size
    output = folder / f"{case}.mp4"
    command = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        str(fps),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:  # ruff: ignore[subprocess-without-shell-equals-true]  # Resolved FFmpeg, no shell.
        if encoder.stdin is None:
            msg = "Cannot open video stream"
            raise RuntimeError(msg)
        for step in range(frames):
            image = compose(case, folder, step, data)
            repeats = (
                1
                if case in {"topology", "remesh", "pores", "flow", "coupled", "pareto"}
                else fps
                if step == frames - 1
                else fps // 3
                if not step
                else 1
            )
            if case == "shape" and step % int(data["intervals"]) == 0:
                repeats = max(repeats, fps // 2)
            encoder.stdin.write(image.tobytes() * repeats)
            if step == frames - 1:
                image.thumbnail((720, 850))
                image.save(output.with_suffix(".jpg"), quality=92)
        encoder.stdin.close()
        if encoder.wait():
            msg = "FFmpeg failed"
            raise RuntimeError(msg)
    logging.getLogger(__name__).info("Saved %s", output)
