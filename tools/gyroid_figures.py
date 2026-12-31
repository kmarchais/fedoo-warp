# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.6.0", "scipy==1.18.1"]
# ///
"""Regenerate the documentation figures from the archived spline fields and CSV."""

from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
INK = "#143548"
VOID = "#edf2f5"
ADDED = "#008879"
REMOVED = "#d87924"


def section(name: str) -> np.ndarray:
    """Cut the same z plane through each periodic cubic spline."""
    with np.load(ROOT / "examples" / "gyroid" / "data" / f"{name}.npz") as saved:
        field = saved["field"]
    x, y = np.meshgrid(*[(np.arange(640) + 0.5) / 640] * 2)
    points = np.stack((x, y, np.full_like(x, 7 / 32))) * len(field)
    return map_coordinates(field, points, mode="grid-wrap", prefilter=False) < 0


def sections() -> None:
    """Show the opening and distinguish the subsequent, smaller shape changes."""
    sheet, start, end = map(section, ("reference", "start", "step-2"))
    changes = np.select([start & end, end, start], [1, 2, 3], 0)
    colors = [VOID, INK, ADDED, REMOVED]
    figure = Figure(figsize=(10, 4))
    axes = figure.subplots(1, 3)
    for axis, image, title in zip(
        axes,
        (sheet, start, changes),
        ("Reference sheet", "Connected start", "After two updates"),
        strict=True,
    ):
        axis.imshow(image, origin="lower", cmap=ListedColormap(colors), vmin=0, vmax=3)
        axis.set_axis_off()
        axis.set_title(title, fontsize=14, color=INK)
    figure.legend(
        handles=[
            Patch(color=c, label=s)
            for c, s in zip(
                colors, ("Pore", "Solid", "Solid added", "Solid removed"), strict=True
            )
        ],
        loc="lower center",
        ncols=4,
        frameon=False,
        fontsize=12,
        labelcolor=INK,
    )
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.14, top=0.88, wspace=0.06)
    figure.savefig(ASSETS / "sections.png", dpi=150)


def refinement() -> None:
    """Plot paired results without conflating absolute drift and design gains."""
    rows = np.genfromtxt(
        ROOT / "docs" / "data" / "mesh-study.csv",
        names=True,
        delimiter=",",
        encoding="utf-8",
        dtype=None,
    )
    figure = Figure(figsize=(11, 3.8))
    axes = figure.subplots(1, 3)
    panels = [
        ("stress_mpa", "Stress (MPa)", 1),
        ("min_k_over_l2", "Minimum K/L² (10⁻³)", 1000),
        ("retention", "Worst retention (%)", 100),
    ]
    for axis, (key, title, scale) in zip(axes, panels, strict=True):
        for name, label, color, marker in [
            ("start", "Connected start", INK, "o"),
            ("step-2", "After two updates", ADDED, "s"),
        ]:
            design = rows[rows["design"] == name]
            grids = [f"{r['solid']}/{r['fluid']}" for r in design]
            axis.plot(
                grids,
                design[key] * scale,
                color=color,
                marker=marker,
                linewidth=2,
                label=label,
            )
        axis.set_title(title, fontsize=13, color=INK, pad=12)
        axis.margins(x=0.1, y=0.12)
        axis.ticklabel_format(axis="y", useOffset=False)
        axis.grid(axis="y", color="#dce4e7")
        axis.tick_params(length=0, colors=INK, pad=6)
        axis.spines[:].set_visible(False)
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncols=2,
        frameon=False,
        labelcolor=INK,
        fontsize=12,
    )
    figure.subplots_adjust(left=0.06, right=0.99, bottom=0.22, top=0.85, wspace=0.36)
    figure.savefig(ASSETS / "refinement.png", dpi=150)


if __name__ == "__main__":
    sections()
    refinement()
