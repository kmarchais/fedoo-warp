"""Make one example film using Blender for 3D geometry and FFmpeg for encoding."""

import argparse
import logging
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Launch Blender without a shell.
from importlib.util import find_spec
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = (
    "plate",
    "gyroid",
    "chaboche",
    "topology",
    "gradient",
    "shape",
    "remesh",
    "pores",
    "flow",
    "coupled",
    "pareto",
)
MATERIALS = ("elastic", "cyclic", "tangent", "calibration")
PLOTS = ("linear", "j2", "visco", *MATERIALS)


def _plot_data(
    args: argparse.Namespace, data: Path, parser: argparse.ArgumentParser
) -> None:
    if args.stage == "render":
        parser.error("Plots do not have a Blender stage")
    if args.stage == "all":
        if args.case in MATERIALS:
            if not args.materials:
                parser.error(
                    "Use --materials to select the measured material histories"
                )
            with np.load(args.materials) as results:
                values = results[args.case]
        else:
            from .curves import curves

            values = curves(args.case)
        np.savez(data, values=values, frames=61, fps=12)


def _render(
    args: argparse.Namespace, folder: Path, parser: argparse.ArgumentParser
) -> None:
    data = folder / "data.npz"
    blender = shutil.which(str(args.blender))
    if blender is None:
        parser.error("Provide the Blender executable with --blender")
    if not data.exists():
        from .record import record

        temporary = folder / "pending.npz"
        record(args.case, temporary)
        temporary.replace(data)
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Explicit Blender executable, no shell.
        [
            blender,
            "-b",
            "-q",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            str(HERE / "scene.py"),
            "--",
            args.case,
            str(folder),
            args.device,
        ],
        check=True,
    )


def main() -> None:
    """Keep data and frames separate so captions can be edited without a new solve."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*SCENES, *PLOTS))
    parser.add_argument("--blender", default="blender", help="Blender executable")
    parser.add_argument(
        "--device",
        default="CPU",
        choices=("CPU", "OPTIX", "CUDA", "METAL"),
        help="Cycles render device",
    )
    parser.add_argument("--output", type=Path, default=HERE / "build")
    parser.add_argument("--stage", choices=("all", "render", "compose"), default="all")
    parser.add_argument(
        "--materials", type=Path, help="Archive from simcoon-warp examples.measurements"
    )
    args = parser.parse_args()
    if args.stage != "render":
        if shutil.which("ffmpeg") is None:
            parser.error("Install FFmpeg with libx264 support before encoding")
        if find_spec("PIL") is None:
            parser.error("Install Pillow with uv pip install 'pillow>=11'")
    folder = (args.output / args.case).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    data = folder / "data.npz"
    if args.stage == "compose" and not data.exists():
        parser.error("Run this example once before recomposing its frames")
    if args.case in PLOTS:
        _plot_data(args, data, parser)
    elif args.stage != "compose":
        _render(args, folder, parser)
    if args.stage != "render":
        from .compose import encode

        encode(args.case, folder)


if __name__ == "__main__":
    main()
