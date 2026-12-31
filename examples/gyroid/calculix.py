"""Solve constrained compression of one periodic gyroid with CalculiX."""

import argparse
import logging
import subprocess  # ruff: ignore[suspicious-subprocess-import] - Run the requested local FE solver.
from pathlib import Path

import numpy as np

from examples.gyroid.comparison import compare, masters

LOGGER = logging.getLogger(__name__)
AXES = ("x", "y", "z")
DEPTHS = [0.002, 0.004, 0.006]


def constraints(nodes: np.ndarray, axis: int) -> str:
    """Use one control degree of freedom for the prescribed displacement jump."""
    control = len(nodes) + 1
    master = masters(nodes)
    lines = []
    for node in np.flatnonzero(master != np.arange(len(nodes))):
        root = master[node]
        jump = round(nodes[node, axis] - nodes[root, axis])
        for component in range(3):
            dof = component + 1
            terms = [f"{node + 1},{dof},1.", f"{root + 1},{dof},-1."]
            if component == axis and jump:
                terms.append(f"{control},1,-1.")
            lines.extend(("*EQUATION", str(len(terms)), ",".join(terms)))
    lines.extend(("*BOUNDARY", f"{master[0] + 1},1,3", f"{control},2,3"))
    return "\n".join(lines)


def deck(path: Path, nodes: np.ndarray, cells: np.ndarray, axis: int) -> None:
    """Write three equal increments with linear geometry and isotropic hardening."""
    control = len(nodes) + 1
    with path.open("x", encoding="ascii") as stream:
        print("*NODE", file=stream)
        np.savetxt(
            stream,
            np.column_stack((np.arange(1, control), nodes)),
            fmt="%d,%.15f,%.15f,%.15f",
        )
        print(f"{control},2.,2.,2.", file=stream)
        print("*ELEMENT,TYPE=C3D4,ELSET=SOLID", file=stream)
        np.savetxt(
            stream,
            np.column_stack((np.arange(1, len(cells) + 1), cells + 1)),
            fmt="%d",
            delimiter=",",
        )
        print(
            f"""*MATERIAL,NAME=J2
*ELASTIC
70000.,0.3
*PLASTIC
200.,0.
1200.,1.
*SOLID SECTION,ELSET=SOLID,MATERIAL=J2
{constraints(nodes, axis)}
*STEP,NLGEOM=NO
*STATIC,DIRECT
1.,3.
*BOUNDARY
{control},1,1,-0.006
*EL PRINT,ELSET=SOLID,FREQUENCY=1
S
*END STEP""",
            file=stream,
        )


def axial_stress(path: Path, volumes: np.ndarray, axis: int) -> np.ndarray:
    """Integrate one stress sample per Tet4 over the whole unit cell."""
    history = []
    with path.open(encoding="ascii") as stream:
        for line in stream:
            if "stresses (" not in line:
                continue
            time = float(line.split()[-1])
            np.testing.assert_allclose(time, len(history) + 1)
            rows = np.loadtxt(stream, max_rows=len(volumes), usecols=(0, 1, 2 + axis))
            order = rows[:, 0].argsort()
            np.testing.assert_array_equal(
                rows[order, 0], np.arange(1, len(volumes) + 1)
            )
            np.testing.assert_array_equal(rows[:, 1], 1)
            history.append(-volumes @ rows[order, 2])
    if len(history) != len(DEPTHS):
        msg = f"Incomplete compression history in {path}"
        raise ValueError(msg)
    return np.array(history)


def solve(
    executable: Path, directory: Path, nodes: np.ndarray, cells: np.ndarray, axis: int
) -> np.ndarray:
    """Keep the input deck, solver log and output for inspection."""
    job = AXES[axis]
    vertices = nodes[cells]
    volumes = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) / 6
    if np.any(volumes <= 0):
        msg = "Expected positively oriented tetrahedra"
        raise ValueError(msg)
    deck(directory / f"{job}.inp", nodes, cells, axis)
    with (directory / f"{job}.log").open("x", encoding="ascii") as log:
        subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] - Explicit solver path and fixed arguments, no shell.
            [executable.resolve(), "-i", job],
            cwd=directory,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return axial_stress(directory / f"{job}.dat", volumes, axis)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not args.executable.is_file():
        parser.error("Provide the path to the CalculiX executable")
    if args.output.exists():
        parser.error("Choose a new directory for the CalculiX files")
    with np.load(args.case) as case:
        if "stress" not in case:
            parser.error("Export the full case without --solid-only for compression")
        np.testing.assert_allclose(case["compression"], DEPTHS)
        args.output.mkdir(parents=True)
        stresses = []
        for i, name in enumerate(AXES):
            LOGGER.info("Solving %s compression", name)
            stress = solve(
                args.executable,
                args.output,
                case["solid_nodes"],
                case["solid_cells"],
                i,
            )
            LOGGER.info("%s   CalculiX %s   Warp %s", name, stress, case["stress"][i])
            stresses.append(stress)
        compare("Stress (MPa)", np.stack(stresses), case["stress"])
