"""Independent FE checks need only NumPy, SciPy and optionally scikit-fem."""

from pathlib import Path

import numpy as np
import pytest

from examples.gyroid.calculix import axial_stress
from examples.gyroid.comparison import masters


def test_unpaired_vertex_is_rejected() -> None:
    with pytest.raises(AssertionError):
        masters(np.array([[0.0, 0.1, 0.2], [1.0, 0.1, 0.3]]))


def test_calculix_uses_element_ids_and_whole_cell_volume(tmp_path: Path) -> None:
    path = tmp_path / "z.dat"
    volumes = np.array([0.2, 0.3])
    steps = [
        " stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz)"
        f" for set SOLID and time {i}\n"
        f"  2 1 -1 -2 {-10 * i} 0 0 0\n"
        f"  1 1 -1 -2 {-30 * i} 0 0 0\n"
        for i in (1, 2, 3)
    ]
    path.write_text("".join(steps), encoding="ascii")
    np.testing.assert_allclose(axial_stress(path, volumes, 2), [9, 18, 27])
    path.write_text("".join(steps[:2]), encoding="ascii")
    with pytest.raises(ValueError, match="Incomplete"):
        axial_stress(path, volumes, 2)


def test_scikit_fem_homogeneous_cell_and_slit() -> None:
    sk = pytest.importorskip("skfem")
    from examples.gyroid import check_linear as reference  # ruff: ignore[import-outside-top-level] - Keep scikit-fem optional.

    axis = np.linspace(0, 1, 5)
    cube = sk.MeshTet.init_tensor(axis, axis, axis)
    tensor = reference.stiffness(cube.p.T, cube.t.T)
    moduli = 1 / np.diag(np.linalg.inv(tensor))
    np.testing.assert_allclose(moduli, [70000.0] * 3 + [70000 / 2.6] * 3, rtol=1e-10)
    slit = sk.MeshTet.init_tensor(axis, axis / 2 + 0.25, axis)
    spaces = reference.pore_spaces(slit.p.T, slit.t.T)
    tensor = reference.permeability(slit.p.T, slit.t.T, 1.0, spaces)
    np.testing.assert_allclose(tensor[0, 0], 0.5**3 / 12, rtol=0.07)
    np.testing.assert_allclose(
        tensor, np.diag([tensor[0, 0], 0, tensor[0, 0]]), atol=1.0e-12
    )
