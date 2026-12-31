"""Check the minimal installation in a fresh interpreter."""

import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Verify optional imports in a clean interpreter.
import sys

import fedoo as fd
import pytest


@pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "check_increment_solver"),
    reason="the experimental adapter imports Fedoo's increment API",
)
def test_attach_explains_missing_fedoo_protocol() -> None:
    # ruff: ignore[import-outside-top-level]
    from fedoo_warp import (
        attach,
    )  # Load the optional material package only for this test.

    with pytest.raises(TypeError, match=r"problem\.set_solver"):
        attach(object())


def test_base_solver_without_material_package() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["simcoon_warp"] = None
import fedoo_warp as fw

assert callable(fw.solve)
assert "fedoo_warp.backend" not in sys.modules
assert "fedoo_warp.resident" not in sys.modules
assert set(fw.__all__) == {
    "solve", "PreparedCG", "resident_solver", "verified_solver",
    "PlaneStrainLaw", "PlaneJ2", "SolidJ2"
}
import fedoo as fd
import pytest

integrated = hasattr(fd.problem.NonLinear, "check_increment_solver")
for name in fw.__all__:
    if not integrated and name in {"resident_solver", "verified_solver"}:
        with pytest.raises(ImportError, match="Fedoo integration branch"):
            getattr(fw, name)
    else:
        assert callable(getattr(fw, name))
for module in ("experimental", "periodic", "plane_kernels", "solid_kernels"):
    assert f"fedoo_warp.{module}" not in sys.modules

try:
    from fedoo_warp import attach
except ImportError as exc:
    expected = "fedoo-warp[plasticity]" if integrated else "Fedoo integration branch"
    assert expected in str(exc), exc
else:
    raise AssertionError("expected an actionable missing-extra error")
""",
        ],
        check=True,
    )


@pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "check_increment_solver"),
    reason="requires the Fedoo increment hook",
)
def test_nonlinear_material_error_before_device_setup() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            r"""
import sys
import fedoo as fd
import pytest

sys.modules["simcoon_warp"] = None
import fedoo_warp as fw

for dim in ("2Dplane", "3D"):
    fd.ModelingSpace(dim)
    if dim == "2Dplane":
        mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    else:
        mesh = fd.mesh.box_mesh(nx=3, ny=3, nz=3, elm_type="hex8")
    material = fd.constitutivelaw.ElasticIsotrop(1000.0, 0.3)
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(material),
        mesh,
        n_elm_gp=1 if dim == "2Dplane" else 8,
    )
    problem = fd.problem.NonLinear(assembly)
    problem.set_nr_criterion("Force")
    for provider in (fw.verified_solver, fw.resident_solver):
        with pytest.raises(ImportError, match=r"fedoo-warp\[plasticity\]"):
            provider(problem, fallback="cpu")
        assert problem.assembly is assembly
""",
        ],
        check=True,
    )
