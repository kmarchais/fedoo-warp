"""Exercise the installed wheel through Fedoo, with no plugin imports."""

import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Observe lazy loading in a fresh interpreter.
import sys
from importlib.metadata import distribution
from inspect import signature

import fedoo as fd
import pytest
import warp as wp

from benchmarks.upstream import upstream


def test_installed_solvers() -> None:
    points = distribution("fedoo-warp").entry_points
    names = {(ep.group, ep.name) for ep in points if ep.group.startswith("fedoo.")}
    assert names == {
        ("fedoo.linear_solvers", "wp_cg"),
        ("fedoo.increment_solvers", "wp_newton"),
    }


@pytest.mark.skipif(
    not hasattr(fd.core.base, "_load_solver"),
    reason="requires Fedoo linear solver discovery",
)
def test_builtin_then_named_linear_solver() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import numpy as np
from benchmarks.cases import plate

cpu = plate(11)
cpu.set_solver("direct_scipy")
cpu.solve()
assert "fedoo_warp" not in sys.modules and "warp" not in sys.modules

problem = plate(11)
problem.set_solver("wp_cg", device="cpu")
assert problem.solver.__module__ == "fedoo_warp.solver"
problem.solve()
np.testing.assert_allclose(problem.get_disp(), cpu.get_disp(), rtol=1e-9, atol=1e-15)
assert "fedoo_warp.backend" not in sys.modules
assert "simcoon_warp" not in sys.modules
""",
        ],
        check=True,
    )


@pytest.mark.skipif(
    "increment_solver_options"
    not in signature(fd.problem.NonLinear.nlsolve).parameters,
    reason="requires Fedoo increment solver discovery",
)
@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_named_newton_verification() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import numpy as np
import pytest
from benchmarks.upstream import upstream

def solve(verify=None):
    problem, assembly = upstream(9)
    problem.nlsolve(
        dt=0.2, tmax=1.0, tol_nr=1e-8, max_subiter=30, update_dt=False,
        increment_solver="wp_newton" if verify else None,
        increment_solver_options={"verify": verify} if verify else None,
    )
    assert (problem.assembly is assembly) == (verify != "device")
    return problem.get_disp(), np.array(assembly.sv["Stress"]), assembly.sv["Statev"][1]

reference = solve()
assert "fedoo_warp" not in sys.modules
problem, assembly = upstream(9)
with pytest.raises(ValueError, match="verify"):
    problem.nlsolve(
        dt=0.2, tmax=1.0, increment_solver="wp_newton",
        increment_solver_options={"verify": "off"},
    )
assert problem.assembly is assembly
for verify in ("device", "cpu"):
    for ref, actual in zip(reference, solve(verify), strict=True):
        tolerance = max(1e-12, 1e-6 * abs(ref).max())
        np.testing.assert_allclose(actual, ref, rtol=0, atol=tolerance)
assert "fedoo_warp.solid_kernels" not in sys.modules
""",
        ],
        check=True,
    )


@pytest.mark.skipif(
    not hasattr(fd.Problem, "constraints") or not wp.is_cuda_available(),
    reason="requires the Fedoo plugin lifecycle and CUDA",
)
def test_named_stages_validate_material() -> None:
    problem, assembly = upstream(9)

    def advance(start: float) -> None:
        problem.nlsolve(
            t0=start,
            dt=0.2,
            tmax=start + 1.0,
            tol_nr=1e-8,
            max_subiter=30,
            update_dt=False,
            increment_solver="wp_newton",
        )

    advance(0.0)
    resident = problem.assembly
    advance(1.0)
    assert problem.assembly is resident
    assembly.weakform.constitutivelaw.props[3, 0] += 1
    with pytest.raises(RuntimeError, match="Reset"):
        advance(2.0)
