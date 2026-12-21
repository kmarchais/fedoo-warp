"""Run a verified nonlinear history with the proposed upstream Fedoo hook."""

import fedoo as fd
import numpy as np
import pytest
import warp as wp
from fedoo_warp import resident_solver, verified_solver

from benchmarks.upstream import upstream


@pytest.mark.skipif(
    not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires the Fedoo increment proposal and CUDA",
)
@pytest.mark.parametrize("provider", [verified_solver, resident_solver])
def test_verified_plate(provider):
    def solve(use_warp):
        p, a = upstream(9)
        trial = provider(p) if use_warp else None
        frames = []

        def save(pb):
            frames.append(
                (
                    pb.get_disp().copy(),
                    np.array(a.sv["Stress"]),
                    a.sv["Statev"][1].copy(),
                    np.array(a.sv["Strain"]),
                    np.array(a.sv["Wm"]),
                    pb.get_ext_forces().copy(),
                )
            )

        p.nlsolve(
            dt=0.2,
            tmax=1.0,
            tol_nr=1e-8,
            max_subiter=30,
            update_dt=False,
            callback=save,
            print_info=0,
            increment_solver=trial,
        )
        return frames

    cpu, gpu = solve(False), solve(True)
    assert len(cpu) == 5 and cpu[-1][2].max() > 0
    for reference, actual in zip(cpu, gpu, strict=True):
        for ref, field in zip(reference, actual, strict=True):
            np.testing.assert_allclose(
                field, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
            )
