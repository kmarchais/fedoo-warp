"""Compare the explicit Warp material and named solver against CPU Simcoon."""

import inspect
from collections.abc import Callable

import fedoo as fd
import numpy as np
import pytest
import simcoon_warp as sw
import warp as wp
from fedoo.core.increment import IncrementAssembly

from examples.simcoon_j2 import cube, plate


@pytest.mark.skipif(
    "umat" not in inspect.signature(fd.constitutivelaw.Simcoon).parameters
    or not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires both Fedoo hooks and CUDA",
)
@pytest.mark.parametrize(("model", "exponent"), [(plate, 1.0), (cube, 0.5)])
def test_explicit_umat_history(
    model: Callable[[fd.constitutivelaw.Simcoon], fd.problem.NonLinear], exponent: float
) -> None:
    def run(*, resident: bool) -> list[tuple[np.ndarray, ...]]:
        fd.Assembly.delete_memory()
        props = [210000.0, 0.3, 0.0, 250.0, 1000.0, exponent]
        law = fd.constitutivelaw.Simcoon(
            "EPICP", props, tangent_mode=2, umat=sw.umat if resident else None
        )
        problem = model(law)
        problem.set_nr_criterion("Force")
        frames = []

        def save(pb: object, *_args: object) -> None:
            assert isinstance(pb, fd.problem.NonLinear)
            if resident:
                assert isinstance(pb.assembly, IncrementAssembly)
            frames.append((
                pb.get_disp().copy(),
                np.array(pb.assembly.sv["Stress"]),
                np.array(pb.assembly.sv["Statev"]),
                np.array(pb.assembly.sv["Wm"]),
                np.array(pb.get_ext_forces()),
            ))

        problem.nlsolve(
            dt=0.25,
            tmax=1.0,
            tol_nr=1e-8,
            max_subiter=30,
            update_dt=False,
            increment_solver="wp_newton" if resident else None,
            callback=save,
            print_info=0,
        )
        return frames

    reference = run(resident=False)
    assert len(reference) == 4
    assert reference[-1][2][1].max() > 0
    for actual, expected in zip(run(resident=True), reference, strict=True):
        for value, ref in zip(actual, expected, strict=True):
            np.testing.assert_allclose(
                value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
            )
