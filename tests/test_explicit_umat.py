"""Compare the explicit Warp material and named solver against CPU Simcoon."""

import inspect
from collections.abc import Callable

import fedoo as fd
import numpy as np
import pytest
import simcoon_warp as sw
import warp as wp
from fedoo.core.increment import IncrementAssembly

from examples.simcoon_chaboche import PROPS, reversal
from examples.simcoon_j2 import cube, plate
from examples.simcoon_linear import MATERIALS


@pytest.mark.skipif(
    "umat" not in inspect.signature(fd.constitutivelaw.Simcoon).parameters
    or not hasattr(fd.problem.NonLinear, "check_increment_solver")
    or not wp.is_cuda_available(),
    reason="requires both Fedoo hooks and CUDA",
)
@pytest.mark.parametrize(
    ("model", "name", "props", "limit"),
    [
        (reversal, "EPCHA", PROPS, None),
        (reversal, "EPCHA", PROPS, 0.002),
        (plate, "EPICP", [210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0], None),
        (cube, "EPICP", [210000.0, 0.3, 0.0, 250.0, 1000.0, 0.5], None),
        *((cube, name, props, None) for name, props in MATERIALS.items()),
    ],
)
def test_explicit_umat_history(
    model: Callable[[fd.constitutivelaw.Simcoon], fd.problem.NonLinear],
    name: str,
    props: list[float],
    limit: float | None,
) -> None:
    def run(*, resident: bool, batch: bool) -> list[tuple[np.ndarray, ...]]:
        fd.Assembly.delete_memory()
        update = sw.umat if batch else None
        if limit is not None:
            # Compare the same substeps under CPU and resident Newton.
            update = sw.SubsteppedChaboche(limit)
        law = fd.constitutivelaw.Simcoon(name, props, tangent_mode=2, umat=update)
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

    reference = run(resident=False, batch=False)
    assert len(reference) == 4
    if name in {"EPICP", "EPCHA"}:
        assert reference[-1][2][1].max() > 0
    elif name != "ELISO":
        assert reference[-1][3][3].max() > 0
    for resident in (False, True) if name == "EPCHA" and limit is None else (True,):
        for actual, expected in zip(
            run(resident=resident, batch=True), reference, strict=True
        ):
            for value, ref in zip(actual, expected, strict=True):
                np.testing.assert_allclose(
                    value, ref, rtol=0, atol=max(1e-12, 1e-6 * np.max(abs(ref)))
                )
