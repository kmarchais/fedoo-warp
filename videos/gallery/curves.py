"""Collect the measured load histories for the Fedoo plots."""

import fedoo as fd
import numpy as np

from examples.linear import tension


def series(problem: fd.problem.NonLinear, *, plastic: bool) -> list[float]:
    """Use the accepted state only, including the zero-load origin."""
    history = [0.0]

    def sample(*_args: object) -> None:
        state = problem.assembly.sv
        values = (
            np.asarray(state["Statev"])[1]
            if plastic
            else np.abs(np.asarray(state["Stress"])[4])
        )
        history.append(float(values.max()))

    problem.set_nr_criterion("Force")
    problem.nlsolve(
        dt=0.25,
        tmax=1.0,
        update_dt=False,
        tol_nr=1e-8,
        max_subiter=30,
        increment_solver="wp_newton",
        callback=sample,
        print_info=0,
    )
    np.testing.assert_equal(len(history), 5)
    return history


def curves(case: str) -> np.ndarray:
    """Return one row per measured series in the order used in the legend."""
    if case == "linear":
        return np.array([[0.0, *tension(device="cpu")]]) * 1000  # mm to micrometres

    import simcoon_warp as sw

    from examples.simcoon_j2 import cube, plate
    from examples.simcoon_linear import MATERIALS

    results = []
    if case == "j2":
        for model, exponent in ((plate, 1.0), (cube, 0.5)):
            props = [210000.0, 0.3, 0.0, 250.0, 1000.0, exponent]
            law = fd.constitutivelaw.Simcoon(
                "EPICP", props, tangent_mode=2, umat=sw.umat
            )
            results.append(series(model(law), plastic=True))
    else:
        for name, properties in MATERIALS.items():
            law = fd.constitutivelaw.Simcoon(
                name, properties, tangent_mode=2, umat=sw.umat
            )
            results.append(series(cube(law), plastic=False))
    return np.array(results)
