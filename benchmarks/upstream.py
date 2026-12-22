"""Compare the same clamped plate with Fedoo's nonlinear Simcoon driver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import fedoo as fd
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

FACTORS = (0.5, 0.85, 1.0, 0.5, 0.0)


def upstream(
    n: int, solver: str | Callable[..., np.ndarray] = "direct_scipy"
) -> tuple[Any, Any]:
    """Prepare the CPU reference problem and its assembly."""
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(n, n, elm_type="tri3")
    law = fd.constitutivelaw.Simcoon(
        "EPICP", np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0]), tangent_mode=2
    )
    a = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    p = fd.problem.NonLinear(a)
    p.set_solver(solver)  # ty: ignore[invalid-argument-type]  # Fedoo accepts callable solvers despite its str annotation.
    p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0)
    load = np.full(n, 275.0 / (n - 1))
    load[[0, -1]] *= 0.5
    right = np.asarray(mesh.node_sets["right"])
    for nodes, value in ((right[1:-1], load[1]), (right[[0, -1]], load[0])):
        p.bc.add(
            "Neumann",
            nodes,
            "DispX",
            float(value),
            start_value=0.0,
            time_func=lambda t: np.interp(t, np.linspace(0, 1, 6), (0.0, *FACTORS)),
        )
    p.set_nr_criterion("Force", elastic_initial_guess=True)
    return p, a


def run(
    n: int, backend: str, progress: Callable[[int], None] = lambda _i: None
) -> tuple[list[tuple[np.ndarray, ...]], dict[str, object]]:
    """Record displacement, stress and plastic strain for the load history."""
    from time import perf_counter

    import warp as wp

    from .implicit import plate

    modes: dict[str, dict[str, Any]] = {
        "bpx": {},
        "graph_inexact": {"graph_cg": True, "linear_rtol": 1e-4},
        "graph32": {"graph_cg": True, "precision": "float32"},
        "graph64": {"graph_cg": True},
        "graph_mixed": {"graph_cg": True, "precision": "mixed"},
        "cg": {},
        "inexact": {"linear_rtol": 1e-4},
        "mixed": {"precision": "mixed"},
        "float32": {"precision": "float32"},
        "strict32": {"precision": "float32"},
    }
    if backend not in {"fedoo", "pardiso"} and backend not in modes:
        msg = "unknown backend"
        raise ValueError(msg)
    snapshots = []
    counts = []
    residuals = []
    cpu = None
    start = perf_counter()
    if backend in {"fedoo", "pardiso"}:
        from .pardiso import PardisoSPD

        cpu = PardisoSPD() if backend == "pardiso" else None
        try:
            p, a = upstream(n, cpu or "direct_scipy")

            def save(pb: fd.problem.NonLinear) -> None:
                snapshots.append((
                    pb.get_disp().copy(),
                    np.asarray(a.sv["Stress"]).copy(),
                    a.sv["Statev"][1].copy(),
                ))
                progress(len(snapshots))

            setup = perf_counter()
            p.nlsolve(
                dt=0.2,
                tmax=1.0,
                update_dt=False,
                tol_nr=1e-8,
                max_subiter=30,
                print_info=0,
                callback=save,
            )
        finally:
            if cpu is not None:
                cpu.close()
    else:
        _, s = plate(
            n, preconditioner=None if backend == "cg" else "bpx", **modes[backend]
        )
        wp.synchronize()
        setup = perf_counter()
        for f in FACTORS:
            history = s.solve(
                f, atol=0.02 if backend in {"float32", "graph32"} else 1e-11
            )
            residuals.append(history[-1])
            counts.append(sum(s.cg_iterations))
            snapshots.append((
                s.u.numpy(),
                s.material.stress.numpy(),
                s.material.state.numpy()[1],
            ))
            progress(len(snapshots))
    end = perf_counter()
    if len(snapshots) != len(FACTORS):
        msg = "unexpected step count"
        raise RuntimeError(msg)
    return snapshots, {
        "backend": backend,
        "side": n,
        "setup_s": setup - start,
        "solve_s": end - setup,
        "total_s": end - start,
        "cg": counts,
        "residuals": residuals,
    }


def errors(
    actual: list[tuple[np.ndarray, ...]], reference: list[tuple[np.ndarray, ...]]
) -> dict[str, float]:
    """Compute peak absolute field errors over the complete load path."""
    result = {}
    for j, key in enumerate(("displacement", "stress", "plastic_strain")):
        result[key] = max(
            float(np.max(abs(a[j] - b[j])))
            for a, b in zip(actual, reference, strict=True)
        )
    return result
