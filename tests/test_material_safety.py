"""Material admission and stage reuse without a CUDA device."""

from types import SimpleNamespace

import fedoo as fd
import numpy as np
import pytest
import simcoon_warp as sw
from fedoo.constitutivelaw.simcoon_umat import Simcoon
from fedoo.core.increment import UnsupportedModelError
from fedoo.core.mechanical3d import MechanicalUMAT

from examples.simcoon_chaboche import PROPS as CHABOCHE
from examples.solid_voce import voce_material
from fedoo_warp.backend import (
    _extract_plane_material,
    _extract_solid_material,
    verified_solver,
)

_PROPS = (210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0)


@pytest.mark.parametrize(
    ("option", "value", "reason"),
    [
        ("tangent_mode", 1, "tangent_mode"),
        ("integrator", "closest_point", "integrator"),
        ("ncp", "other", "complementarity"),
        ("umat", np.sum, "Custom UMAT"),
    ],
)
def test_native_options(option: str, value: object, reason: str) -> None:
    law = Simcoon("EPICP", list(_PROPS), tangent_mode=2)
    setattr(law, option, value)
    with pytest.raises(UnsupportedModelError, match=reason):
        _extract_solid_material(law, nlgeom=False)
    with pytest.raises(UnsupportedModelError, match=reason):
        _extract_plane_material(law)


def test_explicit_warp_batch_uses_builtin_j2_points() -> None:
    law = Simcoon("EPICP", list(_PROPS), tangent_mode=2, umat=sw.umat)
    assert _extract_plane_material(law) == (False, 210000.0, 0.3, 250.0, 1000.0)
    material = _extract_solid_material(law, nlgeom=False)
    assert material is not None
    assert material[0] == "EPICP"
    np.testing.assert_array_equal(material[1], _PROPS)


@pytest.mark.parametrize(
    ("option", "value", "reason"),
    [
        ("tangent_mode", "auto", "tangent_mode"),
        ("integrator", "cutting_plane", "integrator"),
        ("ncp", "other", "complementarity"),
        ("umat_name", "EPCHA_closed", "Custom UMAT"),
    ],
)
def test_explicit_batch_requires_matching_options(
    option: str, value: object, reason: str
) -> None:
    law = Simcoon("EPICP", list(_PROPS), tangent_mode=2, umat=sw.umat)
    setattr(law, option, value)
    with pytest.raises(UnsupportedModelError, match=reason):
        _extract_solid_material(law, nlgeom=False)


def test_native_subclasses_and_spatial_elasticity() -> None:
    class Derived(Simcoon):
        """A different update may use the same material identifier."""

    with pytest.raises(UnsupportedModelError, match="standard Simcoon"):
        _extract_solid_material(
            Derived("EPICP", list(_PROPS), tangent_mode=2), nlgeom=False
        )
    for young in (np.array([1000.0, 2000.0]), 1000.0j, np.inf):
        law = fd.constitutivelaw.ElasticIsotrop(young, 0.3)
        assert _extract_plane_material(law) is None
        assert _extract_solid_material(law, nlgeom=False) is None


def test_pronk_admission() -> None:
    props = [3000.0, 0.3, 0.0, 1.0, 1000.0, 0.25, 200.0, 100.0]
    law = Simcoon("PRONK_closed", props, tangent_mode=2)
    assert _extract_solid_material(law, nlgeom=False) is not None
    law.props[3, 0] = 2
    assert _extract_solid_material(law, nlgeom=False) is None


def test_voce_mechanical_batch() -> None:
    law = voce_material("cpu")
    assert type(law) is MechanicalUMAT
    assert law.name == "Voce"
    assert not hasattr(law, "umat_name")
    material = _extract_solid_material(law, nlgeom=False)
    assert material is not None
    assert material[0] == "J2"
    assert _extract_plane_material(law) is None
    strain = np.zeros((6, 1))
    increment = strain.copy()
    increment[0] = 0.006
    stress, state, _, _ = law._call_umat(
        strain,
        increment,
        np.empty(0),
        np.empty(0),
        strain,
        np.eye(3)[:, :, None],
        law.props,
        np.zeros((8, 1)),
        0.0,
        1.0,
        np.zeros((4, 1)),
        None,
        ndi=3,
        tangent_mode=2,
        start=False,
        corate="log_r",
    )
    # Under uniaxial strain the von Mises stress is the axial-lateral difference.
    p = state[law.statev_label["P"], 0]
    assert p > 0
    np.testing.assert_allclose(
        stress[0, 0] - stress[1, 0], 250 + 150 * (1 - np.exp(-20 * p)), rtol=1e-11
    )
    law.n_statev = 7
    assert _extract_solid_material(law, nlgeom=False) is None


@pytest.mark.parametrize("change", ["props", "nodes", "elements", "tangent_mode"])
def test_validate_reuse(change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fd.ModelingSpace("3D")
    mesh = fd.mesh.box_mesh(nx=2, ny=2, nz=2, elm_type="hex8")
    law = Simcoon("EPICP", list(_PROPS), tangent_mode=2)
    assembly = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh)
    problem = fd.problem.NonLinear(assembly)
    problem.set_nr_criterion("Force")
    monkeypatch.setattr(
        "fedoo_warp.solid_kernels.WarpSolidEngine",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )
    trial = verified_solver(problem, device="cpu")
    assert trial is not None
    problem.bc.add("Dirichlet", mesh.node_sets["top"], "DispX", 0.001)
    trial.validate_reuse(problem)
    if change == "props":
        law.props[3, 0] += 1
    elif change == "nodes":
        mesh.nodes[0, 0] += 0.01
    elif change == "elements":
        mesh.elements[0, :2] = mesh.elements[0, 1::-1]
    else:
        law.tangent_mode = 1
    with pytest.raises(RuntimeError, match="Reset"):
        trial.validate_reuse(problem)


def test_explicit_elastic_batch_needs_solid_history_outputs() -> None:
    law = Simcoon("ELISO", [3000.0, 0.3, 0.0], tangent_mode=2, umat=sw.umat)
    assert _extract_solid_material(law, nlgeom=False) is not None
    with pytest.raises(UnsupportedModelError, match="Custom UMAT"):
        _extract_plane_material(law)
    law.umat = np.sum
    with pytest.raises(UnsupportedModelError, match="Custom UMAT"):
        _extract_solid_material(law, nlgeom=False)


def test_explicit_chaboche_requires_solid_history() -> None:
    law = Simcoon("EPCHA", CHABOCHE, tangent_mode=2, umat=sw.umat)
    assert _extract_solid_material(law, nlgeom=False) is not None
    with pytest.raises(UnsupportedModelError, match="Custom UMAT"):
        _extract_plane_material(law)
    law.n_statev = 8
    assert _extract_solid_material(law, nlgeom=False) is None


def test_substeps_require_chaboche() -> None:
    update = sw.SubsteppedChaboche(0.002)
    law = Simcoon("EPCHA", CHABOCHE, tangent_mode=2, umat=update)
    material = _extract_solid_material(law, nlgeom=False)
    assert material is not None
    np.testing.assert_array_equal(material[1], [*CHABOCHE, 0.002])
    other = Simcoon("EPICP", list(_PROPS), tangent_mode=2, umat=update)
    with pytest.raises(UnsupportedModelError, match="Custom UMAT"):
        _extract_solid_material(other, nlgeom=False)
