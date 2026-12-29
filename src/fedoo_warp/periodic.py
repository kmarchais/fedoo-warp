"""Linear and nonlinear periodic homogenization on Warp."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import warp as wp
from simcoon_warp.chaboche import VoigtVector, epcha_point, load_voigt
from simcoon_warp.hyperelastic import neohc_cauchy_and_pk1
from simcoon_warp.plasticity import epicp_3d_point
from simcoon_warp.viscoelastic import (
    isotropic_3d,
    visco_coefficients,
    visco_point_update,
)
from warp.optim.linear import LinearOperator, cg, preconditioner
from warp.sparse import bsr_from_triplets

from ._periodic_cg import AuxiliaryGrid, periodic_system
from ._typing import kernel
from .solid_kernels import (
    IDENTITY,
    Float64,
    Tensor3D,
    Vector3D,
    _small_strain,
    _solid_assemble_general,
    _solid_geometry,
    _stress_tensor,
    _voigt_idx,
)

_IJ = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

if TYPE_CHECKING:
    from fedoo import Mesh

    IndexArray = IndexField = ScalarArray = ScalarField = ScalarField3D = (
        VectorArray
    ) = TensorArray = TensorField = VectorField3D = Any
else:
    IndexArray = wp.array[wp.int32]
    IndexField = wp.array2d[wp.int32]
    ScalarArray = wp.array[Float64]
    ScalarField = wp.array2d[Float64]
    ScalarField3D = wp.array3d[Float64]
    VectorArray = wp.array[Vector3D]
    TensorArray = wp.array[Tensor3D]
    TensorField = wp.array2d[Tensor3D]
    VectorField3D = wp.array3d[Vector3D]


_FACE_TOLERANCE = 1e-12
_FORCE_TOLERANCE = 1e-8


def periodic_mapping(mesh: Mesh) -> tuple[np.ndarray, int]:
    """Pair matching nodes on opposite faces of the unit cube."""
    cells, nodes = _periodic_nodes(mesh)
    return cells, len(nodes)


def _sorted_nodes(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep x/y/z lexicographic order without sorting structured records."""
    order = np.lexsort(nodes.T[::-1])
    rows = nodes[order]
    first = np.empty(len(rows), dtype=bool)
    first[:1] = True
    first[1:] = np.any(rows[1:] != rows[:-1], axis=1)
    return order, rows, first


def _periodic_nodes(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.asarray(mesh.nodes, dtype=np.float64)
    if not np.isfinite(coordinates).all() or np.any(
        (coordinates < -_FACE_TOLERANCE) | (coordinates > 1.0 + _FACE_TOLERANCE)
    ):
        msg = "periodic_mapping expects unit cube [0, 1]^3"
        raise ValueError(msg)
    _, _, distinct = _sorted_nodes(np.round(coordinates, 12))
    if not distinct.all():
        msg = "duplicate periodic coordinates"
        raise ValueError(msg)
    folded = np.where(np.abs(coordinates - 1.0) <= _FACE_TOLERANCE, 0.0, coordinates)
    order, rows, first = _sorted_nodes(np.round(folded, 12))
    unique = rows[first]
    counts = np.diff(np.r_[np.flatnonzero(first), len(rows)])
    if not np.array_equal(counts, 2 ** np.sum(unique == 0.0, axis=1)) or not len(
        unique
    ):
        msg = "opposite faces must match on [0, 1]^3"
        raise ValueError(msg)
    # Node zero fixes translation. A porous cell need not contain the origin.
    node_ids = np.empty(len(rows), dtype=np.int32)
    node_ids[order] = np.cumsum(first, dtype=np.int32) - 1
    return node_ids[mesh.elements], unique


@kernel
def _pbpx_restrict(fine: VectorArray, coarse: VectorArray, coarse_side: int) -> None:
    node = int(wp.tid())  # ty: ignore[invalid-argument-type]
    fine_side = 2 * coarse_side
    i = 2 * (node // (coarse_side * coarse_side))
    j = 2 * ((node // coarse_side) % coarse_side)
    k = 2 * (node % coarse_side)
    total = Vector3D()
    for a in range(3):
        for d in range(3):
            for e in range(3):
                q = (
                    (i + a + fine_side - 1) % fine_side * fine_side
                    + (j + d + fine_side - 1) % fine_side
                ) * fine_side + (k + e + fine_side - 1) % fine_side
                weight = (2 - wp.abs(a - 1)) * (2 - wp.abs(d - 1)) * (2 - wp.abs(e - 1))
                total += fine[q] * Float64(weight)
    coarse[node] = total * Float64(0.125)


@kernel
def _pbpx_prolong(
    coarse: VectorArray, fine: VectorArray, fine_side: int, scale: Float64
) -> None:
    node = int(wp.tid())  # ty: ignore[invalid-argument-type]
    coarse_side = fine_side // 2
    i = node // (fine_side * fine_side)
    j = (node // fine_side) % fine_side
    k = node % fine_side
    correction = Vector3D()
    for a in range(2):
        for d in range(2):
            for e in range(2):
                q = (
                    ((i + a) // 2 % coarse_side) * coarse_side
                    + (j + d) // 2 % coarse_side
                ) * coarse_side + (k + e) // 2 % coarse_side
                correction += coarse[q]
    fine[node] = fine[node] * scale + correction * Float64(0.125)


@kernel
def _pbpx_anchor(rhs: VectorArray, total: VectorArray) -> None:
    rhs[0] -= total[0]


@kernel
def _pbpx_pin(corr: VectorArray, out: VectorArray) -> None:
    i = wp.tid()
    out[i] = corr[i] - corr[0]


@kernel
def _pbpx_scatter(x: VectorArray, indices: IndexArray, fine: VectorArray) -> None:
    i = wp.tid()
    fine[indices[i]] = x[i]


@kernel
def _pbpx_gather(fine: VectorArray, indices: IndexArray, out: VectorArray) -> None:
    i = wp.tid()
    out[i] = fine[indices[i]] - fine[0]


def periodic_bpx(side: int, coordinates: np.ndarray | None = None) -> LinearOperator:
    """Build a periodic BPX preconditioner for nested cells."""
    if side < 4 or side % 2:
        msg = "periodic BPX requires even nested lattice side >= 4"
        raise ValueError(msg)
    indices = None
    count = side**3
    if coordinates is not None:
        ijk = np.rint(coordinates * side).astype(int)
        if not np.allclose(ijk, coordinates * side, rtol=0.0, atol=1e-9):
            msg = "periodic BPX requires nodes on the nested lattice"
            raise ValueError(msg)
        ids = np.asarray(np.ravel_multi_index(ijk.T, (side,) * 3), dtype=np.int32)
        if int(ids[0]) != 0 or len(np.unique(ids)) != len(ids):
            msg = "invalid periodic BPX lattice embedding"
            raise ValueError(msg)
        count = len(ids)
        indices = wp.array(ids, dtype=wp.int32)
    levels = [(side, wp.empty(side**3, dtype=Vector3D))]
    cur = side
    while cur > 3 and cur % 2 == 0:
        cur //= 2
        levels.append((cur, wp.empty(cur**3, dtype=Vector3D)))
    total = wp.empty(1, dtype=Vector3D)
    n0, fine = levels[0]

    def apply(
        x: wp.array[Any], _y: wp.array[Any], z: wp.array[Any], alpha: float, beta: float
    ) -> None:
        if alpha != 1 or beta != 0:
            msg = "only PCG preconditioning is supported"
            raise ValueError(msg)
        if indices is None:
            wp.copy(fine, x)
        else:
            fine.zero_()
            wp.launch(_pbpx_scatter, count, inputs=[x, indices, fine])
        wp.utils.array_sum(x, out=total)
        wp.launch(_pbpx_anchor, 1, inputs=[fine, total])
        prev = fine
        for m, buf in levels[1:]:
            wp.launch(_pbpx_restrict, m**3, inputs=[prev, buf, m])
            prev = buf
        for m, buf in reversed(levels[:-1]):
            wp.launch(
                _pbpx_prolong,
                m**3,
                inputs=[prev, buf, m, Float64(float(m) / float(cur))],
            )
            prev = buf
        if indices is None:
            wp.launch(_pbpx_pin, n0**3, inputs=[fine, z])
        else:
            wp.launch(_pbpx_gather, count, inputs=[fine, indices, z])

    return LinearOperator((3 * count, 3 * count), Float64, wp.get_device(), apply)


@kernel
def _per_blocks_iso(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    moduli: ScalarField,
    rows: IndexArray,
    cols: IndexArray,
    blocks: TensorArray,
) -> None:
    element, local_row, local_column = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    quadrature_count = weight.shape[1]
    row_node = cells[element, local_row]
    column_node = cells[element, local_column]
    block_index = (element * width + local_row) * width + local_column
    rows[block_index] = row_node
    cols[block_index] = column_node
    block = Tensor3D()
    if row_node != 0 and column_node != 0:
        bulk = moduli[element, 0]
        shear = moduli[element, 1]
        lame_lambda = bulk - Float64(2.0) * shear / Float64(3.0)
        for quadrature in range(quadrature_count):
            point_weight = weight[element, quadrature]
            row_gradient = grad[element, quadrature, local_row]
            column_gradient = grad[element, quadrature, local_column]
            dot_xy = wp.dot(row_gradient, column_gradient)
            for row in range(3):
                for column in range(3):
                    block[row, column] = block[row, column] + point_weight * (
                        lame_lambda * row_gradient[row] * column_gradient[column]
                        + shear
                        * (
                            row_gradient[column] * column_gradient[row]
                            + (dot_xy if row == column else Float64(0.0))
                        )
                    )
    elif row_node == column_node and local_row == local_column:
        block = IDENTITY
    blocks[block_index] = block


@kernel
def _per_response_iso(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    moduli: ScalarField,
    displacement: VectorArray,
    macro: Tensor3D,
    rhs: VectorArray,
    avg_stress: TensorArray,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    width = cells.shape[1]
    strain = macro
    for local_node in range(width):
        v = wp.outer(
            displacement[cells[element, local_node]],
            grad[element, quadrature, local_node],
        )
        strain += (v + wp.transpose(v)) * Float64(0.5)  # ty: ignore[unsupported-operator]
    weighted_stress = (
        isotropic_3d(strain, moduli[element, 0], moduli[element, 1])
        * weight[element, quadrature]
    )
    avg_stress[element * weight.shape[1] + quadrature] = weighted_stress
    for local_node in range(width):
        if cells[element, local_node] != 0:
            wp.atomic_add(
                rhs,
                cells[element, local_node],
                -(weighted_stress * grad[element, quadrature, local_node]),
            )


@kernel
def _per_eval_neohc(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    phases: IndexArray,
    phase_props: ScalarField,
    displacement: VectorArray,
    macro: Tensor3D,
    full_tangent: ScalarField,
    rhs: VectorArray,
    avg_stress: ScalarField,
    failure_flag: IndexArray,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    point = quadrature * element_count + element
    phase = phases[element]
    shear_modulus = phase_props[phase, 0]
    bulk_modulus = phase_props[phase, 1]
    def_grad = IDENTITY + macro
    for local_node in range(width):
        def_grad += wp.outer(
            displacement[cells[element, local_node]],
            grad[element, quadrature, local_node],
        )
    (
        ok,
        cauchy,
        pk1,
        inverse_transpose,
        jacobian,
        scaled_shear,
        volumetric_stress,
        trace,
    ) = neohc_cauchy_and_pk1(shear_modulus, bulk_modulus, def_grad)
    if ok == 0:
        wp.atomic_max(failure_flag, 0, 1)
        return
    point_weight = weight[element, quadrature]
    for k in range(6):
        avg_stress[k, point] = cauchy[k] * point_weight
    c_bulk = (
        volumetric_stress
        + bulk_modulus * jacobian
        + Float64(2.0) * scaled_shear * trace / Float64(9.0)
    )
    c_iso = volumetric_stress - scaled_shear * trace / Float64(3.0)
    for i in range(3):
        for j in range(3):
            x = inverse_transpose[i, j]
            row9 = 3 * i + j
            for k in range(3):
                for tensor_column in range(3):
                    y = inverse_transpose[k, tensor_column]
                    col9 = 3 * k + tensor_column
                    full_tangent[point, 9 * row9 + col9] = (
                        (
                            scaled_shear
                            if (i == k and j == tensor_column)
                            else Float64(0.0)
                        )
                        - (Float64(2.0) * scaled_shear / Float64(3.0))
                        * (x * def_grad[k, tensor_column] + y * def_grad[i, j])
                        + c_bulk * x * y
                        - c_iso
                        * inverse_transpose[i, tensor_column]
                        * inverse_transpose[k, j]
                    )
    for local_node in range(width):
        if cells[element, local_node] != 0:
            wp.atomic_add(
                rhs,
                cells[element, local_node],
                -(pk1 * grad[element, quadrature, local_node]) * point_weight,
            )


@kernel
def _per_eval_epcha(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    phases: IndexArray,
    phase_props: ScalarField,
    displacement: VectorArray,
    macro: Tensor3D,
    old_strain: ScalarField,
    old_state: ScalarField,
    trial_strain: ScalarField,
    trial_state: ScalarField,
    full_tangent: ScalarField,
    rhs: VectorArray,
    avg_stress: ScalarField,
    failure_flag: IndexArray,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    point = quadrature * element_count + element
    phase = phases[element]
    strain_vector = _small_strain(cells, grad, displacement, element, quadrature, macro)
    previous = load_voigt(old_strain, 0, point)
    # This solver only requests stress and tangent, so it has no work history.
    ok, stress_vector, material_tangent, _work = epcha_point(
        phase_props[phase],
        previous,
        strain_vector - previous,
        VoigtVector(),
        old_state,
        trial_state,
        point,
        1,
    )
    if ok == 0:
        wp.atomic_max(failure_flag, 0, 1)
        return
    point_weight = weight[element, quadrature]
    for k in range(6):
        trial_strain[k, point] = strain_vector[k]
        avg_stress[k, point] = stress_vector[k] * point_weight
    for i in range(9):
        voigt_row = _voigt_idx(i // 3, i % 3)
        for j in range(9):
            voigt_column = _voigt_idx(j // 3, j % 3)
            full_tangent[point, 9 * i + j] = material_tangent[voigt_row, voigt_column]
    stress_tensor = _stress_tensor(stress_vector)
    for local_node in range(width):
        if cells[element, local_node] != 0:
            wp.atomic_add(
                rhs,
                cells[element, local_node],
                -(stress_tensor * grad[element, quadrature, local_node]) * point_weight,
            )


@kernel
def _per_eval_epicp(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    phases: IndexArray,
    phase_props: ScalarField,
    displacement: VectorArray,
    macro: Tensor3D,
    old_strain: ScalarField,
    old_state: ScalarField,
    trial_strain: ScalarField,
    trial_state: ScalarField,
    full_tangent: ScalarField,
    rhs: VectorArray,
    avg_stress: ScalarField,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    point = quadrature * element_count + element
    phase = phases[element]
    strain_vector = _small_strain(cells, grad, displacement, element, quadrature, macro)
    strain_old = load_voigt(old_strain, 0, point)
    plastic_old = load_voigt(old_state, 2, point)
    zero = VoigtVector(Float64(0.0))
    young = phase_props[phase, 0]
    nu = phase_props[phase, 1]
    bulk = young / (Float64(3.0) * (Float64(1.0) - Float64(2.0) * nu))
    shear = young / (Float64(2.0) * (Float64(1.0) + nu))
    (
        stress_vector,
        eqp,
        plastic_strain,
        material_tangent,
        _w0,
        _w1,
        _w2,
        _w3,
    ) = epicp_3d_point(
        strain_vector,
        strain_old,
        zero,
        old_state[1, point],
        plastic_old,
        bulk,
        shear,
        phase_props[phase, 3],
        phase_props[phase, 4],
        phase_props[phase, 5] == Float64(0.5),
    )
    trial_state[1, point] = eqp
    point_weight = weight[element, quadrature]
    for k in range(6):
        trial_strain[k, point] = strain_vector[k]
        trial_state[2 + k, point] = plastic_strain[k]
        avg_stress[k, point] = stress_vector[k] * point_weight
    for i in range(9):
        voigt_row = _voigt_idx(i // 3, i % 3)
        for j in range(9):
            voigt_column = _voigt_idx(j // 3, j % 3)
            full_tangent[point, 9 * i + j] = material_tangent[voigt_row, voigt_column]
    stress_tensor = _stress_tensor(stress_vector)
    for local_node in range(width):
        if cells[element, local_node] != 0:
            wp.atomic_add(
                rhs,
                cells[element, local_node],
                -(stress_tensor * grad[element, quadrature, local_node]) * point_weight,
            )


@kernel
def _per_eval_visco(
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    phases: IndexArray,
    mat: ScalarField,
    zener: int,
    dt: Float64,
    displacement: VectorArray,
    macro: Tensor3D,
    ev_old: TensorField,
    ev_new: TensorField,
    acc_old: ScalarField,
    acc_new: ScalarField,
    prev_strain_m: TensorArray,
    prev_stress_m: TensorArray,
    trial_strain_m: TensorArray,
    trial_stress_m: TensorArray,
    work_old: ScalarField,
    work_new: ScalarField,
    rhs: VectorArray,
    avg_stress: ScalarField,
    write_trial: int,
) -> None:
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    element_count = cells.shape[0]
    width = cells.shape[1]
    point = quadrature * element_count + element
    grad_u = macro
    for local_node in range(width):
        grad_u += wp.outer(
            displacement[cells[element, local_node]],
            grad[element, quadrature, local_node],
        )
    strain = (grad_u + wp.transpose(grad_u)) * Float64(0.5)
    stress_tensor = visco_point_update(
        point,
        phases[element] * (ev_old.shape[1] + 1),
        strain,
        mat,
        zener,
        dt,
        ev_old,
        ev_new,
        acc_old,
        acc_new,
        prev_strain_m,
        prev_stress_m,
        work_old,
        work_new,
        write_trial,
    )
    point_weight = weight[element, quadrature]
    if write_trial != 0:
        trial_strain_m[point] = strain
        trial_stress_m[point] = stress_tensor
        avg_stress[0, point] = stress_tensor[0, 0] * point_weight
        avg_stress[1, point] = stress_tensor[1, 1] * point_weight
        avg_stress[2, point] = stress_tensor[2, 2] * point_weight
        avg_stress[3, point] = stress_tensor[0, 1] * point_weight
        avg_stress[4, point] = stress_tensor[0, 2] * point_weight
        avg_stress[5, point] = stress_tensor[1, 2] * point_weight
    for local_node in range(width):
        if cells[element, local_node] != 0:
            wp.atomic_add(
                rhs,
                cells[element, local_node],
                -(stress_tensor * grad[element, quadrature, local_node]) * point_weight,
            )


@kernel
def _per_add_du(
    displacement: VectorArray, correction: VectorArray, alpha: Float64
) -> None:
    node = wp.tid()
    if node != 0:
        displacement[node] = displacement[node] + correction[node] * alpha


@kernel
def _predict_ramp(previous: VectorArray, current: VectorArray) -> None:
    node = wp.tid()
    previous[node] = current[node] + (current[node] - previous[node])


def _make_periodic_preconditioner(
    mesh: Mesh, n_per: int, a: Any, *, multigrid: bool
) -> LinearOperator:
    if not multigrid:
        return preconditioner(a, "diag")
    uniq = np.unique(np.round(np.asarray(mesh.nodes) % 1.0, 12), axis=0)
    # Infer nested lattice side from unique coordinate spacing along x
    xs = np.unique(np.round(uniq[:, 0], 10))
    side = len(xs)
    coords = None if n_per == side**3 else uniq
    return periodic_bpx(side, coords)


def periodic_effective_stiffness(
    mesh: Mesh,
    material: np.ndarray,
    *,
    device: str = "cuda:0",
    multigrid: bool | Literal["auxiliary"] = False,
) -> np.ndarray:
    """Compute the effective 6 x 6 stiffness of a periodic unit cell.

    Parameters
    ----------
    mesh : fedoo.Mesh
        Unit-cube [0, 1]^3 mesh (``hex8``, ``hex20``, ``tet4`` or ``tet10``)
        with matching opposite faces.
    material : np.ndarray, shape (n_elements, 2)
        Bulk and shear moduli per element.
    device : str
        Warp device for assembly and solves.
    multigrid : bool or "auxiliary"
        True uses BPX on a nested lattice. "auxiliary" interpolates a BPX
        correction onto arbitrary periodic nodes and adds local relaxation.

    """
    columns, _ = _elastic_response(mesh, material, device=device, multigrid=multigrid)
    return columns


def periodic_elastic_fields(
    mesh: Mesh,
    material: np.ndarray,
    *,
    device: str = "cuda:0",
    multigrid: bool | Literal["auxiliary"] = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return stiffness and six nodal fluctuation fields in periodic node order.

    Each field corresponds to a unit engineering strain, ordered xx, yy,
    zz, xy, xz, yz. The fields have shape (6, periodic nodes, 3).
    """
    fields: list[np.ndarray] = []
    columns, _ = _elastic_response(
        mesh, material, device=device, multigrid=multigrid, fields=fields
    )
    return columns, np.stack(fields)


def periodic_axial_sensitivity(
    mesh: Mesh, material: np.ndarray, *, device: str = "cuda:0"
) -> tuple[float, np.ndarray]:
    """Return C33 and its derivative for independent element log-stiffness scales.

    Both moduli scale together. At equilibrium the fluctuation variation
    contributes zero, leaving the integral of stress contracted with strain.
    """
    columns, derivative = _elastic_response(
        mesh, material, device=device, multigrid=False, axial=True
    )
    return float(columns[2, 0]), derivative


def _elastic_response(
    mesh: Mesh,
    material: np.ndarray,
    *,
    device: str,
    multigrid: bool | Literal["auxiliary"],
    axial: bool = False,
    fields: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    c_per, nodes = _periodic_nodes(mesh)
    n_per = len(nodes)
    moduli = np.ascontiguousarray(material, dtype=np.float64)
    if moduli.shape != (len(c_per), 2) or not np.all(
        np.isfinite(moduli) & (moduli > 0.0)
    ):
        msg = "expected positive (n_elements, 2) [K, G] moduli"
        raise ValueError(msg)
    element_count, width = c_per.shape
    with wp.ScopedDevice(device):
        _, grad, weight, _ = _solid_geometry(
            mesh.nodes, np.asarray(mesh.elements), mesh.elm_type
        )
        quadrature_count = weight.shape[1]
        cells = wp.array(c_per, dtype=wp.int32)
        mat_d = wp.array(moduli, dtype=Float64)
        rows = wp.empty(element_count * width * width, dtype=wp.int32)
        cols = wp.empty_like(rows)
        blocks = wp.empty(rows.size, dtype=Tensor3D)
        wp.launch(
            _per_blocks_iso,
            (element_count, width, width),
            inputs=[cells, grad, weight, mat_d, rows, cols, blocks],
        )
        stiffness = bsr_from_triplets(n_per, n_per, rows, cols, blocks)
        grid = None
        if multigrid == "auxiliary":
            grid = AuxiliaryGrid(nodes, float(moduli[:, 1].mean()), periodic_bpx)
        elif multigrid:
            grid = _make_periodic_preconditioner(mesh, n_per, stiffness, multigrid=True)
        operator, preconditioner_op = periodic_system(stiffness, grid)
        rhs = wp.zeros(n_per, dtype=Vector3D)
        solution = wp.zeros(n_per, dtype=Vector3D)
        zero = wp.zeros(n_per, dtype=Vector3D)
        point_stress = wp.zeros(element_count * quadrature_count, dtype=Tensor3D)
        total_stress = wp.empty(1, dtype=Tensor3D)
        cols_out = []
        derivative = np.empty(0)
        for i, j in ((2, 2),) if axial else _IJ:
            macro_strain = np.zeros((3, 3), dtype=np.float64)
            macro_strain[i, j] = macro_strain[j, i] = 1.0 if i == j else 0.5
            macro = Tensor3D(*macro_strain.ravel())
            rhs.zero_()
            wp.launch(
                _per_response_iso,
                (element_count, quadrature_count),
                inputs=[cells, grad, weight, mat_d, zero, macro, rhs, point_stress],
            )
            solution.zero_()
            # A unit strain with stiff phases can meet relative CG convergence
            # before the absolute force check. Correct the true residual once.
            for attempt in range(2):
                update = wp.zeros_like(solution) if attempt else solution
                cg_result = cg(
                    operator,
                    rhs,
                    update,
                    M=preconditioner_op,
                    tol=1e-11,
                    maxiter=max(1000, 4 * n_per),
                    check_every=10,
                )
                _, residual_error, target = cast("tuple[int, float, float]", cg_result)
                if not np.isfinite(residual_error) or residual_error > max(
                    target, 1e-8
                ):
                    msg = f"periodic linear CG failed: {residual_error} > {target}"
                    raise RuntimeError(msg)
                if attempt:
                    wp.launch(
                        _per_add_du, n_per, inputs=[solution, update, Float64(1.0)]
                    )
                rhs.zero_()
                wp.launch(
                    _per_response_iso,
                    (element_count, quadrature_count),
                    inputs=[
                        cells,
                        grad,
                        weight,
                        mat_d,
                        solution,
                        macro,
                        rhs,
                        point_stress,
                    ],
                )
                imbalance = float(np.linalg.norm(rhs.numpy()))
                if imbalance <= _FORCE_TOLERANCE:
                    break
            else:
                msg = f"unbalanced periodic linear forces {imbalance}"
                raise RuntimeError(msg)
            if fields is not None:
                fields.append(solution.numpy().copy())
            if axial:
                stresses = point_stress.numpy()
                weighted = stresses.reshape(element_count, quadrature_count, 3, 3)
                trace = np.trace(weighted, axis1=2, axis2=3)
                norm = np.sum(weighted**2, axis=(2, 3))
                energy = trace**2 / (9 * moduli[:, :1]) + (norm - trace**2 / 3) / (
                    2 * moduli[:, 1:]
                )
                derivative = np.sum(energy / weight.numpy(), axis=1)
                average_stress = stresses.sum(axis=0)
            else:
                # Only the sensitivity needs per-point stresses on the host.
                wp.utils.array_sum(point_stress, out=total_stress)
                average_stress = total_stress.numpy()[0]
            cols_out.append([average_stress[r, k] for r, k in _IJ])
        return np.array(cols_out, dtype=np.float64).T, derivative


def periodic_rve_solve(
    mesh: Mesh,
    law_name: str,
    phase_props: np.ndarray,
    phases: np.ndarray,
    macro_history: np.ndarray,
    *,
    dt: float | None = None,
    tol_nr: float = 1e-8,
    max_subiter: int = 25,
    multigrid: bool | Literal["auxiliary"] = False,
    device: str = "cuda:0",
    axial_sensitivity: bool = False,
    sensitivity_axis: int = 2,
    record_fluctuations: bool = False,
    fluctuation_seed: np.ndarray | None = None,
    replay_fluctuations: np.ndarray | None = None,
    ramp_predictor: np.ndarray | None = None,
) -> dict[str, Any]:
    r"""Solve a nonlinear periodic cell for a history of macroscopic gradients.

    For a prescribed displacement gradient :math:`\bar H`, opposite faces
    share the same fluctuation :math:`\tilde u`,

    .. math::

        u(X)=\bar H X+\tilde u(X),\qquad
        F=I+\bar H+\nabla_X\tilde u.

    Small-strain laws use the symmetric part of :math:`F-I`.

    Supports ``NEOHC`` (finite strain), ``EPCHA`` (Chaboche plasticity), ``EPICP``
    (J2 plasticity), ``ZENER_closed`` and ``PRONK_closed`` on ``hex8``, ``hex20``,
    ``tet4`` and ``tet10`` meshes in pure Warp FP64 with optional BPX.

    Parameters
    ----------
    mesh : fedoo.Mesh
        Unit cell with matching nodes on opposite faces.
    law_name : str
        Material model shared by all phases.
    phase_props : np.ndarray
        Simcoon properties for each phase.
    phases : np.ndarray
        Zero-based phase index of each element.
    dt : float, optional
        Time increment for viscoelastic models.
    tol_nr : float
        Newton convergence tolerance.
    max_subiter : int
        Maximum Newton corrections per increment.
    multigrid : bool or "auxiliary"
        True uses BPX on a nested lattice. For EPICP, "auxiliary" adds
        a regular-grid correction on arbitrary periodic meshes.
    device : str
        Warp device for assembly and solves.
    macro_history : np.ndarray, shape (n_steps, 3, 3)
        Macroscopic displacement gradient ``H_bar(t)`` at each step.
    axial_sensitivity : bool
        For EPICP, return ``axial_sensitivity``, the derivative of final
        :math:`-\bar\sigma_{ii}` with respect to the log material scale of
        each element. Scale Young's modulus, yield and hardening together
        at every step. This leaves local plastic evolution at fixed strain
        unchanged, so the scale enters only via the quadrature weights.
        Also return ``axial_coordinates``, derivatives with respect to the
        original node positions at fixed periodic pairing. Boundary
        movements must preserve the unit cell and paired faces.
    sensitivity_axis : int
        Select the normal stress component for the adjoint, x (0), y (1)
        or z (2, default). The prescribed load history is independent.
    record_fluctuations : bool
        Save each accepted fluctuation in ``fluctuation_history``, with shape
        (steps, 3, periodic nodes). The affine part is excluded.
    fluctuation_seed : ndarray, optional
        Derivative of a scalar objective with respect to the accepted
        fluctuation history, in the same layout. For EPICP, return its
        pullback to physical nodes in ``fluctuation_coordinates``. Treat
        the prescribed gradients and mesh pairing as fixed.
    replay_fluctuations : ndarray, optional
        Reuse ``fluctuation_history`` from the same EPICP problem for an
        adjoint. Rebuild the plastic state in load order and check equilibrium
        at every step. A failed check invalidates the history.
    ramp_predictor : ndarray, optional
        Initial guess (periodic nodes, 3) for the first EPICP increment.
        For a uniform strain ramp, extrapolate the last two equilibria for
        subsequent guesses. Only converged states enter the material history.

    """
    if law_name not in {"NEOHC", "EPCHA", "EPICP", "ZENER_closed", "PRONK_closed"}:
        msg = f"unsupported periodic law {law_name!r}"
        raise ValueError(msg)
    if sensitivity_axis not in {0, 1, 2}:
        msg = "Expected sensitivity_axis 0, 1 or 2"
        raise ValueError(msg)
    if axial_sensitivity and fluctuation_seed is not None:
        msg = "Choose one periodic adjoint objective per solve"
        raise ValueError(msg)
    differentiate = axial_sensitivity or fluctuation_seed is not None
    if differentiate and law_name != "EPICP":
        msg = "Periodic sensitivities require EPICP"
        raise ValueError(msg)
    if replay_fluctuations is not None and not differentiate:
        msg = "A replay requires a periodic sensitivity objective"
        raise ValueError(msg)
    if multigrid == "auxiliary" and law_name != "EPICP":
        msg = "Auxiliary grid preconditioning requires EPICP"
        raise ValueError(msg)
    c_per, nodes = _periodic_nodes(mesh)
    n_per = len(nodes)
    phase_ids = np.ascontiguousarray(phases, dtype=np.int32)
    props_arr = np.ascontiguousarray(phase_props, dtype=np.float64)
    if props_arr.ndim == 1:
        props_arr = props_arr[None, :]
    if law_name == "EPICP" and (
        props_arr.ndim != 2
        or props_arr.shape[1] != 6
        or not np.isfinite(props_arr).all()
        or np.any(props_arr[:, 2] != 0)
        or not np.isin(props_arr[:, 5], (0.5, 1.0)).all()
        or np.any(props_arr[:, 0] <= 0)
        or np.any(props_arr[:, 1] <= -1)
        or np.any(props_arr[:, 1] >= 0.5)
        or np.any(props_arr[:, 3] <= 0)
        or np.any(props_arr[:, 4] < 0)
    ):
        msg = "invalid isothermal EPICP properties or hardening exponent"
        raise ValueError(msg)
    strain_history = np.ascontiguousarray(macro_history, dtype=np.float64)
    if strain_history.ndim != 3 or strain_history.shape[1:] != (3, 3):
        msg = "macro_history must have shape (n_steps, 3, 3)"
        raise ValueError(msg)
    if ramp_predictor is not None:
        if law_name != "EPICP" or replay_fluctuations is not None:
            msg = "A ramp predictor requires an EPICP solve without replay"
            raise ValueError(msg)
        if (
            ramp_predictor.shape != (n_per, 3)
            or not np.isfinite(ramp_predictor).all()
            or np.any(ramp_predictor[0] != 0)
        ):
            msg = "Expected a finite (periodic nodes, 3) predictor pinned at node 0"
            raise ValueError(msg)
        if not len(strain_history) or not np.array_equal(
            strain_history,
            np.arange(1, len(strain_history) + 1)[:, None, None] * strain_history[0],
        ):
            msg = "A ramp predictor requires equal macro strain increments from zero"
            raise ValueError(msg)
    if fluctuation_seed is not None and (
        fluctuation_seed.shape != (len(strain_history), 3, n_per)
        or not np.isfinite(fluctuation_seed).all()
    ):
        msg = "Expected finite fluctuation seeds with shape (steps, 3, periodic nodes)"
        raise ValueError(msg)
    if replay_fluctuations is not None and (
        replay_fluctuations.shape != (len(strain_history), 3, n_per)
        or not np.isfinite(replay_fluctuations).all()
        or np.any(replay_fluctuations[:, :, 0] != 0)
    ):
        msg = "Expected finite replay data (steps, 3, periodic nodes) pinned at node 0"
        raise ValueError(msg)
    if differentiate and (
        phase_ids.shape != (len(c_per),)
        or np.any(phase_ids < 0)
        or np.any(phase_ids >= len(props_arr))
        or not len(strain_history)
    ):
        msg = "Expected valid element phases and a nonempty strain history"
        raise ValueError(msg)
    n_steps = len(strain_history)
    step_dt = (1.0 / n_steps) if dt is None else float(dt)

    element_count, width = c_per.shape
    with wp.ScopedDevice(device):
        physical_cells, grad, weight, failure_flag = _solid_geometry(
            mesh.nodes, np.asarray(mesh.elements), mesh.elm_type
        )
        quadrature_count = weight.shape[1]
        n_gp = element_count * quadrature_count
        cells = wp.array(c_per, dtype=wp.int32)
        device_phases = wp.array(phase_ids, dtype=wp.int32)
        free_np = np.ones((n_per, 3), dtype=np.float64)
        free_np[0] = 0.0
        free_d = wp.array(free_np, dtype=Vector3D)
        rows = wp.empty(element_count * width * width, dtype=wp.int32)
        cols = wp.empty_like(rows)
        blocks = wp.empty(rows.size, dtype=Tensor3D)
        displacement = wp.zeros(n_per, dtype=Vector3D)
        candidate = wp.zeros(n_per, dtype=Vector3D)
        correction = wp.zeros(n_per, dtype=Vector3D)
        rhs = wp.zeros(n_per, dtype=Vector3D)
        avg_s = wp.zeros((6, n_gp), dtype=Float64)
        stress_history: list[np.ndarray] = []
        fluctuations: list[np.ndarray] = []
        cg_iters_total = 0

        def accepted_history() -> dict[str, Any]:
            history = {
                "macro_stress": np.stack(stress_history),
                "fluctuation": displacement.numpy().T,
                "cg_iterations": cg_iters_total,
            }
            if record_fluctuations:
                history["fluctuation_history"] = np.stack(fluctuations)
            return history

        if law_name in {"ZENER_closed", "PRONK_closed"}:
            zener = 1 if law_name == "ZENER_closed" else 0
            materials, tangents = zip(
                *(visco_coefficients(law_name, step_dt, row) for row in props_arr),
                strict=True,
            )
            branch_count = len(materials[0]) - 1
            mat_stack = np.ascontiguousarray(
                np.stack(materials).reshape(-1, 4), dtype=np.float64
            )
            tan_elem = np.ascontiguousarray(
                np.stack(tangents)[phase_ids], dtype=np.float64
            )
            mat_d = wp.array(mat_stack, dtype=Float64)
            wp.launch(
                _per_blocks_iso,
                (element_count, width, width),
                inputs=[
                    cells,
                    grad,
                    weight,
                    wp.array(tan_elem, dtype=Float64),
                    rows,
                    cols,
                    blocks,
                ],
            )
            stiffness = bsr_from_triplets(n_per, n_per, rows, cols, blocks)
            preconditioner_op = _make_periodic_preconditioner(
                mesh, n_per, stiffness, multigrid=bool(multigrid)
            )
            ev_old = wp.zeros((n_gp, branch_count), dtype=Tensor3D)
            ev_new = wp.zeros((n_gp, branch_count), dtype=Tensor3D)
            acc_old = wp.zeros((n_gp, branch_count), dtype=Float64)
            acc_new = wp.zeros((n_gp, branch_count), dtype=Float64)
            prev_e = wp.zeros(n_gp, dtype=Tensor3D)
            prev_s = wp.zeros(n_gp, dtype=Tensor3D)
            trial_e = wp.zeros(n_gp, dtype=Tensor3D)
            trial_s = wp.zeros(n_gp, dtype=Tensor3D)
            w_old = wp.zeros((4, n_gp), dtype=Float64)
            w_new = wp.zeros((4, n_gp), dtype=Float64)
            zero = wp.zeros(n_per, dtype=Vector3D)

            for h_bar in strain_history:
                macro = Tensor3D(*h_bar.ravel())
                rhs.zero_()
                wp.launch(
                    _per_eval_visco,
                    (element_count, quadrature_count),
                    inputs=[
                        cells,
                        grad,
                        weight,
                        device_phases,
                        mat_d,
                        zener,
                        Float64(step_dt),
                        zero,
                        macro,
                        ev_old,
                        ev_new,
                        acc_old,
                        acc_new,
                        prev_e,
                        prev_s,
                        trial_e,
                        trial_s,
                        w_old,
                        w_new,
                        rhs,
                        avg_s,
                        0,
                    ],
                )
                displacement.zero_()
                res = cg(
                    stiffness,
                    rhs,
                    displacement,
                    M=preconditioner_op,
                    tol=1e-11,
                    maxiter=max(1000, 4 * n_per),
                    check_every=10,
                )
                it_cg, residual_error, target = cast("tuple[int, float, float]", res)
                cg_iters_total += it_cg
                if not np.isfinite(residual_error) or residual_error > max(
                    target, 1e-8
                ):
                    msg = f"periodic visco CG failed: {residual_error} > {target}"
                    raise RuntimeError(msg)
                rhs.zero_()
                wp.launch(
                    _per_eval_visco,
                    (element_count, quadrature_count),
                    inputs=[
                        cells,
                        grad,
                        weight,
                        device_phases,
                        mat_d,
                        zener,
                        Float64(step_dt),
                        displacement,
                        macro,
                        ev_old,
                        ev_new,
                        acc_old,
                        acc_new,
                        prev_e,
                        prev_s,
                        trial_e,
                        trial_s,
                        w_old,
                        w_new,
                        rhs,
                        avg_s,
                        1,
                    ],
                )
                if float(np.linalg.norm(rhs.numpy())) > max(tol_nr, 1e-7):
                    msg = "unbalanced periodic visco forces"
                    raise RuntimeError(msg)
                wp.copy(ev_old, ev_new)
                wp.copy(acc_old, acc_new)
                wp.copy(prev_e, trial_e)
                wp.copy(prev_s, trial_s)
                wp.copy(w_old, w_new)
                stress_history.append(avg_s.numpy().sum(axis=1))
                if record_fluctuations:
                    fluctuations.append(displacement.numpy().T.copy())
            return accepted_history()

        checkpoints = []
        # Nonlinear periodic Newton (NEOHC, EPCHA, EPICP)
        props_d = wp.array(props_arr, dtype=Float64)
        full_tangent = wp.empty((n_gp, 81), dtype=Float64)
        old_strain = wp.zeros((6, n_gp), dtype=Float64)
        trial_strain = wp.zeros((6, n_gp), dtype=Float64)
        n_state = 33 if law_name == "EPCHA" else 8
        old_state = wp.zeros((n_state, n_gp), dtype=Float64)
        trial_state = wp.zeros((n_state, n_gp), dtype=Float64)

        pre_mg = None
        if multigrid == "auxiliary":
            shear = props_arr[:, 0] / (2 * (1 + props_arr[:, 1]))
            pre_mg = AuxiliaryGrid(nodes, float(shear.mean()), periodic_bpx)
        elif multigrid:
            pre_mg = _make_periodic_preconditioner(mesh, n_per, None, multigrid=True)

        mean_stress = wp.empty((6, 1), dtype=Float64)
        previous = None
        if ramp_predictor is not None:
            previous = wp.zeros_like(displacement)
            displacement.assign(np.ascontiguousarray(ramp_predictor, dtype=np.float64))
        for step, h_bar in enumerate(strain_history):
            macro = Tensor3D(*h_bar.ravel())
            if previous is not None and step:
                wp.launch(_predict_ramp, n_per, inputs=[previous, displacement])
                previous, displacement = displacement, previous
            if replay_fluctuations is not None:
                displacement.assign(
                    np.ascontiguousarray(replay_fluctuations[step].T, dtype=np.float64)
                )
            best = float("inf")
            alpha = 1.0
            has_step = False
            accepted_stress = None
            for iteration in range(max_subiter + 1):
                rhs.zero_()
                failure_flag.zero_()
                if law_name == "NEOHC":
                    wp.launch(
                        _per_eval_neohc,
                        (element_count, quadrature_count),
                        inputs=[
                            cells,
                            grad,
                            weight,
                            device_phases,
                            props_d,
                            displacement,
                            macro,
                            full_tangent,
                            rhs,
                            avg_s,
                            failure_flag,
                        ],
                    )
                elif law_name == "EPCHA":
                    wp.launch(
                        _per_eval_epcha,
                        (element_count, quadrature_count),
                        inputs=[
                            cells,
                            grad,
                            weight,
                            device_phases,
                            props_d,
                            displacement,
                            macro,
                            old_strain,
                            old_state,
                            trial_strain,
                            trial_state,
                            full_tangent,
                            rhs,
                            avg_s,
                            failure_flag,
                        ],
                    )
                else:
                    wp.launch(
                        _per_eval_epicp,
                        (element_count, quadrature_count),
                        inputs=[
                            cells,
                            grad,
                            weight,
                            device_phases,
                            props_d,
                            displacement,
                            macro,
                            old_strain,
                            old_state,
                            trial_strain,
                            trial_state,
                            full_tangent,
                            rhs,
                            avg_s,
                        ],
                    )
                norm = float(np.linalg.norm(rhs.numpy()))
                is_bad = int(failure_flag.numpy()[0]) != 0 or not np.isfinite(norm)
                if replay_fluctuations is None and (
                    is_bad or (has_step and norm > best * 1.05)
                ):
                    if not has_step or alpha <= 2**-10:
                        msg = f"periodic Newton failed to converge: norm={norm}"
                        raise RuntimeError(msg)
                    alpha *= 0.5
                    wp.copy(displacement, candidate)
                    wp.launch(
                        _per_add_du,
                        n_per,
                        inputs=[displacement, correction, Float64(alpha)],
                    )
                    continue
                # Transfer six components instead of all quadrature data on
                # each trial. Keep the original sum for the reported history.
                wp.utils.array_sum(avg_s, out=mean_stress, axis=1)
                limit = tol_nr * max(float(np.linalg.norm(mean_stress.numpy())), 1.0)
                if not is_bad and (
                    norm <= 2 * limit or replay_fluctuations is not None
                ):
                    # Certify acceptance against the exact reported reduction.
                    reported = avg_s.numpy().sum(axis=1)
                    limit = tol_nr * max(float(np.linalg.norm(reported)), 1.0)
                    if norm <= limit:
                        accepted_stress = reported
                        break
                if replay_fluctuations is not None:
                    msg = (
                        f"Replay violates equilibrium at step {step + 1}: "
                        f"residual={norm}, limit={limit}"
                    )
                    raise ValueError(msg)
                if iteration == max_subiter:
                    break
                best = norm
                wp.launch(
                    _solid_assemble_general,
                    (element_count, width, width),
                    inputs=[
                        cells,
                        grad,
                        weight,
                        free_d,
                        full_tangent,
                        rows,
                        cols,
                        blocks,
                    ],
                )
                stiffness = bsr_from_triplets(n_per, n_per, rows, cols, blocks)
                if law_name == "EPICP" or isinstance(pre_mg, AuxiliaryGrid):
                    operator, preconditioner_op = periodic_system(stiffness, pre_mg)
                else:
                    operator = stiffness
                    preconditioner_op = (
                        pre_mg
                        if pre_mg is not None
                        else preconditioner(stiffness, "diag")
                    )
                correction.zero_()
                res = cg(
                    operator,
                    rhs,
                    correction,
                    M=preconditioner_op,
                    tol=1e-10,
                    maxiter=max(1000, 4 * n_per),
                    check_every=10,
                )
                it_cg, residual_error, target = cast("tuple[int, float, float]", res)
                cg_iters_total += it_cg
                if not np.isfinite(residual_error) or residual_error > max(
                    target, 1e-7
                ):
                    msg = f"periodic nonlinear CG failed: {residual_error} > {target}"
                    raise RuntimeError(msg)
                wp.copy(candidate, displacement)
                alpha = 1.0
                has_step = True
                wp.launch(
                    _per_add_du, n_per, inputs=[displacement, correction, Float64(1.0)]
                )
            if accepted_stress is None:
                msg = f"periodic Newton exceeded {max_subiter} iterations"
                raise RuntimeError(msg)
            if differentiate:
                checkpoints.append((
                    macro,
                    wp.clone(displacement, requires_grad=True),
                    wp.clone(old_state, requires_grad=True),
                ))
            if law_name in {"EPCHA", "EPICP"}:
                wp.copy(old_strain, trial_strain)
                wp.copy(old_state, trial_state)
            stress_history.append(accepted_stress)
            if record_fluctuations:
                fluctuations.append(displacement.numpy().T.copy())

        result = accepted_history()

        if differentiate:
            weights_bar, nodes_bar = _reverse_epicp(
                sensitivity_axis,
                physical_cells,
                mesh.n_nodes,
                checkpoints,
                cells,
                grad,
                weight,
                device_phases,
                props_d,
                free_d,
                full_tangent,
                rows,
                cols,
                blocks,
                pre_mg,
                fluctuation_seed,
            )
            if axial_sensitivity:
                result["axial_sensitivity"] = weights_bar
                result["axial_coordinates"] = nodes_bar
            else:
                result["fluctuation_coordinates"] = nodes_bar
        return result


def _reverse_epicp(
    axis: int,
    physical_cells: IndexField,
    node_count: int,
    checkpoints: list[tuple[Tensor3D, VectorArray, ScalarField]],
    cells: IndexField,
    grad: VectorField3D,
    weight: ScalarField,
    phases: IndexArray,
    props: ScalarField,
    free: VectorArray,
    tangent: ScalarField,
    rows: IndexArray,
    cols: IndexArray,
    blocks: TensorArray,
    multigrid: LinearOperator | AuxiliaryGrid | None,
    fluctuation_seed: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay converged returns, with one implicit equilibrium adjoint per step."""
    count, width = cells.shape
    nodes = free.size
    points = weight.size
    scales = wp.clone(weight, requires_grad=True)
    total = wp.zeros_like(weight)
    coordinates = wp.zeros(node_count, dtype=Vector3D)
    grad.requires_grad = True
    # Previous total strain only contributes to unused work increments.
    previous = wp.zeros((6, points), dtype=Float64)
    strain = wp.empty_like(previous)
    carry = wp.zeros_like(checkpoints[0][2], requires_grad=False)
    direct = wp.zeros_like(previous)
    if fluctuation_seed is None:
        direct[axis : axis + 1].fill_(-1.0)
    for index in reversed(range(len(checkpoints))):
        macro, displacement, history = checkpoints[index]
        residual = wp.zeros(nodes, dtype=Vector3D, requires_grad=True)
        stress = wp.empty_like(previous, requires_grad=True)
        state = wp.zeros_like(history, requires_grad=True)
        scales.grad.zero_()
        grad.grad.zero_()
        with wp.Tape() as tape:
            wp.launch(
                _per_eval_epicp,
                weight.shape,
                inputs=[
                    cells,
                    grad,
                    scales,
                    phases,
                    props,
                    displacement,
                    macro,
                    previous,
                    history,
                ],
                outputs=[strain, state, tangent, residual, stress],
            )
        tape.backward(grads={stress: direct, state: carry})
        if fluctuation_seed is not None:
            seed = wp.array(fluctuation_seed[index].T, dtype=Vector3D)
            wp.launch(_add_seed, nodes, inputs=[seed, displacement.grad])
        displacement.grad[0:1].zero_()
        # The consistent J2 tangent is symmetric. The residual is minus
        # internal force, so its adjoint seed has a positive sign.
        wp.launch(
            _solid_assemble_general,
            (count, width, width),
            inputs=[cells, grad, weight, free, tangent, rows, cols, blocks],
        )
        stiffness = bsr_from_triplets(nodes, nodes, rows, cols, blocks)
        operator, pre = periodic_system(stiffness, multigrid)
        adjoint = wp.zeros_like(residual, requires_grad=False)
        outcome = cg(
            operator,
            displacement.grad,
            adjoint,
            M=pre,
            tol=1e-10,
            maxiter=max(1000, 4 * nodes),
            check_every=10,
        )
        _, error, target = cast("tuple[int, float, float]", outcome)
        if not np.isfinite(error) or error > max(target, 1e-7):
            msg = f"Periodic adjoint CG failed: {error} > {target}"
            raise RuntimeError(msg)
        tape.zero()
        tape.backward(grads={stress: direct, state: carry, residual: adjoint})
        wp.launch(
            _geometry_pullback,
            weight.shape,
            inputs=[
                physical_cells,
                grad,
                grad.grad,
                weight,
                scales.grad,
                total,
                coordinates,
            ],
        )
        wp.copy(carry, history.grad)
        direct.zero_()
    return np.sum(total.numpy(), axis=1), coordinates.numpy()


@kernel
def _add_seed(seed: VectorArray, target: VectorArray) -> None:
    i = wp.tid()
    target[i] = target[i] + seed[i]


@kernel
def _geometry_pullback(
    cells: IndexField,
    gradient: VectorField3D,
    gradient_bar: VectorField3D,
    weight: ScalarField,
    weight_bar: ScalarField,
    total: ScalarField,
    coordinates: VectorArray,
) -> None:
    """Pull volume and inverse Jacobian derivatives back to the original nodes."""
    element, quadrature = wp.tid()  # ty: ignore[invalid-assignment, not-iterable]
    volume_term = weight[element, quadrature] * weight_bar[element, quadrature]
    total[element, quadrature] += volume_term
    pullback = volume_term * IDENTITY
    for local in range(cells.shape[1]):
        pullback -= wp.outer(
            gradient[element, quadrature, local],
            gradient_bar[element, quadrature, local],
        )
    for local in range(cells.shape[1]):
        wp.atomic_add(
            coordinates,
            cells[element, local],
            pullback * gradient[element, quadrature, local],
        )
