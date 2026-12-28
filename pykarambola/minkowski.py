# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
All Minkowski tensor calculations — vectorized with NumPy.

Each function returns a dict mapping label -> MinkValResult.
"""

import warnings

import numpy as np
from .triangulation import LABEL_UNASSIGNED, NEIGHBOUR_UNASSIGNED
from .results import MinkValResult
from .tensor import SymmetricMatrix3, Rank3Tensor, SymmetricRank4Tensor


def _group_by_label(labels, unique_labels=None):
    """Return {label: boolean_mask} for each unique label."""
    if unique_labels is None:
        unique_labels = np.unique(labels)
    return {int(lab): labels == lab for lab in unique_labels}


def _default_scalar():
    return MinkValResult(result=0.0)


def _default_vector():
    return MinkValResult(result=np.zeros(3, dtype=np.float64))


def _default_matrix():
    return MinkValResult(result=SymmetricMatrix3())


def _default_rank3():
    return MinkValResult(result=Rank3Tensor())


def _default_rank4():
    return MinkValResult(result=SymmetricRank4Tensor())


def get_ref_vec(label, w_scalar, w_vector, eps=1e-12, denominator_name=None):
    """Compute reference vector (centroid) = w_vector / w_scalar for a label.

    Falls back to the origin and emits a warning when the scalar denominator
    is near zero (e.g. open surfaces, flat surfaces, or toroidal shapes where
    the Euler characteristic is zero).
    """
    s = w_scalar[label].result
    if abs(s) < eps:
        hint = f" ({denominator_name})" if denominator_name else ""
        warnings.warn(
            f"Scalar denominator{hint} near zero for label {label}; "
            "falling back to origin reference.",
            stacklevel=3,
        )
        return np.zeros(3)
    return w_vector[label].result / s


def _build_ref_arr(unique_labels, ref_vecs):
    """Build a (L, 3) float64 reference-vector array aligned with unique_labels."""
    ref_arr = np.zeros((len(unique_labels), 3), dtype=np.float64)
    for idx, lab in enumerate(unique_labels):
        lab_int = int(lab)
        if lab_int in ref_vecs:
            ref_arr[idx] = np.asarray(ref_vecs[lab_int], dtype=np.float64)
    return ref_arr


# ============================================================================
# Scalar functionals
# ============================================================================

def calculate_w000(surface, ref_vecs=None):
    """Volume via divergence theorem: (1/3) * sum(com . normal * area)."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    if ref_vecs is not None:
        ref_per_face = _build_ref_arr(unique_labels, ref_vecs)[inv]
        c1 = surface._verts[surface._faces[:, 0]] - ref_per_face
        c2 = surface._verts[surface._faces[:, 1]] - ref_per_face
        c3 = surface._verts[surface._faces[:, 2]] - ref_per_face
        coms = (c1 + c2 + c3) / 3.0
    else:
        coms = surface._coms
    com_dot_n = np.sum(coms * surface._normals, axis=1)  # (F,)
    vals = com_dot_n * surface._areas / 3.0  # (F,)

    sums = np.bincount(inv, weights=vals, minlength=len(unique_labels))

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_scalar()
        r.result = float(sums[idx])
        results[int(lab)] = r
    return results


def calculate_w100(surface):
    """Surface area: (1/3) * sum(area)."""
    if len(surface._faces) == 0:
        return {}
    vals = surface._areas / 3.0

    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    sums = np.bincount(inv, weights=vals, minlength=len(unique_labels))

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_scalar()
        r.result = float(sums[idx])
        results[int(lab)] = r
    return results


def calculate_w200(surface):
    """Mean curvature integral via dihedral angles."""
    if len(surface._faces) == 0:
        return {}
    # sum over edges: alpha * edge_length / 12
    vals = surface._dihedral_angles * surface._edge_lengths / 12.0  # (F, 3)
    per_tri = np.sum(vals, axis=1)  # (F,)

    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    sums = np.bincount(inv, weights=per_tri, minlength=len(unique_labels))

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_scalar()
        r.result = float(sums[idx])
        results[int(lab)] = r
    return results


def calculate_w300(surface):
    """Gaussian curvature (Euler characteristic) via angle deficit."""
    F = surface.n_triangles()
    if F == 0:
        return {}

    # Guard: vertices with zero angle sum (isolated or fully degenerate triangles)
    # contribute nothing to the Gaussian curvature integral.
    if np.any(surface._vertex_angle_sums <= 0):
        warnings.warn(
            "Mesh contains vertices with zero or negative angle sum (isolated or "
            "degenerate triangles); their Gaussian curvature contribution is set to zero.",
            stacklevel=2,
        )

    per_tri = np.zeros(F, dtype=np.float64)
    for j in range(3):
        vert_idx = surface._faces[:, j]  # (F,)
        angle = surface._vertex_angles[:, j]  # (F,)
        angle_sum = surface._vertex_angle_sums[vert_idx]  # (F,)
        safe_angle_sum = np.where(angle_sum > 0, angle_sum, 1.0)
        w3_part = np.where(
            angle_sum > 0,
            2.0 * np.pi * (angle / safe_angle_sum) - angle,
            0.0,
        )
        per_tri += w3_part / 3.0

    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    sums = np.bincount(inv, weights=per_tri, minlength=len(unique_labels))

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_scalar()
        r.result = float(sums[idx])
        results[int(lab)] = r
    return results


# ============================================================================
# Vector functionals
# ============================================================================

def calculate_w010(surface, ref_vecs=None):
    """Volume integral of position (first moment)."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    c1 = surface._verts[surface._faces[:, 0]]  # (F, 3)
    c2 = surface._verts[surface._faces[:, 1]]
    c3 = surface._verts[surface._faces[:, 2]]
    if ref_vecs is not None:
        ref_per_face = _build_ref_arr(unique_labels, ref_vecs)[inv]
        c1 = c1 - ref_per_face
        c2 = c2 - ref_per_face
        c3 = c3 - ref_per_face
    v = c2 - c1
    w = c3 - c1
    cross_vw = np.cross(v, w)  # (F, 3)

    result_vals = np.zeros((len(surface._faces), 3), dtype=np.float64)
    for i in range(3):
        ip1 = (i + 1) % 3
        part1 = (2 * v[:, i] * v[:, ip1]
                 + v[:, ip1] * w[:, i]
                 + 4 * c1[:, ip1] * (v[:, i] + w[:, i])
                 + v[:, i] * w[:, ip1]
                 + 2 * w[:, i] * w[:, ip1]
                 + 4 * c1[:, i] * (3 * c1[:, ip1] + v[:, ip1] + w[:, ip1]))
        vf = cross_vw[:, ip1]
        result_vals[:, i] = vf * part1 / 24.0

    L = len(unique_labels)
    vec_sums = np.empty((L, 3), dtype=np.float64)
    for d in range(3):
        vec_sums[:, d] = np.bincount(inv, weights=result_vals[:, d], minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_vector()
        r.result = vec_sums[idx].copy()
        results[int(lab)] = r
    return results


def calculate_w110(surface, ref_vecs=None):
    """Surface-weighted position: (1/3) * sum(com * area)."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    if ref_vecs is not None:
        ref_per_face = _build_ref_arr(unique_labels, ref_vecs)[inv]
        c1 = surface._verts[surface._faces[:, 0]] - ref_per_face
        c2 = surface._verts[surface._faces[:, 1]] - ref_per_face
        c3 = surface._verts[surface._faces[:, 2]] - ref_per_face
        coms = (c1 + c2 + c3) / 3.0
    else:
        coms = surface._coms
    vals = coms * (surface._areas[:, None] / 3.0)  # (F, 3)

    L = len(unique_labels)
    vec_sums = np.empty((L, 3), dtype=np.float64)
    for d in range(3):
        vec_sums[:, d] = np.bincount(inv, weights=vals[:, d], minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_vector()
        r.result = vec_sums[idx].copy()
        results[int(lab)] = r
    return results


def calculate_w210(surface, ref_vecs=None):
    """Curvature-weighted position via dihedral angles."""
    F = surface.n_triangles()
    if F == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    ref_per_face = _build_ref_arr(unique_labels, ref_vecs)[inv] if ref_vecs is not None else None
    # For each edge j of each triangle: alpha * edge_length * (v_j + v_{j+1}) / 24
    result_vals = np.zeros((F, 3), dtype=np.float64)

    for j in range(3):
        j1 = (j + 1) % 3
        e_c1 = surface._verts[surface._faces[:, j]]   # (F, 3)
        e_c2 = surface._verts[surface._faces[:, j1]]   # (F, 3)
        if ref_per_face is not None:
            e_c1 = e_c1 - ref_per_face
            e_c2 = e_c2 - ref_per_face
        alpha = surface._dihedral_angles[:, j]          # (F,)
        e_len = surface._edge_lengths[:, j]             # (F,)
        coeff = alpha * e_len / 24.0                    # (F,)
        result_vals += coeff[:, None] * (e_c1 + e_c2)

    L = len(unique_labels)
    vec_sums = np.empty((L, 3), dtype=np.float64)
    for d in range(3):
        vec_sums[:, d] = np.bincount(inv, weights=result_vals[:, d], minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_vector()
        r.result = vec_sums[idx].copy()
        results[int(lab)] = r
    return results


def calculate_w310(surface, ref_vecs=None):
    """Gaussian curvature-weighted position via angle deficit."""
    F = surface.n_triangles()
    if F == 0:
        return {}
    if np.any(surface._vertex_angle_sums <= 0):
        warnings.warn(
            "Mesh contains vertices with zero or negative angle sum (isolated or "
            "degenerate triangles); their contribution is set to zero.",
            stacklevel=2,
        )

    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    ref_per_face = _build_ref_arr(unique_labels, ref_vecs)[inv] if ref_vecs is not None else None
    result_vals = np.zeros((F, 3), dtype=np.float64)

    for j in range(3):
        vert_idx = surface._faces[:, j]
        angle = surface._vertex_angles[:, j]
        angle_sum = surface._vertex_angle_sums[vert_idx]
        pos = surface._verts[vert_idx]  # (F, 3)
        if ref_per_face is not None:
            pos = pos - ref_per_face
        safe_angle_sum = np.where(angle_sum > 0, angle_sum, 1.0)
        w310_part = np.where(
            angle_sum > 0,
            (2.0 * np.pi * (angle / safe_angle_sum) - angle) / 3.0,
            0.0,
        )
        result_vals += w310_part[:, None] * pos

    L = len(unique_labels)
    vec_sums = np.empty((L, 3), dtype=np.float64)
    for d in range(3):
        vec_sums[:, d] = np.bincount(inv, weights=result_vals[:, d], minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_vector()
        r.result = vec_sums[idx].copy()
        results[int(lab)] = r
    return results


# ============================================================================
# Matrix functionals
# ============================================================================

# Symmetric matrix index pairs: (0,0), (1,0), (1,1), (2,0), (2,1), (2,2)
_SYM_PAIRS = [(i, j) for i in range(3) for j in range(i + 1)]


def calculate_w020(surface, w000=None, w010=None, ref_vecs=None):
    """Second moment (inertia) tensor."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)

    # Compute ref_vecs per label in sorted label order
    if ref_vecs is not None:
        ref_arr = _build_ref_arr(unique_labels, ref_vecs)
    else:
        ref_arr = np.zeros((L, 3), dtype=np.float64)
        for idx, lab in enumerate(unique_labels):
            lab_int = int(lab)
            if w000 and len(w000) > 0 and lab_int in w000:
                ref_arr[idx] = get_ref_vec(lab_int, w000, w010, denominator_name='w000')

    ref_per_face = ref_arr[inv]  # (F, 3)
    c1 = surface._verts[surface._faces[:, 0]] - ref_per_face  # (F, 3)
    c2 = surface._verts[surface._faces[:, 1]] - ref_per_face
    c3 = surface._verts[surface._faces[:, 2]] - ref_per_face
    n = surface._normals
    two_area = 2.0 * surface._areas

    # Ixx: x=0, z=2
    Ixx = (3 * c2[:, 0]**2 * c2[:, 2] + 2 * c2[:, 0] * c2[:, 2] * c3[:, 0]
           + c2[:, 2] * c3[:, 0]**2
           + c1[:, 2] * (c2[:, 0]**2 + c2[:, 0] * c3[:, 0] + c3[:, 0]**2)
           + c2[:, 0]**2 * c3[:, 2] + 2 * c2[:, 0] * c3[:, 0] * c3[:, 2]
           + 3 * c3[:, 0]**2 * c3[:, 2]
           + c1[:, 0]**2 * (3 * c1[:, 2] + c2[:, 2] + c3[:, 2])
           + c1[:, 0] * (2 * c1[:, 2] * (c2[:, 0] + c3[:, 0])
                          + c2[:, 0] * (2 * c2[:, 2] + c3[:, 2])
                          + c3[:, 0] * (c2[:, 2] + 2 * c3[:, 2]))) / 60.0

    # Iyy: y=1, z=2
    Iyy = (3 * c2[:, 1]**2 * c2[:, 2] + 2 * c2[:, 1] * c2[:, 2] * c3[:, 1]
           + c2[:, 2] * c3[:, 1]**2
           + c1[:, 2] * (c2[:, 1]**2 + c2[:, 1] * c3[:, 1] + c3[:, 1]**2)
           + c2[:, 1]**2 * c3[:, 2] + 2 * c2[:, 1] * c3[:, 1] * c3[:, 2]
           + 3 * c3[:, 1]**2 * c3[:, 2]
           + c1[:, 1]**2 * (3 * c1[:, 2] + c2[:, 2] + c3[:, 2])
           + c1[:, 1] * (2 * c1[:, 2] * (c2[:, 1] + c3[:, 1])
                          + c2[:, 1] * (2 * c2[:, 2] + c3[:, 2])
                          + c3[:, 1] * (c2[:, 2] + 2 * c3[:, 2]))) / 60.0

    # Izz
    Izz = (3 * c2[:, 1] * c2[:, 2]**2 + c2[:, 2]**2 * c3[:, 1]
           + c1[:, 2]**2 * (c2[:, 1] + c3[:, 1])
           + 2 * c2[:, 1] * c2[:, 2] * c3[:, 2] + 2 * c2[:, 2] * c3[:, 1] * c3[:, 2]
           + c2[:, 1] * c3[:, 2]**2 + 3 * c3[:, 1] * c3[:, 2]**2
           + c1[:, 1] * (3 * c1[:, 2]**2 + c2[:, 2]**2 + c2[:, 2] * c3[:, 2]
                          + c3[:, 2]**2 + 2 * c1[:, 2] * (c2[:, 2] + c3[:, 2]))
           + c1[:, 2] * (c2[:, 1] * (2 * c2[:, 2] + c3[:, 2])
                          + c3[:, 1] * (c2[:, 2] + 2 * c3[:, 2]))) / 60.0

    # Ixy
    Ixy = (2 * c1[:, 2] * c2[:, 0] * c2[:, 1] + 6 * c2[:, 0] * c2[:, 1] * c2[:, 2]
           + c1[:, 2] * c2[:, 1] * c3[:, 0] + 2 * c2[:, 1] * c2[:, 2] * c3[:, 0]
           + c1[:, 2] * c2[:, 0] * c3[:, 1] + 2 * c2[:, 0] * c2[:, 2] * c3[:, 1]
           + 2 * c1[:, 2] * c3[:, 0] * c3[:, 1] + 2 * c2[:, 2] * c3[:, 0] * c3[:, 1]
           + 2 * c2[:, 0] * c2[:, 1] * c3[:, 2] + 2 * c2[:, 1] * c3[:, 0] * c3[:, 2]
           + 2 * c2[:, 0] * c3[:, 1] * c3[:, 2] + 6 * c3[:, 0] * c3[:, 1] * c3[:, 2]
           + c1[:, 0] * (2 * c2[:, 1] * c2[:, 2] + c2[:, 2] * c3[:, 1]
                          + 2 * c1[:, 2] * (c2[:, 1] + c3[:, 1])
                          + c2[:, 1] * c3[:, 2] + 2 * c3[:, 1] * c3[:, 2]
                          + 2 * c1[:, 1] * (3 * c1[:, 2] + c2[:, 2] + c3[:, 2]))
           + c1[:, 1] * (2 * c1[:, 2] * (c2[:, 0] + c3[:, 0])
                          + c2[:, 0] * (2 * c2[:, 2] + c3[:, 2])
                          + c3[:, 0] * (c2[:, 2] + 2 * c3[:, 2]))) / 120.0

    s00 = np.bincount(inv, weights=Ixx * two_area * n[:, 2], minlength=L)
    s11 = np.bincount(inv, weights=Iyy * two_area * n[:, 2], minlength=L)
    s22 = np.bincount(inv, weights=Izz * two_area * n[:, 1], minlength=L)
    s01 = np.bincount(inv, weights=Ixy * two_area * n[:, 2], minlength=L)
    s02 = np.bincount(inv, weights=Ixy * two_area * n[:, 1], minlength=L)
    s12 = np.bincount(inv, weights=Ixy * two_area * n[:, 0], minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_matrix()
        r.result[0, 0] = float(s00[idx])
        r.result[1, 1] = float(s11[idx])
        r.result[2, 2] = float(s22[idx])
        r.result[0, 1] = float(s01[idx])
        r.result[0, 2] = float(s02[idx])
        r.result[1, 2] = float(s12[idx])
        results[int(lab)] = r

    return results


def calculate_w120(surface, w100=None, w110=None, ref_vecs=None):
    """Surface-weighted tensor product."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)

    if ref_vecs is not None:
        ref_arr = _build_ref_arr(unique_labels, ref_vecs)
    else:
        ref_arr = np.zeros((L, 3), dtype=np.float64)
        for idx, lab in enumerate(unique_labels):
            lab_int = int(lab)
            if w100 and len(w100) > 0 and lab_int in w100:
                ref_arr[idx] = get_ref_vec(lab_int, w100, w110, denominator_name='w100')

    ref_per_face = ref_arr[inv]
    c1 = surface._verts[surface._faces[:, 0]] - ref_per_face
    c2 = surface._verts[surface._faces[:, 1]] - ref_per_face
    c3 = surface._verts[surface._faces[:, 2]] - ref_per_face
    area = surface._areas

    sums = np.empty((len(_SYM_PAIRS), L), dtype=np.float64)
    for p_idx, (i, j) in enumerate(_SYM_PAIRS):
        part_1 = c1[:, i] * c1[:, j] + c2[:, i] * c2[:, j] + c3[:, i] * c3[:, j]
        part_2 = c1[:, i] * c2[:, j] + c2[:, i] * c3[:, j] + c3[:, i] * c1[:, j]
        part_3 = c1[:, j] * c2[:, i] + c2[:, j] * c3[:, i] + c3[:, j] * c1[:, i]
        val = (1.0 / 18.0) * (part_1 + part_2 / 2.0 + part_3 / 2.0) * area
        sums[p_idx] = np.bincount(inv, weights=val, minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_matrix()
        for p_idx, (i, j) in enumerate(_SYM_PAIRS):
            r.result[i, j] = float(sums[p_idx, idx])
        results[int(lab)] = r
    return results


def calculate_w220(surface, w200=None, w210=None, ref_vecs=None):
    """Curvature-weighted tensor product via dihedral angles."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)

    if ref_vecs is not None:
        ref_arr = _build_ref_arr(unique_labels, ref_vecs)
    else:
        ref_arr = np.zeros((L, 3), dtype=np.float64)
        for idx, lab in enumerate(unique_labels):
            lab_int = int(lab)
            if w200 and len(w200) > 0 and lab_int in w200:
                ref_arr[idx] = get_ref_vec(lab_int, w200, w210, denominator_name='w200')

    ref_per_face = ref_arr[inv]
    sums = np.zeros((len(_SYM_PAIRS), L), dtype=np.float64)

    for j in range(3):
        j1 = (j + 1) % 3
        alpha = surface._dihedral_angles[:, j]
        e_len = surface._edge_lengths[:, j]
        e_c1 = surface._verts[surface._faces[:, j]] - ref_per_face
        e_c2 = surface._verts[surface._faces[:, j1]] - ref_per_face
        coeff = alpha * e_len / 36.0  # 1/(18*2) = 1/36

        for p_idx, (i_idx, j_idx) in enumerate(_SYM_PAIRS):
            val = coeff * (
                e_c1[:, i_idx] * e_c1[:, j_idx]
                + 0.5 * (e_c1[:, i_idx] * e_c2[:, j_idx] + e_c1[:, j_idx] * e_c2[:, i_idx])
                + e_c2[:, i_idx] * e_c2[:, j_idx]
            )
            sums[p_idx] += np.bincount(inv, weights=val, minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_matrix()
        for p_idx, (i_idx, j_idx) in enumerate(_SYM_PAIRS):
            r.result[i_idx, j_idx] = float(sums[p_idx, idx])
        results[int(lab)] = r
    return results


def calculate_w320(surface, w300=None, w310=None, ref_vecs=None):
    """Gaussian curvature-weighted tensor product via angle deficit."""
    if len(surface._faces) == 0:
        return {}
    if np.any(surface._vertex_angle_sums <= 0):
        warnings.warn(
            "Mesh contains vertices with zero or negative angle sum (isolated or "
            "degenerate triangles); their contribution is set to zero.",
            stacklevel=2,
        )

    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)

    if ref_vecs is not None:
        ref_arr = _build_ref_arr(unique_labels, ref_vecs)
    else:
        ref_arr = np.zeros((L, 3), dtype=np.float64)
        for idx, lab in enumerate(unique_labels):
            lab_int = int(lab)
            if w300 and len(w300) > 0 and lab_int in w300:
                ref_arr[idx] = get_ref_vec(lab_int, w300, w310, denominator_name='w300')

    ref_per_face = ref_arr[inv]
    sums = np.zeros((len(_SYM_PAIRS), L), dtype=np.float64)

    for j in range(3):
        vert_idx = surface._faces[:, j]
        angle = surface._vertex_angles[:, j]
        angle_sum = surface._vertex_angle_sums[vert_idx]
        safe_angle_sum = np.where(angle_sum > 0, angle_sum, 1.0)
        angle_part = np.where(
            angle_sum > 0,
            (2.0 * np.pi * (angle / safe_angle_sum) - angle) / 3.0,
            0.0,
        )
        c = surface._verts[vert_idx] - ref_per_face

        for p_idx, (i_idx, j_idx) in enumerate(_SYM_PAIRS):
            val = angle_part * c[:, i_idx] * c[:, j_idx]
            sums[p_idx] += np.bincount(inv, weights=val, minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_matrix()
        for p_idx, (i_idx, j_idx) in enumerate(_SYM_PAIRS):
            r.result[i_idx, j_idx] = float(sums[p_idx, idx])
        results[int(lab)] = r
    return results


def calculate_w102(surface):
    """Normal tensor: (1/3) * sum(area * n_i * n_j)."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)
    n = surface._normals   # (F, 3)
    wa = surface._areas / 3.0  # (F,)

    sums = np.empty((len(_SYM_PAIRS), L), dtype=np.float64)
    for p_idx, (i, j) in enumerate(_SYM_PAIRS):
        sums[p_idx] = np.bincount(inv, weights=wa * n[:, i] * n[:, j], minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_matrix()
        for p_idx, (i, j) in enumerate(_SYM_PAIRS):
            r.result[i, j] = float(sums[p_idx, idx])
        results[int(lab)] = r
    return results


def calculate_w202(surface):
    """Curvature-weighted normal tensor."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)
    sums = np.zeros((len(_SYM_PAIRS), L), dtype=np.float64)

    for j in range(3):
        j1 = (j + 1) % 3
        alpha = surface._dihedral_angles[:, j]
        nonzero = alpha != 0.0
        if not np.any(nonzero):
            continue
        idx = np.where(nonzero)[0]
        alpha_nz = alpha[idx]
        inv_nz = inv[idx]

        n1 = surface._normals[idx]
        nb_idx = surface._neighbours[idx, j]
        n2 = surface._normals[nb_idx]

        e_len = surface._edge_lengths[idx, j]
        e_c1 = surface._verts[surface._faces[idx, j]]
        e_c2 = surface._verts[surface._faces[idx, j1]]

        # Edge direction
        e_vec_raw = e_c2 - e_c1
        safe_e_len = np.where(e_len > 0, e_len, 1.0)
        e_vec = e_vec_raw / safe_e_len[:, None]

        # Average normal direction (guard 180-degree folds where n2 ~ -n1)
        n_sum = n1 + n2
        n_sum_norm = np.linalg.norm(n_sum, axis=1)
        is_fold = n_sum_norm < 1e-12
        safe_n_sum_norm = np.where(~is_fold, n_sum_norm, 1.0)
        n_a = n_sum / safe_n_sum_norm[:, None]
        n_i = np.cross(e_vec, n_a)

        sin_alpha = np.sin(alpha_nz)
        coeff_a = e_len * (alpha_nz + sin_alpha) / 24.0
        coeff_i = e_len * (alpha_nz - sin_alpha) / 24.0
        coeff_fold = e_len * alpha_nz / 24.0

        for p_idx, (i_idx, j_idx) in enumerate(_SYM_PAIRS):
            delta_ij = 1.0 if i_idx == j_idx else 0.0
            std_val = (
                coeff_a * n_a[:, i_idx] * n_a[:, j_idx]
                + coeff_i * n_i[:, i_idx] * n_i[:, j_idx]
            )
            fold_val = coeff_fold * (delta_ij - e_vec[:, i_idx] * e_vec[:, j_idx])
            val = np.where(is_fold, fold_val, std_val)
            sums[p_idx] += np.bincount(inv_nz, weights=val, minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_matrix()
        for p_idx, (i_idx, j_idx) in enumerate(_SYM_PAIRS):
            r.result[i_idx, j_idx] = float(sums[p_idx, idx])
        results[int(lab)] = r
    return results


# ============================================================================
# Higher-rank tensor functionals
# ============================================================================

def calculate_w103(surface):
    """Rank-3 normal tensor: (1/3) * sum(area * n_i * n_j * n_k)."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)
    n = surface._normals
    wa = surface._areas / 3.0

    triples = [
        (i, j, k)
        for i in range(3)
        for j in range(i, 3)
        for k in range(j, 3)
    ]
    sums = {}
    for i, j, k in triples:
        val = wa * n[:, i] * n[:, j] * n[:, k]
        sums[(i, j, k)] = np.bincount(inv, weights=val, minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_rank3()
        for (i, j, k), arr in sums.items():
            v = float(arr[idx])
            for a, b, c in {
                (i, j, k), (i, k, j), (j, i, k),
                (j, k, i), (k, i, j), (k, j, i),
            }:
                r.result[a, b, c] = v
        results[int(lab)] = r
    return results


def calculate_w104(surface):
    """Rank-4 normal tensor via fourth tensorial power."""
    if len(surface._faces) == 0:
        return {}
    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)
    n = surface._normals
    wa = surface._areas / 3.0
    sqrt2 = np.sqrt(2.0)

    # Voigt vector: [xx, yy, zz, yz*sqrt2, xz*sqrt2, xy*sqrt2]
    t = np.empty((len(wa), 6), dtype=np.float64)
    t[:, 0] = n[:, 0] * n[:, 0]
    t[:, 1] = n[:, 1] * n[:, 1]
    t[:, 2] = n[:, 2] * n[:, 2]
    t[:, 3] = n[:, 1] * n[:, 2] * sqrt2
    t[:, 4] = n[:, 0] * n[:, 2] * sqrt2
    t[:, 5] = n[:, 0] * n[:, 1] * sqrt2

    pairs = [(i, j) for i in range(6) for j in range(i + 1)]
    sums = np.empty((len(pairs), L), dtype=np.float64)
    for p_idx, (i, j) in enumerate(pairs):
        sums[p_idx] = np.bincount(inv, weights=wa * t[:, i] * t[:, j], minlength=L)

    results = {}
    for idx, lab in enumerate(unique_labels):
        r = _default_rank4()
        for p_idx, (i, j) in enumerate(pairs):
            r.result[i, j] = float(sums[p_idx, idx])
        results[int(lab)] = r
    return results
