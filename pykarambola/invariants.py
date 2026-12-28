# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
SO(3), O(3), SO(2), and O(2) invariant scalar construction from Minkowski tensors.

This module computes rotational invariants from arbitrary combinations of
rank 0, 1, and 2 tensors. The tensor set is not fixed — users may pass any
subset or custom tensors, and the invariant enumeration adapts dynamically.

The invariants are organized by polynomial degree:
- Degree 1: Scalars (rank-0 tensors and traces of rank-2 tensors)
- Degree 2: Dot products (vectors) and Frobenius inner products (matrices)
- Degree 3: Quadratic forms (qf_), triple traces (tr3_), and pseudo-scalars (det_, cpsc_)

Note: This module labels all l=1 irreps as '1e'. Unlike e3nn which distinguishes
'1e' (axial) from '1o' (polar), here the label indicates only the angular
momentum quantum number. Parity is handled via the symmetry='O3'/'SO3' parameter.

For symmetry='SO2'/'O2', components are decomposed by their charge m under rotation
about the z-axis: m=0 scalars, |m|=1 doublets, and |m|=2 doublets.

References
----------
Geiger & Smidt (2022) - e3nn: Euclidean Neural Networks
Schroeder-Turk et al. (2011) - Minkowski Tensors of Anisotropic Spatial Structure
"""

from __future__ import annotations

import warnings
from itertools import combinations, combinations_with_replacement
from typing import Iterable, Literal

import numpy as np


# Known linear dependencies: Tr(w102) = w100, Tr(w202) = w200 (so Tr/3 = w100/3, w200/3)
# Only applied when both tensors are present in the input.
_KNOWN_TRACE_DEPS = {
    'w102': 'w100',
    'w202': 'w200',
}

# Suffixes of derived eigensystem outputs from
# ``minkowski_tensors(..., compute_eigensystems=True)``. These are NOT spherical
# tensors: ``_eigvals`` is a sorted scalar triple (shape (3,), but not a geometric
# vector) and ``_eigvecs`` is an orthogonal matrix (shape (3,3), but not a
# symmetric rank-2 tensor). Inferring their rank from shape and feeding them into
# the invariant enumeration silently yields features that are NOT rotation
# invariant, so they are dropped on input. See issue #102 / PR #107.
_NON_TENSOR_SUFFIXES = ('_eigvals', '_eigvecs')

# Exact keys for spherical Minkowski summaries returned by
# ``minkowski_tensors(..., compute='all')`` or ``compute=[..., 'msm']``.
# These are pre-computed per-l rotation-invariant arrays, not Cartesian rank
# 0–2 tensors (with ``msm_max_l=2``, their shape (3,) would otherwise be
# misread as a rank-1 vector).
_NON_TENSOR_EXACT_KEYS: frozenset[str] = frozenset({'msm_ql', 'msm_wl'})

# Invariant key prefixes by polynomial degree.
# Degree-1 keys have no prefix (bare tensor names ± _z / _zz suffixes).
_DEGREE2_PREFIXES: frozenset[str] = frozenset([
    'dot_', 'frob_',          # SO3/O3
    'dot1_', 'wed1_',         # SO2/O2 |m|=1
    'dot2_', 'wed2_',         # SO2/O2 |m|=2
])
_DEGREE3_PREFIXES: frozenset[str] = frozenset([
    'qf_', 'tr3_', 'det_', 'cpsc_',   # SO3/O3
    'tp_re_', 'tp_im_',               # SO2/O2
])
_RESERVED_INVARIANT_PREFIXES: frozenset[str] = _DEGREE2_PREFIXES | _DEGREE3_PREFIXES


def _checked_set(
    result: dict[str, float],
    key: str,
    value: float,
    context: str,
) -> None:
    """Insert ``key -> value`` into ``result``, raising on duplicate keys."""
    if key in result:
        raise ValueError(
            f"{context} key collision: '{key}' would be written twice. "
            "Rename tensors to avoid ambiguous delimiter or suffix overlaps."
        )
    result[key] = value


def _checked_update(
    dest: dict[str, float],
    src: dict[str, float],
    context: str,
) -> None:
    """Update ``dest`` with ``src``, raising on any overlapping keys."""
    for key, value in src.items():
        _checked_set(dest, key, value, context)


def filter_by_degree(
    invs: dict[str, float],
    degree: int | Iterable[int],
) -> dict[str, float]:
    """Return only invariants of the given polynomial degree(s).

    Works for any symmetry group output from `compute_invariants`.
    Degree-1 keys are identified by exclusion: anything not matching a
    known degree-2 or degree-3 prefix is considered degree-1. Custom
    degree-1 tensor names must therefore not start with any reserved prefix
    (``dot_``, ``frob_``, ``dot1_``, ``wed1_``, ``dot2_``, ``wed2_``,
    ``qf_``, ``tr3_``, ``det_``, ``cpsc_``, ``tp_re_``, ``tp_im_``).

    Parameters
    ----------
    invs : dict[str, float]
        Output of `compute_invariants`.
    degree : int or iterable of int
        Degree(s) to select. Each value must be 1, 2, or 3.
        E.g. ``degree=2``, ``degree=(1, 2)``, or ``degree=[1, 2]``.

    Returns
    -------
    dict[str, float]
        Subset of *invs* containing only invariants of the requested degree(s).
    """
    if isinstance(degree, (bool, np.bool_)):
        raise ValueError(f"degree values must be 1, 2, or 3; got [{degree!r}]")
    if isinstance(degree, (int, np.integer)):
        degrees = {int(degree)}
    elif isinstance(degree, Iterable) and not isinstance(degree, (str, bytes)):
        raw_degrees = list(degree)
        bad_types = [
            d for d in raw_degrees
            if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer))
        ]
        if bad_types:
            raise ValueError(f"degree values must be 1, 2, or 3; got {bad_types}")
        degrees = {int(d) for d in raw_degrees}
    else:
        raise ValueError(f"degree values must be 1, 2, or 3; got [{degree!r}]")
    invalid = degrees - {1, 2, 3}
    if invalid:
        raise ValueError(f"degree values must be 1, 2, or 3; got {sorted(invalid)}")
    result = {}
    if 1 in degrees:
        result.update({k: v for k, v in invs.items()
                       if not any(k.startswith(p) for p in _RESERVED_INVARIANT_PREFIXES)})
    if 2 in degrees:
        result.update({k: v for k, v in invs.items()
                       if any(k.startswith(p) for p in _DEGREE2_PREFIXES)})
    if 3 in degrees:
        result.update({k: v for k, v in invs.items()
                       if any(k.startswith(p) for p in _DEGREE3_PREFIXES)})
    return result


def _drop_non_tensor_keys(
    tensors_dict: dict[str, np.ndarray | float],
    *,
    caller: str = "compute_invariants",
) -> dict[str, np.ndarray | float]:
    """Drop derived eigensystem and spherical summary keys that are not rank 0–2 tensors.

    ``minkowski_tensors`` returns eigenvalue/eigenvector keys by default
    (``compute_eigensystems=True``), and ``msm_ql``/``msm_wl`` when ``msm`` is
    requested. Their shapes ``(3,)`` and ``(3,3)`` would be misread as rank-1
    vectors or rank-2 tensors, producing non-invariant or bogus features. They
    are stripped here with a warning so the natural call pattern
    ``compute_invariants(minkowski_tensors(verts, faces))`` still yields correct
    invariants.
    """
    if any(not isinstance(name, str) for name in tensors_dict):
        raise TypeError(
            "tensors_dict keys must be strings (e.g. 'w000', 'w020'). "
            "If passing multi-label output from minkowski_tensors(..., labels=...), "
            f"call {caller}() on each per-label dict individually."
        )
    dropped_eig = [name for name in tensors_dict if name.endswith(_NON_TENSOR_SUFFIXES)]
    dropped_msm = [name for name in tensors_dict if name in _NON_TENSOR_EXACT_KEYS]
    kept = {
        name: tensor
        for name, tensor in tensors_dict.items()
        if not name.endswith(_NON_TENSOR_SUFFIXES) and name not in _NON_TENSOR_EXACT_KEYS
    }
    if dropped_eig:
        warnings.warn(
            f"{caller}: ignoring non-tensor eigensystem keys "
            f"{sorted(dropped_eig)}. These are eigenvalue/eigenvector outputs, not "
            "spherical tensors, and would produce non-invariant features. Pass "
            "compute_eigensystems=False to minkowski_tensors to avoid this warning.",
            stacklevel=3,
        )
    if dropped_msm:
        warnings.warn(
            f"{caller}: ignoring spherical Minkowski summary keys "
            f"{sorted(dropped_msm)}. These are pre-computed per-l rotation-invariant "
            "arrays, not Cartesian rank 0–2 tensors (e.g. with msm_max_l=2 their "
            "shape (3,) would otherwise be misread as a rank-1 vector). Pass "
            "compute='standard' to minkowski_tensors to avoid this warning.",
            stacklevel=3,
        )
    return kept


def _infer_rank(tensor, name: str | None = None) -> int:
    """Infer tensor rank from its shape.

    Parameters
    ----------
    tensor : scalar, array-like
        A real numeric rank-0 (scalar), rank-1 (3-vector), or rank-2 (3x3 matrix) tensor.
    name : str or None, optional
        Tensor key name used to enrich error messages.

    Returns
    -------
    int
        The tensor rank: 0, 1, or 2.

    Raises
    ------
    ValueError
        If the tensor dtype or shape is not supported.
    """
    if isinstance(tensor, bool):
        raise ValueError(
            "Unsupported tensor type: bool. Expected real numeric scalar, (3,), or (3,3) array."
        )
    if isinstance(tensor, (int, float, np.integer, np.floating)):
        return 0
    arr = np.asarray(tensor)
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(
            f"Unsupported tensor dtype: {arr.dtype}. "
            "Expected real numeric scalar, (3,), or (3,3) array."
        )
    if arr.ndim == 0:
        return 0
    if arr.shape == (3,):
        return 1
    if arr.shape == (3, 3):
        return 2
    if name is None:
        raise ValueError(f"Unsupported tensor shape: {arr.shape}. Expected scalar, (3,), or (3,3).")
    raise ValueError(
        f"Unsupported tensor shape for '{name}': {arr.shape}. "
        "Expected scalar, (3,), or (3,3) (ranks 0–2 only; pass compute='standard' to minkowski_tensors)."
    )


def _trace_rank2(M: np.ndarray) -> float:
    """Compute the 0e (scalar) component of a rank-2 tensor: Tr(M) / 3."""
    return float(np.trace(M) / 3.0)


def _traceless_rank2(M: np.ndarray) -> np.ndarray:
    """Compute the 2e (traceless symmetric) component of a rank-2 tensor.

    The input is first symmetrized, then the traceless part is extracted.
    """
    M_sym = (M + M.T) / 2.0
    trace_over_3 = np.trace(M_sym) / 3.0
    return M_sym - trace_over_3 * np.eye(3)


def _decompose_all_clean(
    tensors_dict: dict[str, np.ndarray | float],
) -> dict[tuple[str, str], np.ndarray | float]:
    """Decompose a pre-filtered dict of tensors into SO(3) irreps."""
    result = {}
    for name, tensor in tensors_dict.items():
        rank = _infer_rank(tensor, name=name)
        if rank == 0:
            val = float(tensor) if isinstance(tensor, (int, float)) else float(np.asarray(tensor))
            result[(name, '0e')] = val
        elif rank == 1:
            result[(name, '1e')] = np.asarray(tensor, dtype=float)
        elif rank == 2:
            M = np.asarray(tensor, dtype=float)
            result[(name, '0e')] = _trace_rank2(M)
            result[(name, '2e')] = _traceless_rank2(M)
    return result


def decompose_all(tensors_dict: dict[str, np.ndarray | float]) -> dict[tuple[str, str], np.ndarray | float]:
    """Decompose tensors into irreducible representations (irreps).

    For each input tensor, decomposes into SO(3) irreps labeled by angular
    momentum quantum number and parity:
    - Rank 0 (scalar): '0e' (even parity scalar)
    - Rank 1 (vector): '1e' (polar vector, l=1 irrep)
    - Rank 2 (matrix): '0e' (trace/3) + '2e' (traceless symmetric part)

    Derived eigensystem keys (``*_eigvals``, ``*_eigvecs``) and spherical
    Minkowski summary keys (``msm_ql``, ``msm_wl``) from ``minkowski_tensors``
    are dropped with a warning, since they are not Cartesian rank 0–2 tensors.
    Rank-2 ``(3, 3)`` inputs are symmetrized via ``(M + M.T) / 2`` before
    decomposition, silently discarding any antisymmetric part (standard rank-2
    Minkowski tensors are already symmetric).

    Parameters
    ----------
    tensors_dict : dict
        Mapping from tensor name to tensor value. Ranks are inferred from shape.

    Returns
    -------
    dict[tuple[str, str], np.ndarray | float]
        Mapping from (tensor_name, irrep_label) to the irrep component.
        For rank-2 tensors, both '0e' (scalar trace) and '2e' (traceless matrix)
        are returned.

    Examples
    --------
    >>> decomposed = decompose_all({'w000': 1.0, 'w010': np.array([1, 0, 0]), 'w020': np.eye(3)})
    >>> decomposed[('w000', '0e')]
    1.0
    >>> decomposed[('w010', '1e')]
    array([1., 0., 0.])
    >>> decomposed[('w020', '0e')]  # trace/3
    1.0
    >>> decomposed[('w020', '2e')]  # traceless part
    array([[0., 0., 0.],
           [0., 0., 0.],
           [0., 0., 0.]])
    """
    tensors_dict = _drop_non_tensor_keys(tensors_dict, caller="decompose_all")
    return _decompose_all_clean(tensors_dict)


def _collect_by_irrep(decomposed: dict[tuple[str, str], np.ndarray | float], irrep: str) -> list[tuple[str, np.ndarray | float]]:
    """Collect all components matching a given irrep label, sorted by tensor name."""
    items = [(name, val) for (name, irrep_label), val in decomposed.items() if irrep_label == irrep]
    return sorted(items, key=lambda x: x[0])


def _degree1_scalars(
    decomposed: dict[tuple[str, str], np.ndarray | float],
    deduplicate: bool = True,
) -> dict[str, float]:
    """Collect degree-1 invariants (all 0e scalars).

    Parameters
    ----------
    decomposed : dict
        Output from decompose_all().
    deduplicate : bool
        If True, remove scalars that are linearly dependent on others
        (e.g., Tr(w102)/3 = w100/3 when w100 is also present).

    Returns
    -------
    dict[str, float]
        Mapping from invariant label to scalar value.
    """
    scalars = _collect_by_irrep(decomposed, '0e')
    result = {}

    # Match _so2_degree1_scalars: only skip a rank-2 trace when its base
    # tensor is actually present as a rank-0 scalar (not a rank-2 matrix).
    rank0_names = {name for name, _ in scalars if (name, '2e') not in decomposed}

    for name, val in scalars:
        if (
            deduplicate
            and name in _KNOWN_TRACE_DEPS
            and (name, '2e') in decomposed
            and _KNOWN_TRACE_DEPS[name] in rank0_names
        ):
            # Skip this trace — it's linearly dependent on the rank-0 base scalar
            continue
        result[name] = float(val)

    return result


def _vector_dot_products(decomposed: dict[tuple[str, str], np.ndarray | float]) -> dict[str, float]:
    """Compute degree-2 invariants: dot products of all 1e vectors.

    Returns C(n,2) + n = n(n+1)/2 invariants for n vectors.
    """
    vectors = _collect_by_irrep(decomposed, '1e')
    result = {}
    for i, (name_i, vi) in enumerate(vectors):
        for name_j, vj in vectors[i:]:
            label = f"dot_{name_i}_{name_j}"
            _checked_set(result, label, float(np.dot(vi, vj)), "Vector dot product")
    return result


def _frobenius_inner_products(decomposed: dict[tuple[str, str], np.ndarray | float]) -> dict[str, float]:
    """Compute degree-2 invariants: Frobenius inner products of all 2e matrices.

    Returns C(m,2) + m = m(m+1)/2 invariants for m traceless matrices.
    """
    matrices = _collect_by_irrep(decomposed, '2e')
    result = {}
    for i, (name_i, Ti) in enumerate(matrices):
        for name_j, Tj in matrices[i:]:
            label = f"frob_{name_i}_{name_j}"
            _checked_set(result, label, float(np.einsum('ij,ij->', Ti, Tj)), "Frobenius product")
    return result


def _quadratic_forms(decomposed: dict[tuple[str, str], np.ndarray | float]) -> dict[str, float]:
    """Compute degree-3 O(3) invariants: v_i^T T_k v_j for all matrices and vector pairs.

    For symmetric matrices, v_i^T T v_j = v_j^T T v_i, so we only compute i <= j.
    """
    vectors = _collect_by_irrep(decomposed, '1e')
    matrices = _collect_by_irrep(decomposed, '2e')
    result = {}
    for name_T, T in matrices:
        for i, (name_i, vi) in enumerate(vectors):
            for name_j, vj in vectors[i:]:
                label = f"qf_{name_i}_{name_T}_{name_j}"
                _checked_set(result, label, float(np.einsum('i,ij,j->', vi, T, vj)), "Quadratic form")
    return result


def _triple_traces(decomposed: dict[tuple[str, str], np.ndarray | float]) -> dict[str, float]:
    """Compute degree-3 O(3) invariants: Tr(T_i T_j T_k) for all matrix multisets.

    Uses combinations_with_replacement to enumerate multisets {i, j, k}.
    """
    matrices = _collect_by_irrep(decomposed, '2e')
    if len(matrices) == 0:
        return {}

    result = {}
    names = [name for name, _ in matrices]
    mat_dict = {name: M for name, M in matrices}

    for combo in combinations_with_replacement(range(len(matrices)), 3):
        name_i, name_j, name_k = names[combo[0]], names[combo[1]], names[combo[2]]
        Ti, Tj, Tk = mat_dict[name_i], mat_dict[name_j], mat_dict[name_k]
        label = f"tr3_{name_i}_{name_j}_{name_k}"
        _checked_set(result, label, float(np.einsum('ij,jk,ki->', Ti, Tj, Tk)), "Triple trace")
    return result


def _triple_vector_dets(decomposed: dict[tuple[str, str], np.ndarray | float]) -> dict[str, float]:
    """Compute degree-3 SO(3)-only pseudo-scalars: det([v_i, v_j, v_k]) for i < j < k.

    These flip sign under reflections (improper rotations).
    """
    vectors = _collect_by_irrep(decomposed, '1e')
    if len(vectors) < 3:
        return {}

    result = {}
    for (name_i, vi), (name_j, vj), (name_k, vk) in combinations(vectors, 3):
        label = f"det_{name_i}_{name_j}_{name_k}"
        mat = np.column_stack([vi, vj, vk])
        _checked_set(result, label, float(np.linalg.det(mat)), "Triple determinant")
    return result


def _commutator_pseudoscalars(decomposed: dict[tuple[str, str], np.ndarray | float]) -> dict[str, float]:
    """Compute degree-3 SO(3)-only pseudo-scalars from matrix commutators.

    For matrices T_a, T_b (a < b) and vector v_k:
    Extracts the axial vector from [T_a, T_b] and dots with v_k.

    The axial vector of an antisymmetric matrix A is:
    a = (A_{12}, A_{20}, A_{01}) such that A_{ij} = epsilon_{ijk} a_k
    """
    vectors = _collect_by_irrep(decomposed, '1e')
    matrices = _collect_by_irrep(decomposed, '2e')

    if len(matrices) < 2 or len(vectors) == 0:
        return {}

    result = {}
    for (name_a, Ta), (name_b, Tb) in combinations(matrices, 2):
        # Commutator [Ta, Tb] = Ta @ Tb - Tb @ Ta (antisymmetric)
        comm = Ta @ Tb - Tb @ Ta
        # Extract axial vector: (C_{12}, C_{20}, C_{01})
        # For antisymmetric matrix: C[i,j] = -C[j,i], so axial = (C[1,2], C[2,0], C[0,1])
        axial = np.array([comm[1, 2], comm[2, 0], comm[0, 1]])

        for name_k, vk in vectors:
            label = f"cpsc_{name_a}_{name_b}_{name_k}"
            _checked_set(result, label, float(np.dot(axial, vk)), "Commutator pseudo-scalar")

    return result


def _decompose_so2(tensors_dict: dict[str, np.ndarray | float]) -> dict[tuple[str, str], object]:
    """Decompose tensors into SO(2) components (charges under z-rotation).

    Returns entries keyed by (name, label) where label is one of:
    - 'sc'  : rank-0 scalar value (float)
    - 'z'   : v_z component of rank-1 vector (float)
    - 'xy'  : [v_x, v_y] doublet from rank-1 vector, |m|=1 (ndarray shape (2,))
    - 'tr'  : Tr(M)/3 isotropic scalar from rank-2 matrix (float)
    - 'tzz' : T_zz = M_zz - Tr(M)/3 traceless m=0 component (float)
    - 'xz'  : [M_xz, M_yz] doublet, |m|=1 (ndarray shape (2,))
    - 'm2'  : [M_xx - M_yy, 2*M_xy] doublet, |m|=2 (ndarray shape (2,))
    """
    result = {}
    for name, tensor in tensors_dict.items():
        rank = _infer_rank(tensor, name=name)
        if rank == 0:
            val = float(tensor) if isinstance(tensor, (int, float)) else float(np.asarray(tensor))
            result[(name, 'sc')] = val
        elif rank == 1:
            v = np.asarray(tensor, dtype=float)
            result[(name, 'z')] = float(v[2])
            result[(name, 'xy')] = np.array([v[0], v[1]])
        elif rank == 2:
            M = np.asarray(tensor, dtype=float)
            M_sym = (M + M.T) / 2.0
            tr_over3 = np.trace(M_sym) / 3.0
            result[(name, 'tr')] = float(tr_over3)
            result[(name, 'tzz')] = float(M_sym[2, 2] - tr_over3)
            result[(name, 'xz')] = np.array([M_sym[0, 2], M_sym[1, 2]])
            result[(name, 'm2')] = np.array([M_sym[0, 0] - M_sym[1, 1], 2.0 * M_sym[0, 1]])
    return result


def _so2_degree1_scalars(
    so2_dec: dict[tuple[str, str], object],
    deduplicate: bool = True,
) -> dict[str, float]:
    """Collect degree-1 SO(2) invariants: m=0 scalars.

    For rank-0: output key = name, value = S.
    For rank-1: output key = {name}_z, value = v_z.
    For rank-2: output key = name (dedup-able), value = Tr(M)/3;
                output key = {name}_zz, value = M_zz (always kept).
    """
    result = {}

    sc_names = sorted({name for (name, lbl) in so2_dec if lbl == 'sc'})
    z_names = sorted({name for (name, lbl) in so2_dec if lbl == 'z'})
    tr_names = sorted({name for (name, lbl) in so2_dec if lbl == 'tr'})

    def _set(key, val):
        if key in result:
            raise ValueError(
                f"SO(2) degree-1 key collision: '{key}' would be written twice. "
                "Rename tensors so that no tensor name collides with another tensor's "
                "'_z' or '_zz' suffix."
            )
        result[key] = val

    # rank-0 scalars
    for name in sc_names:
        _set(name, float(so2_dec[(name, 'sc')]))

    # rank-1 v_z
    for name in z_names:
        _set(f"{name}_z", float(so2_dec[(name, 'z')]))

    # rank-2: trace (dedup-able) + M_zz (always kept)
    for name in tr_names:
        tr_val = float(so2_dec[(name, 'tr')])
        tzz_val = float(so2_dec[(name, 'tzz')])

        # Skip trace key if linearly dependent on a present rank-0 scalar
        skip_trace = (
            deduplicate
            and name in _KNOWN_TRACE_DEPS
            and _KNOWN_TRACE_DEPS[name] in sc_names
        )
        if not skip_trace:
            _set(name, tr_val)

        # M_zz = tr + tzz; always included regardless of dedup
        _set(f"{name}_zz", tr_val + tzz_val)

    return result


def _so2_collect_doublets(
    so2_dec: dict[tuple[str, str], object],
    label: str,
) -> list[tuple[str, np.ndarray]]:
    """Collect all doublets of a given SO(2) label, sorted by compound label.

    Returns list of (compound_label, array) where compound_label = f"{name}_{label}".
    """
    items = [
        (f"{name}_{label}", val)
        for (name, lbl), val in so2_dec.items()
        if lbl == label
    ]
    return sorted(items, key=lambda x: x[0])


def _so2_doublet_inner_products(
    so2_dec: dict[tuple[str, str], object],
    *,
    include_pseudoscalars: bool = True,
) -> dict[str, float]:
    """Compute degree-2 SO(2)/O(2) invariants: bilinears of same-charge doublets.

    For two same-charge doublets a, b read as complex numbers, both the real and
    imaginary parts of ``conj(a) · b`` are SO(2) invariant:
    - real part  = a·b               (dot product, symmetric in a, b; O(2)-even)
    - imag part  = a_x b_y - a_y b_x (2D wedge, antisymmetric; zero on the diagonal;
                                      O(2)-odd pseudo-scalar under xy-plane reflection)

    The wedge vanishes for a == b, so only i < j pairs are emitted for it.
    When ``include_pseudoscalars=False`` (O(2)), wedge terms are omitted.

    dot1_{ci}_{cj}: dot product of two |m|=1 doublets (from rank-1 _xy and rank-2 _xz)
    wed1_{ci}_{cj}: wedge of two distinct |m|=1 doublets (SO(2) only)
    dot2_{ci}_{cj}: dot product of two |m|=2 doublets (from rank-2 _m2)
    wed2_{ci}_{cj}: wedge of two distinct |m|=2 doublets (SO(2) only)
    """
    result = {}

    def _emit(doublets, dot_prefix, wedge_prefix):
        for i, (ci, di) in enumerate(doublets):
            for cj, dj in doublets[i:]:
                _checked_set(
                    result,
                    f"{dot_prefix}_{ci}_{cj}",
                    float(np.dot(di, dj)),
                    "SO(2)/O(2) doublet dot product",
                )
        if include_pseudoscalars:
            for i, (ci, di) in enumerate(doublets):
                for cj, dj in doublets[i + 1:]:
                    _checked_set(
                        result,
                        f"{wedge_prefix}_{ci}_{cj}",
                        float(di[0] * dj[1] - di[1] * dj[0]),
                        "SO(2) doublet wedge product",
                    )

    # |m|=1 doublets: both 'xy' (rank-1) and 'xz' (rank-2)
    m1_doublets = sorted(
        _so2_collect_doublets(so2_dec, 'xy') + _so2_collect_doublets(so2_dec, 'xz'),
        key=lambda x: x[0],
    )
    _emit(m1_doublets, 'dot1', 'wed1')

    # |m|=2 doublets: 'm2' from rank-2
    m2_doublets = _so2_collect_doublets(so2_dec, 'm2')
    _emit(m2_doublets, 'dot2', 'wed2')

    return result


def _so2_triple_products(
    so2_dec: dict[tuple[str, str], object],
    *,
    include_pseudoscalars: bool = True,
) -> dict[str, float]:
    """Compute degree-3 SO(2)/O(2) invariants: triple couplings of |m|=1, |m|=1, |m|=2.

    For doublets a (|m|=1), b (|m|=1) with ca <= cb, and c (|m|=2):
        Re = (ax*bx - ay*by)*cx + (ax*by + ay*bx)*cy  = Re[conj(c) * (a*b)]  (O(2)-even)
        Im = (ax*by + ay*bx)*cx - (ax*bx - ay*by)*cy  = Im[conj(c) * (a*b)]  (O(2)-odd)

    where a*b denotes complex multiplication: a = ax+i*ay, b = bx+i*by, c = cx+i*cy.
    When ``include_pseudoscalars=False`` (O(2)), ``tp_im_`` terms are omitted.

    These are genuinely new invariants not expressible as products of lower-degree terms.
    """
    m1_doublets = sorted(
        _so2_collect_doublets(so2_dec, 'xy') + _so2_collect_doublets(so2_dec, 'xz'),
        key=lambda x: x[0],
    )
    m2_doublets = _so2_collect_doublets(so2_dec, 'm2')

    if not m1_doublets or not m2_doublets:
        return {}

    result = {}
    for i, (ca, a) in enumerate(m1_doublets):
        for cb, b in m1_doublets[i:]:
            # Complex product a*b: (ax+i*ay)*(bx+i*by)
            re_ab = a[0] * b[0] - a[1] * b[1]  # Re(a*b)
            im_ab = a[0] * b[1] + a[1] * b[0]  # Im(a*b)
            for cc, c in m2_doublets:
                re_val = re_ab * c[0] + im_ab * c[1]   # Re[conj(c) * (a*b)]
                _checked_set(
                    result,
                    f"tp_re_{ca}_{cb}_{cc}",
                    float(re_val),
                    "SO(2)/O(2) triple product",
                )
                if include_pseudoscalars:
                    im_val = im_ab * c[0] - re_ab * c[1]   # Im[conj(c) * (a*b)]
                    _checked_set(
                        result,
                        f"tp_im_{ca}_{cb}_{cc}",
                        float(im_val),
                        "SO(2) triple product",
                    )

    return result


def compute_invariants(
    tensors_dict: dict[str, np.ndarray | float],
    max_degree: int = 3,
    symmetry: Literal['O3', 'SO3', 'SO2', 'O2'] = 'SO3',
    deduplicate_scalars: bool = True,
) -> dict[str, float]:
    """Compute SO(3), O(3), SO(2), or O(2) invariants from arbitrary Minkowski tensors.

    This function enumerates polynomial invariants up to the specified degree
    by exhausting the standard contraction patterns for each symmetry group
    (see Notes). The tensor set is flexible — any combination of rank 0, 1,
    and 2 tensors can be provided.

    The output is intended as a generating set of features, not a proven
    minimal basis. Apart from the two trace identities removed when
    ``deduplicate_scalars=True`` (Tr(w102) = w100 so Tr(w102)/3 = w100/3;
    Tr(w202) = w200 so Tr(w202)/3 = w200/3), algebraic (polynomial)
    dependencies among higher-degree terms are not eliminated (while all
    degree 1–3 features for the 14 standard tensors are linearly independent
    as polynomials, algebraic relations among products of invariants exist),
    and completeness as a full integrity basis has not been formally verified.

    Parameters
    ----------
    tensors_dict : dict[str, np.ndarray | float]
        Mapping from tensor name to tensor value. Tensor ranks are inferred
        from their shapes:
        - scalar (int, float, 0-d array) -> rank 0
        - shape (3,) -> rank 1 (vector)
        - shape (3, 3) -> rank 2 (matrix)

    max_degree : int, default=3
        Maximum polynomial degree of invariants to compute (must be 1, 2, or 3):
        - 1: Only degree-1 (scalars and traces)
        - 2: Add degree-2 (dot products, Frobenius inner products)
        - 3: Add degree-3 (quadratic forms, triple traces, pseudo-scalars)

    symmetry : {'O3', 'SO3', 'SO2', 'O2'}, default='SO3'
        Symmetry group for invariants:
        - 'O3': Only true scalars (invariant under rotations AND reflections)
        - 'SO3': Include pseudo-scalars (flip sign under reflections)
        - 'SO2': Invariants under proper rotations about the z-axis only.
          Provides more invariants than SO(3) by treating z-components
          independently. Useful for objects near a wall or with a preferred axis.
        - 'O2': Invariants under rotations about the z-axis AND reflections
          across vertical planes containing the z-axis (xy-plane reflections,
          Schoenflies C_inf_v, preserving the oriented +z direction). Omits
          the 2D pseudo-scalars (wed1_, wed2_, tp_im_) that flip sign under
          xy-plane reflection, in direct parallel to O3 vs SO3.

    deduplicate_scalars : bool, default=True
        If True, remove degree-1 scalars that are linearly dependent on others.
        Specifically, Tr(w102)/3 (= w100/3) is removed when w100 is present, and
        Tr(w202)/3 (= w200/3) is removed when w200 is present.
        For symmetry='SO2'/'O2', this applies only to the trace key, never to the
        `{name}_zz` key.

    Returns
    -------
    dict[str, float]
        Mapping from invariant label to computed value. Labels are deterministic,
        grouped by polynomial degree and invariant family, with tensors ordered
        lexicographically within each contraction loop.

    Notes
    -----
    Expected ``minkowski_tensors`` preset: Pass ``compute='standard'`` (ranks
    0–2 only). Derived eigensystem keys (``{name}_eigvals`` of shape ``(3,)``
    and ``{name}_eigvecs`` of shape ``(3, 3)``) and spherical Minkowski summary
    keys (``msm_ql``, ``msm_wl``) are not Cartesian rank 0–2 tensors and are
    dropped on input with a warning, so passing the full
    ``minkowski_tensors(..., compute='standard')`` output is safe (use
    ``compute_eigensystems=False`` to silence the warning). Higher-rank tensors
    from ``compute='all'`` (``w103``, ``w104``) raise ``ValueError``. Derived
    scalar keys requested via a custom ``compute=[...]`` list (``*_beta``,
    ``*_trace``, ``*_trace_ratio``) are treated as rank-0 degree-1 scalars
    (note that ``*_trace`` duplicates the corresponding rank-2 trace feature).

    Rank-2 symmetrization: ``(3, 3)`` inputs are symmetrized via
    ``(M + M.T) / 2`` before decomposition, silently discarding any
    antisymmetric part (standard rank-2 Minkowski tensors are already
    symmetric).

    Reserved prefixes and naming collisions: Custom tensor names should not
    start with any reserved invariant prefix (``dot_``, ``frob_``, ``dot1_``,
    ``wed1_``, ``dot2_``, ``wed2_``, ``qf_``, ``tr3_``, ``det_``, ``cpsc_``,
    ``tp_re_``, ``tp_im_``), or `filter_by_degree` will misclassify their
    degree-1 keys. A warning is emitted when such names are detected, and any
    key collision across tensors or degrees raises ``ValueError``.

    Translation invariance and centroid choice: Many Minkowski tensors depend
    on the choice of origin/centroid. The invariants computed here will change
    if the mesh is translated, unless the tensors themselves are
    translation-invariant (``w000``, ``w100``, ``w200``, ``w300``, ``w102``,
    ``w202``). Do **not** pass tensors computed with
    ``minkowski_tensors(..., center='reference_centroid')``: that mode shifts
    each rank-2 tensor to a different per-tensor centroid while leaving rank-1
    tensors at the origin, producing tensors in inconsistent coordinate frames.
    Use ``center=None``, ``center='centroid_mesh'``, or an explicit ``(3,)``
    coordinate array instead.

    For symmetry='SO3'/'O3', invariant labels follow these patterns:
    - Degree 1: tensor name (e.g., 'w000', 'w020')
    - Degree 2: 'dot_{v1}_{v2}', 'frob_{T1}_{T2}'
    - Degree 3: 'qf_{v1}_{T}_{v2}', 'tr3_{T1}_{T2}_{T3}',
                'det_{v1}_{v2}_{v3}', 'cpsc_{T1}_{T2}_{v}'

    For symmetry='SO2'/'O2', invariant labels follow these patterns:
    - Degree 1: '{name}' (scalars/traces), '{name}_z' (v_z), '{name}_zz' (M_zz)
    - Degree 2: 'dot1_{ci}_{cj}'/'wed1_{ci}_{cj}' (|m|=1 dot/wedge),
                'dot2_{ci}_{cj}'/'wed2_{ci}_{cj}' (|m|=2 dot/wedge)
    - Degree 3: 'tp_re_{ca}_{cb}_{cc}', 'tp_im_{ca}_{cb}_{cc}'
    (For symmetry='O2', the 2D pseudo-scalars 'wed1_', 'wed2_', and 'tp_im_' are omitted.)

    Examples
    --------
    >>> import numpy as np
    >>> tensors = {
    ...     'w000': 1.0,
    ...     'w010': np.array([1, 0, 0]),
    ...     'w020': np.eye(3) * 0.5,
    ... }
    >>> inv = compute_invariants(tensors, max_degree=2)
    >>> 'w000' in inv
    True
    >>> 'dot_w010_w010' in inv
    True
    >>> inv_so2 = compute_invariants(tensors, symmetry='SO2', max_degree=1)
    >>> 'w010_z' in inv_so2
    True
    >>> 'w020_zz' in inv_so2
    True
    """
    _VALID_SYMMETRIES = {'O3', 'SO3', 'SO2', 'O2'}
    if symmetry not in _VALID_SYMMETRIES:
        raise ValueError(
            f"Invalid symmetry '{symmetry}'. Must be one of {sorted(_VALID_SYMMETRIES)}."
        )

    if (
        isinstance(max_degree, bool)
        or not isinstance(max_degree, (int, np.integer))
        or int(max_degree) not in (1, 2, 3)
    ):
        raise ValueError(f"max_degree must be 1, 2, or 3; got {max_degree!r}")
    max_degree = int(max_degree)

    if not tensors_dict:
        return {}

    # Drop derived eigensystem keys (eigvals/eigvecs) and spherical summary
    # keys (msm_ql/msm_wl) that are not Cartesian rank 0–2 tensors; otherwise
    # their (3,) / (3,3) shapes would be misread as a vector / rank-2 tensor
    # and silently produce non-invariant or bogus features.
    tensors_dict = _drop_non_tensor_keys(tensors_dict, caller="compute_invariants")
    if not tensors_dict:
        return {}

    conflicting = sorted(
        name for name in tensors_dict
        if any(name.startswith(p) for p in _RESERVED_INVARIANT_PREFIXES)
    )
    if conflicting:
        warnings.warn(
            f"compute_invariants: tensor name(s) {conflicting} start with a "
            "reserved invariant prefix; filter_by_degree() will misclassify "
            "their degree-1 keys.",
            stacklevel=2,
        )

    # SO(2) / O(2): independent decomposition and invariant pipeline
    if symmetry in ('SO2', 'O2'):
        include_ps = (symmetry == 'SO2')
        so2_dec = _decompose_so2(tensors_dict)
        result: dict[str, float] = {}
        _checked_update(result, _so2_degree1_scalars(so2_dec, deduplicate=deduplicate_scalars), f"{symmetry} invariant")
        if max_degree >= 2:
            _checked_update(
                result,
                _so2_doublet_inner_products(so2_dec, include_pseudoscalars=include_ps),
                f"{symmetry} invariant",
            )
        if max_degree >= 3:
            _checked_update(
                result,
                _so2_triple_products(so2_dec, include_pseudoscalars=include_ps),
                f"{symmetry} invariant",
            )
        return result

    # Decompose all tensors into SO(3) irreps
    decomposed = _decompose_all_clean(tensors_dict)

    result = {}

    # Degree 1: scalars
    _checked_update(result, _degree1_scalars(decomposed, deduplicate=deduplicate_scalars), f"{symmetry} invariant")

    if max_degree >= 2:
        # Degree 2: bilinear invariants
        _checked_update(result, _vector_dot_products(decomposed), f"{symmetry} invariant")
        _checked_update(result, _frobenius_inner_products(decomposed), f"{symmetry} invariant")

    if max_degree >= 3:
        # Degree 3 O(3) invariants (true scalars)
        _checked_update(result, _quadratic_forms(decomposed), f"{symmetry} invariant")
        _checked_update(result, _triple_traces(decomposed), f"{symmetry} invariant")

        # Degree 3 SO(3)-only pseudo-scalars
        if symmetry == 'SO3':
            _checked_update(result, _triple_vector_dets(decomposed), f"{symmetry} invariant")
            _checked_update(result, _commutator_pseudoscalars(decomposed), f"{symmetry} invariant")

    return result
