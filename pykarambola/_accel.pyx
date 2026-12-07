# cython: boundscheck=False, wraparound=False, cdivision=True
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
Cython accelerator for triangulation initialization.

Provides fast implementations of:
- build_neighbour_table: edge-hash triangle neighbour lookup
- build_vertex_triangles: vertex -> triangle CSR arrays
"""

import numpy as np
cimport numpy as cnp
from libc.stdlib cimport calloc, free
from libc.stdint cimport int8_t, int64_t, uint8_t, uint64_t

cnp.import_array()


def build_neighbour_table(
    cnp.int64_t[:, :] faces, Py_ssize_t F, cnp.int64_t neighbour_unassigned
):
    """Build triangle neighbour table via open-addressing edge hashing.

    Parameters
    ----------
    faces : (F, 3) int64 array
        Triangle vertex indices.
    F : int
        Number of triangles.
    neighbour_unassigned : int
        Sentinel value for unassigned neighbours.

    Returns
    -------
    neighbours : (F, 3) int64 ndarray
    """
    if F < 0:
        raise ValueError(f"F must be non-negative, got {F}")
    if faces.shape[0] < F or faces.shape[1] < 3:
        raise ValueError(
            f"faces shape ({faces.shape[0]}, {faces.shape[1]}) incompatible with F={F}"
        )
    if F == 0:
        return np.empty((0, 3), dtype=np.int64)

    neighbours = np.full((F, 3), neighbour_unassigned, dtype=np.int64)
    cdef cnp.int64_t[:, :] nb_view = neighbours

    if <uint64_t>F > (<uint64_t>1 << 58):
        raise MemoryError("Number of triangles too large for hash table")

    cdef size_t cap = 8
    cdef size_t min_cap = 6 * <size_t>F
    while cap < min_cap:
        cap <<= 1

    cdef uint8_t *state = NULL
    cdef int64_t *key_u = NULL
    cdef int64_t *key_v = NULL
    cdef int64_t *first_tri = NULL
    cdef int8_t *first_edge = NULL
    cdef int64_t *second_tri = NULL
    cdef int8_t *second_edge = NULL

    cdef Py_ssize_t i, j
    cdef int64_t v0, v1, u, v, t0, t1
    cdef int8_t e0, e1
    cdef uint64_t h, mask, slot
    cdef uint8_t st

    try:
        state = <uint8_t *>calloc(cap, sizeof(uint8_t))
        key_u = <int64_t *>calloc(cap, sizeof(int64_t))
        key_v = <int64_t *>calloc(cap, sizeof(int64_t))
        first_tri = <int64_t *>calloc(cap, sizeof(int64_t))
        first_edge = <int8_t *>calloc(cap, sizeof(int8_t))
        second_tri = <int64_t *>calloc(cap, sizeof(int64_t))
        second_edge = <int8_t *>calloc(cap, sizeof(int8_t))
        if (
            state == NULL
            or key_u == NULL
            or key_v == NULL
            or first_tri == NULL
            or first_edge == NULL
            or second_tri == NULL
            or second_edge == NULL
        ):
            raise MemoryError("Failed to allocate open-addressing hash table")

        mask = <uint64_t>(cap - 1)
        with nogil:
            for i in range(F):
                for j in range(3):
                    v0 = faces[i, j]
                    v1 = faces[i, (j + 1) % 3]
                    if v0 == v1:
                        continue
                    if v0 < v1:
                        u = v0
                        v = v1
                    else:
                        u = v1
                        v = v0

                    h = (
                        (<uint64_t>u * <uint64_t>0x9E3779B97F4A7C15)
                        ^ (<uint64_t>v * <uint64_t>0xBF58476D1CE4E5B9)
                    )
                    h ^= h >> 30
                    slot = h & mask

                    while True:
                        st = state[slot]
                        if st == 0:
                            key_u[slot] = u
                            key_v[slot] = v
                            first_tri[slot] = <int64_t>i
                            first_edge[slot] = <int8_t>j
                            state[slot] = 1
                            break
                        if key_u[slot] == u and key_v[slot] == v:
                            if st == 1:
                                t0 = first_tri[slot]
                                if t0 == <int64_t>i:
                                    state[slot] = 3
                                else:
                                    e0 = first_edge[slot]
                                    nb_view[i, j] = t0
                                    nb_view[t0, e0] = <int64_t>i
                                    second_tri[slot] = <int64_t>i
                                    second_edge[slot] = <int8_t>j
                                    state[slot] = 2
                            elif st == 2:
                                t0 = first_tri[slot]
                                e0 = first_edge[slot]
                                t1 = second_tri[slot]
                                e1 = second_edge[slot]
                                nb_view[t0, e0] = neighbour_unassigned
                                nb_view[t1, e1] = neighbour_unassigned
                                state[slot] = 3
                            break
                        slot = (slot + 1) & mask
    finally:
        free(state)
        free(key_u)
        free(key_v)
        free(first_tri)
        free(first_edge)
        free(second_tri)
        free(second_edge)

    return np.asarray(nb_view)


def build_vertex_triangles(cnp.int64_t[:, :] faces, Py_ssize_t F, Py_ssize_t V):
    """Build vertex -> triangle CSR arrays.

    Parameters
    ----------
    faces : (F, 3) int64 array
        Triangle vertex indices.
    F : int
        Number of triangles.
    V : int
        Number of vertices.

    Returns
    -------
    offsets : (V+1,) int64 ndarray
        CSR offsets: triangles for vertex v are indices[offsets[v]:offsets[v+1]].
    indices : (3*F,) int64 ndarray
        CSR data array of triangle indices.
    """
    if F < 0 or V < 0:
        raise ValueError(f"F and V must be non-negative, got F={F}, V={V}")
    if faces.shape[0] < F or faces.shape[1] < 3:
        raise ValueError(
            f"faces shape ({faces.shape[0]}, {faces.shape[1]}) incompatible with F={F}"
        )
    if F == 0:
        return np.zeros(V + 1, dtype=np.int64), np.empty(0, dtype=np.int64)

    counts = np.zeros(V, dtype=np.int64)
    cdef cnp.int64_t[:] counts_view = counts
    cdef Py_ssize_t i, j
    cdef cnp.int64_t vid

    # Pass 1: validate indices and count triangles per vertex
    for i in range(F):
        for j in range(3):
            vid = faces[i, j]
            if vid < 0 or vid >= V:
                raise ValueError(f"Face vertex index {vid} out of range [0, {V})")
            counts_view[vid] += 1

    # Build offsets from counts
    offsets = np.zeros(V + 1, dtype=np.int64)
    cdef cnp.int64_t[:] off_view = offsets
    for i in range(V):
        off_view[i + 1] = off_view[i] + counts_view[i]

    # Pass 2: fill indices
    cdef Py_ssize_t total = <Py_ssize_t>off_view[V]
    indices = np.empty(total, dtype=np.int64)
    cdef cnp.int64_t[:] idx_view = indices

    # Reset counts to use as current insertion position
    for i in range(V):
        counts_view[i] = 0

    for i in range(F):
        for j in range(3):
            vid = faces[i, j]
            idx_view[off_view[vid] + counts_view[vid]] = <cnp.int64_t>i
            counts_view[vid] += 1

    return np.asarray(off_view), np.asarray(idx_view)
