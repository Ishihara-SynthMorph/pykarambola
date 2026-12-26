# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
Surface validation and statistics.
"""

import numpy as np
from .triangulation import NEIGHBOUR_UNASSIGNED
from .results import SurfaceStatistics


def check_surface(calc_options, surface):
    """Check surface properties (closure status, statistics, validation).

    Parameters
    ----------
    calc_options : CalcOptions
        Will be updated with label closure status.
    surface : Triangulation
        The surface to check.

    Returns
    -------
    SurfaceStatistics
    """
    stats = SurfaceStatistics()

    if surface.n_triangles() == 0:
        raise RuntimeError("There are no polygons in your .poly file")

    # Initialize all labels as closed (status 0)
    for lab in np.unique(surface._labels):
        calc_options.create_label(int(lab), 0)

    # Check for shared edges (different labels on neighbours) -> status 1
    nb = surface._neighbours  # (F, 3)
    labels = surface._labels  # (F,)
    mask_valid = nb != NEIGHBOUR_UNASSIGNED  # (F, 3)
    # For each valid neighbour, check if labels differ
    nb_clamped = np.where(mask_valid, nb, 0)  # safe indices for gather
    nb_labels = labels[nb_clamped]  # (F, 3) — labels of neighbours
    shared_edge = mask_valid & (labels[:, None] != nb_labels)  # (F, 3)
    tri_with_shared = np.any(shared_edge, axis=1)
    for lab in np.unique(labels[tri_with_shared]):
        calc_options.create_label(int(lab), 1)

    # Check for open edges (no neighbour) -> status 2
    open_edge = np.any(nb == NEIGHBOUR_UNASSIGNED, axis=1)  # (F,)
    for lab in np.unique(labels[open_edge]):
        calc_options.create_label(int(lab), 2)

    # Edge length statistics
    stats.shortest_edge = float(np.min(surface._edge_lengths))
    stats.longest_edge = float(np.max(surface._edge_lengths))

    # Area statistics
    stats.smallest_area = float(np.min(surface._areas))
    stats.largest_area = float(np.max(surface._areas))

    if stats.largest_area == 0 or stats.smallest_area / stats.largest_area < 1e-12:
        print(f"\nWARNING: there is something wrong with the area of your facets!")
        print(f"smallest area: {stats.smallest_area}")
        print(f"largest area:  {stats.largest_area}\n")

    faces = surface._faces  # (F, 3)
    V = surface.n_vertices()

    # Vectorized edge-orientation consistency check across all interior edges:
    # For each interior edge (t, j) -> nb_t, u=faces[t, j], v=faces[t, (j+1)%3],
    # nb_t must traverse the edge in opposite direction (v -> u), NOT (u -> v).
    u_all = faces
    v_all = np.roll(faces, -1, axis=1)
    nb_faces_u = faces[nb_clamped]      # (F, 3, 3)
    nb_faces_v = v_all[nb_clamped]      # (F, 3, 3)
    same_dir = (
        (nb_faces_u == u_all[:, :, None]) & (nb_faces_v == v_all[:, :, None])
    )  # (F, 3, 3)
    bad_edge = mask_valid & np.any(same_dir, axis=2)  # (F, 3)
    if np.any(bad_edge):
        bad_t, bad_j = np.where(bad_edge)
        offending_v = int(faces[bad_t[0], bad_j[0]])
        raise RuntimeError(
            f"shortest edge = {stats.shortest_edge}\n"
            f"longest edge  = {stats.longest_edge}\n"
            f"smallest area = {stats.smallest_area}\n"
            f"largest area  = {stats.largest_area}\n"
            f"your polyfile is damaged\n"
            f"your normals are messed up!!\n"
            f"error occurs at vertex: {surface.get_original_number_of_vertex_in_file(offending_v)}"
        )

    # Check for multiple objects at one vertex via bidirectional fan traversal
    if surface._vt_offsets is not None:
        vt_off = surface._vt_offsets    # (V+1,) int64
        vt_idx = surface._vt_indices    # (3F,)  int64
        deg = np.diff(vt_off).astype(np.int64)
        entry_vert = np.repeat(np.arange(V, dtype=np.int64), deg)
        _match = faces[vt_idx] == entry_vert[:, None]
        if not np.all(np.any(_match, axis=1)):
            raise AssertionError("CSR integrity error: vertex not found in its own triangle.")
        entry_slot = np.argmax(_match, axis=1)
        entry_fwd = nb[vt_idx, entry_slot]
        entry_bwd = nb[vt_idx, (entry_slot - 1) % 3]
        use_csr = True
    else:
        vt_off = vt_idx = entry_fwd = entry_bwd = None
        use_csr = False

    for i in range(V):
        if use_csr:
            s = int(vt_off[i])
            e = int(vt_off[i + 1])
            d = e - s
            if d <= 1:
                continue
            tris_i = vt_idx[s:e]
            fwds_i = entry_fwd[s:e]
            bwds_i = entry_bwd[s:e]
        else:
            tris_list = surface._vertex_triangles[i]
            d = len(tris_list)
            if d <= 1:
                continue
            tris_i = np.asarray(tris_list, dtype=np.int64)
            slots_i = np.argmax(faces[tris_i] == i, axis=1)
            fwds_i = nb[tris_i, slots_i]
            bwds_i = nb[tris_i, (slots_i - 1) % 3]

        local = {int(tris_i[j]): j for j in range(d)}
        visited = [False] * d
        visited[0] = True
        start_t = int(tris_i[0])
        sum_tris = 1
        closed = False

        cur_idx = 0
        for _ in range(d):
            nxt = int(fwds_i[cur_idx])
            if nxt == NEIGHBOUR_UNASSIGNED:
                break
            if nxt == start_t:
                closed = True
                break
            nxt_idx = local.get(nxt)
            if nxt_idx is None or visited[nxt_idx]:
                break
            visited[nxt_idx] = True
            sum_tris += 1
            cur_idx = nxt_idx

        if not closed:
            cur_idx = 0
            remaining = d - sum_tris
            for _ in range(remaining):
                nxt = int(bwds_i[cur_idx])
                if nxt == NEIGHBOUR_UNASSIGNED:
                    break
                nxt_idx = local.get(nxt)
                if nxt_idx is None or visited[nxt_idx]:
                    break
                visited[nxt_idx] = True
                sum_tris += 1
                cur_idx = nxt_idx

        if sum_tris != d:
            raise RuntimeError(
                f"your polyfile is damaged\n"
                f"there are more than one objects at vertex "
                f"{surface.get_original_number_of_vertex_in_file(i)}: "
                f"{surface.get_pos_of_vertex(i)}"
            )

    return stats
