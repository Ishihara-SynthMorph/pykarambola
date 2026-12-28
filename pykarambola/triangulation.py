# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
Triangulation data structure for representing 3D triangulated surfaces.

Uses contiguous NumPy arrays for vectorized computation of Minkowski tensors.
"""

import warnings

import numpy as np

try:
    from ._accel import build_neighbour_table, build_vertex_triangles
    _HAS_ACCEL = True
except ImportError:
    _HAS_ACCEL = False

LABEL_UNASSIGNED = -300
NEIGHBOUR_UNASSIGNED = -200


class Triangulation:
    """Stores a triangulated surface mesh with vertices, triangles, and labels.

    Internally stores data as contiguous NumPy arrays and precomputes
    per-triangle geometry (normals, areas, centroids) and per-edge data
    (dihedral angles, edge lengths) for vectorized functional calculations.
    """

    @classmethod
    def from_arrays(cls, verts, faces, labels=None):
        """Construct a Triangulation from numpy arrays.

        Parameters
        ----------
        verts : (V, 3) array_like
            Vertex positions.
        faces : (F, 3) array_like
            Triangle vertex indices.
        labels : (F,) array_like or None
            Per-face labels. If None, all faces get label 0.

        Returns
        -------
        Triangulation
        """
        tri = cls()
        tri._verts = np.asarray(verts, dtype=np.float64).copy()
        tri._faces = np.asarray(faces, dtype=np.int64).copy()
        tri._validate_faces()
        F = len(tri._faces)
        if labels is not None:
            lbl_arr = np.asarray(labels, dtype=np.int64).copy()
            if lbl_arr.ndim != 1 or len(lbl_arr) != F:
                raise ValueError(
                    f"labels must be a 1D array with length equal to len(faces) ({F}), "
                    f"got shape {lbl_arr.shape}"
                )
            tri._labels = lbl_arr
            tri._has_explicit_labels = True
        else:
            tri._labels = np.zeros(F, dtype=np.int64)
            tri._has_explicit_labels = False
        tri._vertex_numbers = np.arange(len(tri._verts), dtype=np.int64)
        tri._finalized = False
        tri._build_vertex_polygon_lookup()
        tri._build_polygon_polygon_lookup()
        tri._precompute()
        return tri

    def __init__(self):
        # Append-mode lists (used by parse_poly_file)
        self._verts_list = []
        self._vertex_numbers_list = []
        self._faces_list = []
        self._labels_list = []

        # Array storage (set during finalization)
        self._verts = None           # (V, 3) float64
        self._faces = None           # (F, 3) int64
        self._labels = None          # (F,)   int64
        self._has_explicit_labels = False
        self._vertex_numbers = None  # (V,)   int64
        self._vertex_triangles = []  # list of lists: triangles per vertex (fallback)
        self._vt_offsets = None      # (V+1,) int64 CSR offsets (accel mode)
        self._vt_indices = None      # (3F,) int64 CSR data (accel mode)
        self._neighbours = None      # (F, 3) int64

        # Precomputed geometry caches
        self._normals_cache = None           # (F, 3) float64
        self._areas_cache = None             # (F,)   float64
        self._coms_cache = None              # (F, 3) float64
        self._edge_lengths_cache = None      # (F, 3) float64
        self._dihedral_angles_cache = None   # (F, 3) float64
        self._vertex_angles_cache = None     # (F, 3) float64
        self._vertex_angle_sums_cache = None # (V,)   float64

        self._finalized = False

    def _ensure_precomputed(self):
        if not self._finalized and self._verts is not None and self._neighbours is not None:
            self._precompute()

    @property
    def _normals(self):
        self._ensure_precomputed()
        return self._normals_cache

    @_normals.setter
    def _normals(self, value):
        self._normals_cache = value

    @property
    def _areas(self):
        self._ensure_precomputed()
        return self._areas_cache

    @_areas.setter
    def _areas(self, value):
        self._areas_cache = value

    @property
    def _coms(self):
        self._ensure_precomputed()
        return self._coms_cache

    @_coms.setter
    def _coms(self, value):
        self._coms_cache = value

    @property
    def _edge_lengths(self):
        self._ensure_precomputed()
        return self._edge_lengths_cache

    @_edge_lengths.setter
    def _edge_lengths(self, value):
        self._edge_lengths_cache = value

    @property
    def _dihedral_angles(self):
        self._ensure_precomputed()
        return self._dihedral_angles_cache

    @_dihedral_angles.setter
    def _dihedral_angles(self, value):
        self._dihedral_angles_cache = value

    @property
    def _vertex_angles(self):
        self._ensure_precomputed()
        return self._vertex_angles_cache

    @_vertex_angles.setter
    def _vertex_angles(self, value):
        self._vertex_angles_cache = value

    @property
    def _vertex_angle_sums(self):
        self._ensure_precomputed()
        return self._vertex_angle_sums_cache

    @_vertex_angle_sums.setter
    def _vertex_angle_sums(self, value):
        self._vertex_angle_sums_cache = value

    # ------------------------------------------------------------------
    # Append-based construction (used by poly file parser)
    # ------------------------------------------------------------------

    def append_vertex(self, x, y, z, number_in_file=0):
        idx = len(self._verts_list)
        self._verts_list.append((x, y, z))
        self._vertex_numbers_list.append(number_in_file)
        return idx

    def change_pos_of_vertex(self, i, x, y, z):
        if self._verts is not None:
            self._verts[i] = [x, y, z]
            self._finalized = False
        else:
            self._verts_list[i] = (x, y, z)

    def append_triangle(self, v0, v1, v2, label=LABEL_UNASSIGNED):
        self._faces_list.append((v0, v1, v2))
        self._labels_list.append(label)
        if label != LABEL_UNASSIGNED:
            self._has_explicit_labels = True

    def _consolidate_lists(self):
        """Convert append-mode lists to arrays."""
        if self._verts is None:
            if self._verts_list:
                self._verts = np.array(self._verts_list, dtype=np.float64)
            else:
                self._verts = np.empty((0, 3), dtype=np.float64)
            self._vertex_numbers = np.array(self._vertex_numbers_list, dtype=np.int64)
        if self._faces is None:
            if self._faces_list:
                self._faces = np.array(self._faces_list, dtype=np.int64)
            else:
                self._faces = np.empty((0, 3), dtype=np.int64)
            self._labels = np.array(self._labels_list, dtype=np.int64)

    def _validate_faces(self):
        """Validate vertex/face array shapes and face index bounds."""
        if self._verts.ndim != 2 or self._verts.shape[1] != 3:
            raise ValueError(
                f"verts must have shape (V, 3), got {self._verts.shape}"
            )
        if self._faces.ndim != 2 or self._faces.shape[1] != 3:
            raise ValueError(
                f"faces must have shape (F, 3), got {self._faces.shape}"
            )
        if len(self._faces) > 0:
            V = len(self._verts)
            if V == 0:
                raise ValueError("faces is non-empty but verts has 0 vertices")
            f_min = int(self._faces.min())
            f_max = int(self._faces.max())
            if f_min < 0 or f_max >= V:
                raise ValueError(
                    f"Face vertex index out of range [0, {V}): "
                    f"min={f_min}, max={f_max}"
                )

    # ------------------------------------------------------------------
    # Lookup table construction
    # ------------------------------------------------------------------

    def _build_vertex_polygon_lookup(self):
        """Build vertex -> triangle lookup using arrays."""
        self._validate_faces()
        V = len(self._verts)
        F = len(self._faces)
        if _HAS_ACCEL and F > 0:
            self._vt_offsets, self._vt_indices = build_vertex_triangles(
                self._faces, F, V)
            self._vertex_triangles = None  # CSR mode
        else:
            self._vt_offsets = None
            self._vt_indices = None
            self._vertex_triangles = [[] for _ in range(V)]
            for i in range(F):
                for j in range(3):
                    self._vertex_triangles[self._faces[i, j]].append(i)

    def _build_polygon_polygon_lookup(self):
        """Build triangle neighbour table using edge hashing."""
        self._validate_faces()
        F = len(self._faces)
        if _HAS_ACCEL and F > 0:
            self._neighbours = build_neighbour_table(
                self._faces, F, NEIGHBOUR_UNASSIGNED)
        else:
            self._neighbours = np.full((F, 3), NEIGHBOUR_UNASSIGNED, dtype=np.int64)
            edge_map = {}
            for i in range(F):
                for j in range(3):
                    v0 = int(self._faces[i, j])
                    v1 = int(self._faces[i, (j + 1) % 3])
                    if v0 == v1:
                        continue
                    key = (v0, v1) if v0 < v1 else (v1, v0)
                    if key not in edge_map:
                        edge_map[key] = (i, j)
                    else:
                        entry = edge_map[key]
                        if entry is None:
                            continue
                        if len(entry) == 2:
                            other_tri, other_edge = entry
                            if other_tri == i:
                                edge_map[key] = None
                            else:
                                self._neighbours[i, j] = other_tri
                                self._neighbours[other_tri, other_edge] = i
                                edge_map[key] = (other_tri, other_edge, i, j)
                        else:
                            t0, e0, t1, e1 = entry
                            self._neighbours[t0, e0] = NEIGHBOUR_UNASSIGNED
                            self._neighbours[t1, e1] = NEIGHBOUR_UNASSIGNED
                            edge_map[key] = None

    def create_vertex_polygon_lookup_table(self):
        """Public interface — consolidates lists then builds lookup."""
        self._consolidate_lists()
        self._build_vertex_polygon_lookup()

    def create_polygon_polygon_lookup_table(self):
        """Public interface — consolidates lists then builds polygon lookup + precompute."""
        self._consolidate_lists()
        self._build_polygon_polygon_lookup()
        self._precompute()

    # ------------------------------------------------------------------
    # Precompute geometry
    # ------------------------------------------------------------------

    def _precompute(self):
        """Compute normals, areas, centroids, edge lengths, dihedral angles."""
        F = len(self._faces)
        V = len(self._verts)

        if F == 0:
            self._normals_cache = np.empty((0, 3), dtype=np.float64)
            self._areas_cache = np.empty((0,), dtype=np.float64)
            self._coms_cache = np.empty((0, 3), dtype=np.float64)
            self._edge_lengths_cache = np.empty((0, 3), dtype=np.float64)
            self._dihedral_angles_cache = np.zeros((0, 3), dtype=np.float64)
            self._vertex_angles_cache = np.empty((0, 3), dtype=np.float64)
            self._vertex_angle_sums_cache = np.zeros(V, dtype=np.float64)
            self._finalized = True
            return

        # Vertices of each triangle: (F, 3)
        v0 = self._verts[self._faces[:, 0]]
        v1 = self._verts[self._faces[:, 1]]
        v2 = self._verts[self._faces[:, 2]]

        # Cross products and normals
        edge1 = v1 - v0
        edge2 = v2 - v0
        cross = np.cross(edge1, edge2)  # (F, 3)
        norms = np.linalg.norm(cross, axis=1)  # (F,)
        valid_face = norms > 0
        n_degenerate = int(np.sum(~valid_face))
        if n_degenerate:
            warnings.warn(
                f"{n_degenerate} degenerate (zero-area) triangle(s) detected; "
                "their normals are undefined and dihedral-angle-based quantities "
                "(w200, w202, w210, w220) may be unreliable.",
                stacklevel=3,
            )
        # Avoid division by zero for degenerate triangles
        safe_norms = np.where(valid_face, norms, 1.0)
        self._normals_cache = cross / safe_norms[:, None]
        self._areas_cache = norms / 2.0
        self._coms_cache = (v0 + v1 + v2) / 3.0

        # Edge lengths: edge j connects vertex j to vertex (j+1)%3
        self._edge_lengths_cache = np.empty((F, 3), dtype=np.float64)
        self._edge_lengths_cache[:, 0] = np.linalg.norm(v1 - v0, axis=1)
        self._edge_lengths_cache[:, 1] = np.linalg.norm(v2 - v1, axis=1)
        self._edge_lengths_cache[:, 2] = np.linalg.norm(v0 - v2, axis=1)

        # Dihedral angles
        self._dihedral_angles_cache = np.zeros((F, 3), dtype=np.float64)
        for j in range(3):
            nb = self._neighbours[:, j]  # (F,)
            has_nb = nb != NEIGHBOUR_UNASSIGNED
            nb_safe = np.where(has_nb, nb, 0)
            mask = has_nb & valid_face & valid_face[nb_safe]
            if not np.any(mask):
                continue
            tri_idx = np.where(mask)[0]
            nb_idx = nb[tri_idx]

            n1 = self._normals_cache[tri_idx]
            n2 = self._normals_cache[nb_idx]
            cos_angle = np.sum(n1 * n2, axis=1)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            alpha = np.arccos(cos_angle)

            # Scale-invariant convexity check
            d = self._coms_cache[tri_idx] - self._coms_cache[nb_idx]
            dn = n1 - n2
            sign = np.where(np.sum(d * dn, axis=1) < 0.0, -1.0, 1.0)
            self._dihedral_angles_cache[tri_idx, j] = alpha * sign

        # Precompute vertex angles: angle at vertex j of triangle i
        self._vertex_angles_cache = np.empty((F, 3), dtype=np.float64)
        for j in range(3):
            vi = self._verts[self._faces[:, j]]
            vj = self._verts[self._faces[:, (j + 1) % 3]]
            vk = self._verts[self._faces[:, (j + 2) % 3]]
            a_vec = vi - vj
            b_vec = vi - vk
            a_norm = np.linalg.norm(a_vec, axis=1)
            b_norm = np.linalg.norm(b_vec, axis=1)
            denom = a_norm * b_norm
            safe_denom = np.where(denom > 0, denom, 1.0)
            cos_val = np.clip(np.sum(a_vec * b_vec, axis=1) / safe_denom, -1.0, 1.0)
            self._vertex_angles_cache[:, j] = np.where(denom > 0, np.arccos(cos_val), 0.0)

        # Precompute per-vertex angle sums
        self._vertex_angle_sums_cache = np.zeros(V, dtype=np.float64)
        for j in range(3):
            np.add.at(self._vertex_angle_sums_cache, self._faces[:, j], self._vertex_angles_cache[:, j])

        self._finalized = True

    # ------------------------------------------------------------------
    # Accessor methods (backward compatible, index into arrays)
    # ------------------------------------------------------------------

    def n_triangles(self):
        if self._faces is not None:
            return len(self._faces)
        return len(self._faces_list)

    def n_vertices(self):
        if self._verts is not None:
            return len(self._verts)
        return len(self._verts_list)

    def ith_vertex_of_triangle(self, a, i):
        if self._faces is not None:
            return int(self._faces[a, i])
        return self._faces_list[a][i]

    def label_of_triangle(self, i):
        if self._labels is not None:
            return int(self._labels[i])
        return self._labels_list[i]

    def get_pos_of_vertex(self, a):
        if self._verts is not None:
            return self._verts[a]
        return np.array(self._verts_list[a], dtype=np.float64)

    def get_original_number_of_vertex_in_file(self, a):
        if self._vertex_numbers is not None:
            return int(self._vertex_numbers[a])
        return self._vertex_numbers_list[a]

    def get_triangles_of_vertex(self, a):
        if self._vt_offsets is not None:
            return self._vt_indices[self._vt_offsets[a]:self._vt_offsets[a + 1]].tolist()
        return list(self._vertex_triangles[a])

    def ith_neighbour_of_triangle(self, a, i):
        return int(self._neighbours[a, i])

    def area_of_triangle(self, i):
        return float(self._areas[i])

    def normal_vector_of_triangle(self, i):
        return self._normals[i]

    def com_of_triangle(self, i):
        return self._coms[i]

    def get_edge_length(self, a, i):
        return float(self._edge_lengths[a, i])

    def get_angle_of_ith_edge(self, a, i):
        return float(self._vertex_angles[a, i])

    def sum_of_angles_of_ith_vertex(self, i):
        return float(self._vertex_angle_sums[i])
