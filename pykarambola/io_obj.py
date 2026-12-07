# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
Parser for .obj file format (Wavefront OBJ).
"""

from .triangulation import Triangulation, LABEL_UNASSIGNED


def parse_obj_file(filepath, with_labels=False):
    """Parse an .obj file and return a Triangulation.

    Parameters
    ----------
    filepath : str or path-like
        Path to the .obj file.
    with_labels : bool
        If True, assign integer labels based on ``o`` (object), ``g`` (group),
        and ``usemtl`` (material) directives with precedence ``g`` > ``o`` >
        ``usemtl`` (``usemtl`` does not overwrite ``o`` or ``g``).

    Returns
    -------
    Triangulation

    Examples
    --------
    >>> import pykarambola as pk
    >>> tri = pk.parse_obj_file("my_surface.obj")
    >>> result = pk.minkowski_tensors(tri)
    >>> result["w000"]   # enclosed volume
    """
    tri = Triangulation()

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    vertex_map = {}
    vertex_count = 0

    # Label tracking
    current_object = None
    current_group = None
    current_mtl = None
    group_label_map = {}
    next_label = 0

    for line in lines:
        if "#" in line:
            line = line[:line.index("#")].strip()
        else:
            line = line.strip()
        if not line:
            continue

        parts = line.split()
        keyword = parts[0]

        if keyword == "v":
            if len(parts) < 4:
                raise ValueError(
                    f"Expected at least 3 coordinates for vertex, got {len(parts) - 1}"
                )
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            vert_id = tri.append_vertex(x, y, z, vertex_count)
            vertex_map[vertex_count] = vert_id
            vertex_count += 1

        elif keyword == "o" and with_labels:
            current_object = " ".join(parts[1:]) if len(parts) > 1 else ""
            current_group = None

        elif keyword == "g" and with_labels:
            current_group = " ".join(parts[1:]) if len(parts) > 1 else ""

        elif keyword == "usemtl" and with_labels:
            current_mtl = " ".join(parts[1:]) if len(parts) > 1 else ""

        elif keyword == "f":
            # Parse face vertex indices, handling v, v/vt, v/vt/vn, v//vn
            vertex_ids = []
            for token in parts[1:]:
                # Take only the vertex index (before first '/')
                idx_str = token.split("/")[0]
                idx = int(idx_str)
                if idx == 0:
                    raise ValueError(
                        "Invalid OBJ vertex index 0 (OBJ indices are 1-based)"
                    )
                # OBJ uses 1-based indices; negative indices are relative
                idx = idx - 1 if idx > 0 else vertex_count + idx
                if idx < 0 or idx >= vertex_count:
                    raise ValueError(f"OBJ vertex index out of range: {idx_str}")
                vertex_ids.append(vertex_map[idx])

            if with_labels:
                if current_group is not None:
                    label_key = ("g", current_object, current_group)
                elif current_object is not None:
                    label_key = ("o", current_object)
                elif current_mtl is not None:
                    label_key = ("usemtl", current_mtl)
                else:
                    label_key = None

                if label_key is None:
                    label = LABEL_UNASSIGNED
                else:
                    if label_key not in group_label_map:
                        group_label_map[label_key] = next_label
                        next_label += 1
                    label = group_label_map[label_key]
            else:
                label = LABEL_UNASSIGNED

            # Fan triangulation
            if len(vertex_ids) > 3:
                for i in range(1, len(vertex_ids) - 1):
                    tri.append_triangle(vertex_ids[0], vertex_ids[i], vertex_ids[i + 1], label)
            elif len(vertex_ids) == 3:
                tri.append_triangle(vertex_ids[0], vertex_ids[1], vertex_ids[2], label)

    return tri


def is_obj_file(filename):
    """Check if the filename indicates an .obj file."""
    return filename.lower().endswith(".obj")
