# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
Parser for .off file format (Object File Format).
"""

import math
import re

from .triangulation import Triangulation, LABEL_UNASSIGNED


def parse_off_file(filepath, with_labels=False):
    """Parse an .off file and return a Triangulation.

    Parameters
    ----------
    filepath : str or path-like
        Path to the .off file.
    with_labels : bool
        If True, extract labels from the alpha channel of facet colors.

    Returns
    -------
    Triangulation

    Examples
    --------
    >>> import pykarambola as pk
    >>> tri = pk.parse_off_file("my_surface.off")
    >>> result = pk.minkowski_tensors(tri)
    >>> result["w000"]   # enclosed volume
    """
    tri = Triangulation()

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Filter comments and blank lines, normalize
    cleaned = []
    for line in lines:
        line = line.strip()
        if line.startswith("#") or line == "":
            continue
        # Strip inline comments
        if "#" in line:
            line = line[:line.index("#")].strip()
        if line:
            cleaned.append(line)

    if not cleaned:
        raise ValueError("Empty .off file")

    idx = 0

    # Expect OFF header (supports OFF, COFF, NOFF, STOFF, 4OFF, CNOFF, STCOFF, etc.,
    # as well as single-line "OFF V F E" headers)
    header_parts = cleaned[idx].split()
    header_token = header_parts[0]
    if not re.fullmatch(r"(?:ST)?C?N?4?OFF", header_token):
        raise ValueError(f"Expected OFF header, got {cleaned[idx]}")
    idx += 1

    # Read counts: num_vertices num_facets num_edges
    if len(header_parts) > 1:
        counts_parts = header_parts[1:]
    else:
        if idx >= len(cleaned):
            raise ValueError("Unexpected end of .off file: expected counts line")
        counts_parts = cleaned[idx].split()
        idx += 1

    if len(counts_parts) < 3:
        raise ValueError(
            f"Expected 3 counts (vertices facets edges), got {len(counts_parts)}"
        )
    num_vertices = int(counts_parts[0])
    num_facets = int(counts_parts[1])
    # num_edges = int(counts_parts[2])  # ignored
    if num_vertices < 0 or num_facets < 0:
        raise ValueError(
            f"Invalid negative counts in .off header: {num_vertices} {num_facets}"
        )

    # Read vertices
    has_4d = "4" in header_token
    min_coords = 4 if has_4d else 3
    vertex_map = {}
    for v_idx in range(num_vertices):
        if idx >= len(cleaned):
            raise ValueError(
                f"Unexpected end of .off file: expected {num_vertices} vertices, got {v_idx}"
            )
        parts = cleaned[idx].split()
        if len(parts) < min_coords:
            raise ValueError(
                f"Expected at least {min_coords} coordinates for vertex {v_idx}, got {len(parts)}"
            )
        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        if has_4d:
            w = float(parts[3])
            if w == 0.0:
                raise ValueError(f"Homogeneous coordinate w is zero for vertex {v_idx}")
            x, y, z = x / w, y / w, z / w
        vert_id = tri.append_vertex(x, y, z, v_idx)
        vertex_map[v_idx] = vert_id
        idx += 1

    # Read facets
    for facet_idx in range(num_facets):
        if idx >= len(cleaned):
            raise ValueError(
                f"Unexpected end of .off file: expected {num_facets} facets, got {facet_idx}"
            )
        parts = cleaned[idx].split()
        if len(parts) < 1:
            raise ValueError(f"Empty facet line at facet {facet_idx}")
        n_verts = int(parts[0])
        if n_verts < 3:
            raise ValueError(
                f"Facet {facet_idx} must have at least 3 vertices, got {n_verts}"
            )
        if len(parts) < 1 + n_verts:
            raise ValueError(
                f"Facet {facet_idx} declares {n_verts} vertices, got {len(parts) - 1}"
            )
        vertex_ids = []
        for vi in range(1, n_verts + 1):
            v = int(parts[vi])
            if v not in vertex_map:
                raise ValueError(
                    f"Unknown vertex index {v} in facet {facet_idx}"
                )
            vertex_ids.append(vertex_map[v])

        label = LABEL_UNASSIGNED
        # Check for color data (r g b [alpha]) after vertex indices
        remaining = parts[1 + n_verts:]
        if with_labels and len(remaining) >= 4:
            # r, g, b, alpha
            try:
                val = float(remaining[3])
                if math.isfinite(val):
                    label = int(round(val))
            except ValueError:
                pass

        # Fan triangulation
        if len(vertex_ids) > 3:
            for i in range(1, len(vertex_ids) - 1):
                tri.append_triangle(vertex_ids[0], vertex_ids[i], vertex_ids[i + 1], label)
        elif len(vertex_ids) == 3:
            tri.append_triangle(vertex_ids[0], vertex_ids[1], vertex_ids[2], label)

        idx += 1

    return tri


def is_off_file(filename):
    """Check if the filename indicates an .off file."""
    return filename.lower().endswith(".off")
