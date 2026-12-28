# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
pykarambola - Python implementation of Karambola (3D Minkowski tensors)
and Papaya2 (2D Irreducible Minkowski Tensors).
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("pykarambola")
except PackageNotFoundError:
    # Package is not installed (e.g. running from source without pip install)
    __version__ = "unknown"

from .triangulation import Triangulation, LABEL_UNASSIGNED, NEIGHBOUR_UNASSIGNED
from .io_poly import parse_poly_file
from .io_off import parse_off_file
from .io_obj import parse_obj_file
from .io_glb import parse_glb_file
from .io_stl import parse_stl_file
from .minkowski import (
    calculate_w000, calculate_w100, calculate_w200, calculate_w300,
    calculate_w010, calculate_w110, calculate_w210, calculate_w310,
    calculate_w020, calculate_w120, calculate_w220, calculate_w320,
    calculate_w102, calculate_w202, calculate_w103, calculate_w104,
)
from .spherical import calculate_sphmink
from .eigensystem import calculate_eigensystem
from .results import CalcOptions, SurfaceStatistics
from .surface import check_surface
from .api import (
    minkowski_tensors,
    minkowski_tensors_from_label_image,
    minkowski_tensors_from_scalar_field,
    combine_label_meshes,
)
from .invariants import compute_invariants, decompose_all, filter_by_degree
from .imt2d import (
    imt_polygon,
    imt_image,
    imt_label_image,
    minkowski_map,
    imt_pointpattern,
    imt_sdf_filtration,
    imt_quantile_filtration,
    orientational_order_field,
    clip_polygon_convex,
    voronoi_laguerre_cells,
    tissue_order_parameters,
    tissue_gnn_features,
    cross_compartment_invariants,
    imt_stack_2d,
    imt_timeseries,
    imt_gradient_map,
    imt_gradient_multiscale,
    imt_gradient_label_image,
)

__all__ = [
    "__version__",
    "Triangulation",
    "LABEL_UNASSIGNED",
    "NEIGHBOUR_UNASSIGNED",
    "parse_poly_file",
    "parse_off_file",
    "parse_obj_file",
    "parse_glb_file",
    "parse_stl_file",
    "calculate_w000",
    "calculate_w100",
    "calculate_w200",
    "calculate_w300",
    "calculate_w010",
    "calculate_w110",
    "calculate_w210",
    "calculate_w310",
    "calculate_w020",
    "calculate_w120",
    "calculate_w220",
    "calculate_w320",
    "calculate_w102",
    "calculate_w202",
    "calculate_w103",
    "calculate_w104",
    "calculate_sphmink",
    "calculate_eigensystem",
    "CalcOptions",
    "SurfaceStatistics",
    "check_surface",
    "minkowski_tensors",
    "minkowski_tensors_from_label_image",
    "minkowski_tensors_from_scalar_field",
    "combine_label_meshes",
    "compute_invariants",
    "decompose_all",
    "filter_by_degree",
    "imt_polygon",
    "imt_image",
    "imt_label_image",
    "minkowski_map",
    "imt_pointpattern",
    "imt_sdf_filtration",
    "imt_quantile_filtration",
    "orientational_order_field",
    "clip_polygon_convex",
    "voronoi_laguerre_cells",
    "tissue_order_parameters",
    "tissue_gnn_features",
    "cross_compartment_invariants",
    "imt_stack_2d",
    "imt_timeseries",
    "imt_gradient_map",
    "imt_gradient_multiscale",
    "imt_gradient_label_image",
]
