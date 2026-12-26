"""
Tests for the Cython acceleration module and its Python fallback.

Both ``_build_vertex_polygon_lookup`` and ``_build_polygon_polygon_lookup``
in ``Triangulation`` have two code paths: a compiled Cython path (when
``_accel`` is available) and a pure-Python fallback.  These tests verify:

1. The Python fallback path produces correct results (always runs).
2. The Cython path produces correct results (skipped if not compiled).
3. Both paths produce identical results on the same mesh (skipped if not compiled).
"""

import unittest.mock

import numpy as np
import pytest

import pykarambola.triangulation as tri_module
from pykarambola.triangulation import Triangulation, NEIGHBOUR_UNASSIGNED

# A 2x3x4 box — 8 vertices, 12 triangles, fully closed (manifold).
# Every edge is shared by exactly two triangles, so no NEIGHBOUR_UNASSIGNED
# entries should appear in the neighbour table.
_VERTS = np.array([
    [ 1.0, -1.5,  2.0],
    [-1.0, -1.5,  2.0],
    [ 1.0,  1.5,  2.0],
    [-1.0,  1.5,  2.0],
    [-1.0, -1.5, -2.0],
    [ 1.0, -1.5, -2.0],
    [-1.0,  1.5, -2.0],
    [ 1.0,  1.5, -2.0],
], dtype=np.float64)

_FACES = np.array([
    [3, 1, 0], [2, 3, 0],
    [7, 5, 4], [6, 7, 4],
    [2, 7, 6], [3, 2, 6],
    [1, 4, 5], [0, 1, 5],
    [2, 0, 5], [7, 2, 5],
    [6, 4, 1], [3, 6, 1],
], dtype=np.int64)

_N_VERTS = len(_VERTS)   # 8
_N_FACES = len(_FACES)   # 12


def _make_python(verts, faces):
    """Build a Triangulation using the Python fallback path."""
    with unittest.mock.patch.object(tri_module, '_HAS_ACCEL', False):
        return Triangulation.from_arrays(verts, faces)


def _make_accel(verts, faces):
    """Build a Triangulation using the Cython accelerated path.

    Skips the test if the compiled extension is not available.
    """
    pytest.importorskip("pykarambola._accel")
    # _HAS_ACCEL is already True when the extension compiled successfully;
    # no patching needed.
    return Triangulation.from_arrays(verts, faces)


# ---------------------------------------------------------------------------
# Shared correctness tests (used by both TestPythonFallback and TestAccelPath)
# ---------------------------------------------------------------------------

class _TriangulationTests:
    """Correctness checks shared between the Python and Cython code paths.

    Subclasses must implement ``_make(verts, faces) -> Triangulation``.
    """

    def _make(self, verts, faces):
        raise NotImplementedError

    def test_neighbour_table_shape(self):
        t = self._make(_VERTS, _FACES)
        assert t._neighbours.shape == (_N_FACES, 3)

    def test_all_edges_assigned_on_closed_mesh(self):
        t = self._make(_VERTS, _FACES)
        assert np.all(t._neighbours != NEIGHBOUR_UNASSIGNED)

    def test_neighbour_relation_is_symmetric(self):
        t = self._make(_VERTS, _FACES)
        for i in range(_N_FACES):
            for j in range(3):
                k = t._neighbours[i, j]
                if k == NEIGHBOUR_UNASSIGNED:
                    continue
                # There must be some edge of triangle k that points back to i.
                assert i in t._neighbours[k], (
                    f"neighbour relation not symmetric: tri {i} edge {j} -> tri {k}, "
                    f"but {k}'s neighbours are {t._neighbours[k]}"
                )

    def test_vertex_triangles_total_count(self):
        t = self._make(_VERTS, _FACES)
        total = sum(len(t.get_triangles_of_vertex(v)) for v in range(_N_VERTS))
        assert total == 3 * _N_FACES

    def test_each_triangle_in_vertex_lists(self):
        t = self._make(_VERTS, _FACES)
        for i in range(_N_FACES):
            for j in range(3):
                v = int(_FACES[i, j])
                assert i in list(t.get_triangles_of_vertex(v))


# ---------------------------------------------------------------------------
# Python fallback
# ---------------------------------------------------------------------------

class TestPythonFallback(_TriangulationTests):
    """Correctness checks for the pure-Python fallback code path."""

    def _make(self, verts, faces):
        return _make_python(verts, faces)

    # This test pins internal storage details intentionally: it documents
    # that the Python path uses a list-of-lists layout rather than CSR.
    # It will break if the internal representation changes, which is acceptable.
    def test_uses_list_of_lists_storage(self):
        t = self._make(_VERTS, _FACES)
        assert t._vt_offsets is None
        assert t._vt_indices is None
        assert t._vertex_triangles is not None


# ---------------------------------------------------------------------------
# Cython accelerated path
# ---------------------------------------------------------------------------

class TestAccelPath(_TriangulationTests):
    """Correctness checks for the Cython accelerated code path.

    All tests in this class are skipped when the extension is not compiled.
    """

    def _make(self, verts, faces):
        return _make_accel(verts, faces)

    # This test pins internal storage details intentionally: it documents
    # that the Cython path uses CSR layout rather than a list-of-lists.
    # It will break if the internal representation changes, which is acceptable.
    def test_uses_csr_storage(self):
        t = self._make(_VERTS, _FACES)
        assert t._vt_offsets is not None
        assert t._vt_indices is not None
        assert t._vertex_triangles is None


# ---------------------------------------------------------------------------
# Agreement between both paths
# ---------------------------------------------------------------------------

class TestBothPathsAgree:
    """Both code paths must produce identical results on the same mesh.

    Skipped when the extension is not compiled.
    """

    def test_neighbour_tables_match(self):
        t_py = _make_python(_VERTS, _FACES)
        t_ac = _make_accel(_VERTS, _FACES)
        np.testing.assert_array_equal(t_py._neighbours, t_ac._neighbours)

    def test_vertex_triangle_lists_match(self):
        t_py = _make_python(_VERTS, _FACES)
        t_ac = _make_accel(_VERTS, _FACES)
        for v in range(_N_VERTS):
            py_tris = sorted(t_py.get_triangles_of_vertex(v))
            ac_tris = sorted(t_ac.get_triangles_of_vertex(v))
            assert py_tris == ac_tris, (
                f"vertex {v}: python={py_tris}, accel={ac_tris}"
            )


class TestValidationAndEdgeParity:
    """PR #186: bounds validation, non-manifold edge parity, and list return parity."""

    def test_accel_build_vertex_triangles_bounds_and_shapes(self):
        accel = pytest.importorskip("pykarambola._accel")
        valid_faces = np.array([[0, 1, 2]], dtype=np.int64)

        with pytest.raises(ValueError):
            accel.build_vertex_triangles(valid_faces, -1, 3)
        with pytest.raises(ValueError):
            accel.build_vertex_triangles(valid_faces, 1, -1)
        with pytest.raises(ValueError):
            accel.build_vertex_triangles(valid_faces, 2, 3)
        with pytest.raises(ValueError):
            accel.build_vertex_triangles(np.array([[0, 1]], dtype=np.int64), 1, 3)
        with pytest.raises(ValueError, match="out of range"):
            accel.build_vertex_triangles(np.array([[0, -1, 2]], dtype=np.int64), 1, 3)
        with pytest.raises(ValueError, match="out of range"):
            accel.build_vertex_triangles(np.array([[0, 1, 3]], dtype=np.int64), 1, 3)

        off, idx = accel.build_vertex_triangles(np.empty((0, 3), dtype=np.int64), 0, 4)
        np.testing.assert_array_equal(off, np.zeros(5, dtype=np.int64))
        assert idx.shape == (0,)

    def test_accel_build_neighbour_table_bounds_and_empty(self):
        accel = pytest.importorskip("pykarambola._accel")
        valid_faces = np.array([[0, 1, 2]], dtype=np.int64)

        with pytest.raises(ValueError):
            accel.build_neighbour_table(valid_faces, -1, NEIGHBOUR_UNASSIGNED)
        with pytest.raises(ValueError):
            accel.build_neighbour_table(valid_faces, 2, NEIGHBOUR_UNASSIGNED)
        with pytest.raises(ValueError):
            accel.build_neighbour_table(
                np.array([[0, 1]], dtype=np.int64), 1, NEIGHBOUR_UNASSIGNED
            )

        nb = accel.build_neighbour_table(
            np.empty((0, 3), dtype=np.int64), 0, NEIGHBOUR_UNASSIGNED
        )
        assert nb.shape == (0, 3)
        assert nb.dtype == np.int64

    @pytest.mark.parametrize("use_accel", [False, True])
    def test_triangulation_shape_and_bounds_validation(self, use_accel):
        if use_accel:
            pytest.importorskip("pykarambola._accel")

        def _make(v, f):
            return _make_accel(v, f) if use_accel else _make_python(v, f)

        # Wrong vertex / face shapes
        with pytest.raises(ValueError):
            _make(np.zeros((3,), dtype=np.float64), np.array([[0, 1, 2]]))
        with pytest.raises(ValueError):
            _make(np.zeros((3, 2), dtype=np.float64), np.array([[0, 1, 2]]))
        with pytest.raises(ValueError):
            _make(np.zeros((3, 3), dtype=np.float64), np.array([0, 1, 2]))
        with pytest.raises(ValueError):
            _make(np.zeros((3, 3), dtype=np.float64), np.array([[0, 1, 2, 0]]))

        # Empty verts with non-empty faces, negative or out-of-range face indices
        with pytest.raises(ValueError):
            _make(np.empty((0, 3), dtype=np.float64), np.array([[0, 0, 0]]))
        with pytest.raises(ValueError):
            _make(np.zeros((3, 3), dtype=np.float64), np.array([[0, -1, 2]]))
        with pytest.raises(ValueError):
            _make(np.zeros((3, 3), dtype=np.float64), np.array([[0, 1, 3]]))

        # Valid empty triangulation
        t = _make(np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64))
        assert t.n_vertices() == 0
        assert t.n_triangles() == 0
        assert t._neighbours.shape == (0, 3)

    def test_non_manifold_edge_symmetry_and_parity(self):
        # Edge (0, 1) shared by 3 faces (faces 0, 1, 2) and 4th face (face 3);
        # also includes a normal manifold edge (0, 2) shared by faces 0 and 4.
        verts = np.array([
            [0.0, 0.0, 0.0],  # 0
            [1.0, 0.0, 0.0],  # 1
            [0.0, 1.0, 0.0],  # 2
            [0.0, 0.0, 1.0],  # 3
            [0.0, -1.0, 0.0], # 4
            [0.0, 0.0, -1.0], # 5
            [-1.0, 0.0, 0.0], # 6
        ], dtype=np.float64)
        faces = np.array([
            [0, 1, 2],  # shares (0,1) #1, shares (0,2) with face 4
            [1, 0, 3],  # shares (0,1) #2
            [0, 1, 4],  # shares (0,1) #3 -> non-manifold!
            [1, 0, 5],  # shares (0,1) #4 -> non-manifold!
            [2, 0, 6],  # shares (0,2) with face 0 (manifold)
        ], dtype=np.int64)

        t_py = _make_python(verts, faces)
        t_ac = _make_accel(verts, faces)
        np.testing.assert_array_equal(t_py._neighbours, t_ac._neighbours)

        # Edge (0, 1) is slot 0 in faces 0,1,2,3 -> all must be NEIGHBOUR_UNASSIGNED
        for f_idx in (0, 1, 2, 3):
            assert t_ac._neighbours[f_idx, 0] == NEIGHBOUR_UNASSIGNED

        # Edge (0, 2) between face 0 (slot 2) and face 4 (slot 0) remains paired
        assert t_ac._neighbours[0, 2] == 4
        assert t_ac._neighbours[4, 0] == 0

    def test_self_edge_and_repeated_edge_parity(self):
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float64)
        # Triangle 0 has edge (0,1), (1,0) (repeated edge within same tri) and (0,0) (self-edge);
        # Triangle 1 also contains edge (0,1) -> non-manifold in both orders.
        for faces in [
            np.array([[0, 1, 0], [0, 1, 2]], dtype=np.int64),
            np.array([[0, 1, 2], [0, 1, 0]], dtype=np.int64),
        ]:
            t_py = _make_python(verts, faces)
            t_ac = _make_accel(verts, faces)
            np.testing.assert_array_equal(t_py._neighbours, t_ac._neighbours)
            assert np.all(t_ac._neighbours == NEIGHBOUR_UNASSIGNED)

    def test_get_triangles_of_vertex_returns_fresh_list_in_both_modes(self):
        t_py = _make_python(_VERTS, _FACES)
        t_ac = _make_accel(_VERTS, _FACES)

        for t in (t_py, t_ac):
            tris_0 = t.get_triangles_of_vertex(0)
            assert isinstance(tris_0, list)
            expected = list(tris_0)
            tris_0.append(9999)
            assert t.get_triangles_of_vertex(0) == expected

