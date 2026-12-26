"""
Tests for PR #186 core geometry, math, caching, and multi-label bincount fixes.
"""

import math
import warnings

import numpy as np
import pytest

from pykarambola.triangulation import Triangulation, LABEL_UNASSIGNED
from pykarambola.minkowski import (
    _group_by_label,
    calculate_w000, calculate_w100, calculate_w200, calculate_w300,
    calculate_w010, calculate_w110, calculate_w210, calculate_w310,
    calculate_w020, calculate_w120, calculate_w220, calculate_w320,
    calculate_w102, calculate_w202, calculate_w103, calculate_w104,
)
from pykarambola.spherical import SphericalMinkowskis, calculate_sphmink
from pykarambola.eigensystem import calculate_eigensystem
from pykarambola.results import MinkValResult
from pykarambola.tensor import SymmetricMatrix3


def _box_mesh(a=2.0, b=3.0, c=4.0):
    ha, hb, hc = a / 2.0, b / 2.0, c / 2.0
    verts = np.array([
        [-ha, -hb, -hc],
        [ ha, -hb, -hc],
        [ ha,  hb, -hc],
        [-ha,  hb, -hc],
        [-ha, -hb,  hc],
        [ ha, -hb,  hc],
        [ ha,  hb,  hc],
        [-ha,  hb,  hc],
    ], dtype=np.float64)
    faces = np.array([
        [0, 3, 2], [0, 2, 1],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int64)
    return verts, faces


class TestChangePosOfVertexRecomputation:
    """PR #186: change_pos_of_vertex invalidates cached geometry and triggers recomputation."""

    def test_from_arrays_recomputes_geometry_and_functionals(self):
        verts, faces = _box_mesh(1.0, 1.0, 1.0)
        surf = Triangulation.from_arrays(verts, faces)
        old_w000 = calculate_w000(surf)[0].result
        old_w100 = calculate_w100(surf)[0].result
        assert old_w000 == pytest.approx(1.0)
        assert old_w100 == pytest.approx(2.0)

        # Stretch the box along +x from x=0.5 to x=2.5 (width becomes 3.0)
        for idx in (1, 2, 5, 6):
            p = surf.get_pos_of_vertex(idx).copy()
            surf.change_pos_of_vertex(idx, 2.5, p[1], p[2])

        assert surf._finalized is False

        # Accessor methods and properties trigger recomputation automatically
        new_w000 = calculate_w000(surf)[0].result
        new_w100 = calculate_w100(surf)[0].result
        assert surf._finalized is True
        assert new_w000 == pytest.approx(3.0)
        assert new_w100 == pytest.approx(2.0 / 3.0 * (3.0 + 3.0 + 1.0))

        # Check all per-triangle / per-vertex accessor methods reflect new geometry
        assert surf.area_of_triangle(0) > 0.0
        assert np.all(np.isfinite(surf.normal_vector_of_triangle(0)))
        assert np.all(np.isfinite(surf.com_of_triangle(0)))
        assert surf.get_edge_length(0, 0) > 0.0
        assert surf.get_angle_of_ith_edge(0, 0) > 0.0
        assert surf.sum_of_angles_of_ith_vertex(1) > 0.0

    def test_single_vertex_shift_updates_all_seven_caches(self):
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float64)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        surf = Triangulation.from_arrays(verts, faces)

        assert surf.area_of_triangle(0) == pytest.approx(0.5)
        assert surf.get_edge_length(0, 0) == pytest.approx(1.0)
        assert surf.get_angle_of_ith_edge(0, 0) == pytest.approx(math.pi / 2.0)
        assert surf.sum_of_angles_of_ith_vertex(1) == pytest.approx(math.pi / 4.0)

        # Move vertex 2 to (0, 2, 0) -> area doubles to 1.0, vertex 1 angle changes
        surf.change_pos_of_vertex(2, 0.0, 2.0, 0.0)
        assert surf.area_of_triangle(0) == pytest.approx(1.0)
        np.testing.assert_allclose(surf.normal_vector_of_triangle(0), [0.0, 0.0, 1.0])
        np.testing.assert_allclose(surf.com_of_triangle(0), [1.0 / 3.0, 2.0 / 3.0, 0.0])
        assert surf.get_edge_length(0, 2) == pytest.approx(2.0)
        expected_angle_v1 = math.atan2(2.0, 1.0)
        assert surf.get_angle_of_ith_edge(0, 1) == pytest.approx(expected_angle_v1)
        assert surf.sum_of_angles_of_ith_vertex(1) == pytest.approx(expected_angle_v1)

    def test_append_mode_change_pos_and_inplace_angle_sum_mutation(self):
        tri = Triangulation()
        tri.append_vertex(0.0, 0.0, 0.0, 0)
        tri.append_vertex(1.0, 0.0, 0.0, 1)
        tri.append_vertex(0.0, 1.0, 0.0, 2)
        tri.append_triangle(0, 1, 2, LABEL_UNASSIGNED)
        # Mutate before consolidation
        tri.change_pos_of_vertex(1, 2.0, 0.0, 0.0)
        tri.create_vertex_polygon_lookup_table()
        tri.create_polygon_polygon_lookup_table()
        assert tri.area_of_triangle(0) == pytest.approx(1.0)

        # Mutate after finalization -> triggers recompute on next read
        tri.change_pos_of_vertex(2, 0.0, 3.0, 0.0)
        assert tri._finalized is False
        assert tri.area_of_triangle(0) == pytest.approx(3.0)
        assert tri._finalized is True

        # In-place mutation of _vertex_angle_sums while finalized must stick
        tri._vertex_angle_sums[0] = 0.0
        assert tri._vertex_angle_sums[0] == 0.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            w3 = calculate_w300(tri)
        assert math.isfinite(w3[LABEL_UNASSIGNED].result)
        assert any("angle sum" in str(w.message).lower() for w in caught)


class TestEigensystemInfAndEmptyGuards:
    """PR #186: calculate_eigensystem guards Inf/-Inf and minkowski/sphmink handle F==0."""

    @pytest.mark.parametrize("bad_val", [float("inf"), float("-inf"), float("nan")])
    def test_eigensystem_nonfinite_returns_nan(self, bad_val):
        m = SymmetricMatrix3()
        m[0, 0] = 1.0
        m[1, 1] = bad_val
        m[2, 2] = 3.0
        inp = {0: MinkValResult(result=m, name="w020")}
        out = calculate_eigensystem(inp)
        es = out[0].result
        assert all(math.isnan(v) for v in es.eigen_values)
        for vec in es.eigen_vectors:
            assert all(math.isnan(c) for c in vec)

    def test_empty_surface_returns_empty_dicts(self):
        surf = Triangulation.from_arrays(
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.int64),
        )
        for fn in (
            calculate_w000, calculate_w100, calculate_w200, calculate_w300,
            calculate_w010, calculate_w110, calculate_w210, calculate_w310,
            calculate_w020, calculate_w120, calculate_w220, calculate_w320,
            calculate_w102, calculate_w202, calculate_w103, calculate_w104,
        ):
            assert fn(surf) == {}
        assert calculate_sphmink(surf, max_l=4) == {}


class TestMultiLabelBincountEquivalence:
    """PR #186: verify vectorized bincount matches naive per-label boolean masking."""

    def _build_50_label_mesh(self):
        # Build 50 disjoint, shifted, rotated/scaled boxes with non-contiguous and negative IDs
        rng = np.random.default_rng(12345)
        base_v, base_f = _box_mesh(1.0, 1.5, 2.0)

        label_ids = (
            [LABEL_UNASSIGNED, -42, -7, -1, 0, 1, 3, 10]
            + list(range(100, 142))
        )
        assert len(label_ids) == 50

        all_verts = []
        all_faces = []
        all_labels = []
        v_offset = 0
        for idx, lab in enumerate(label_ids):
            scale = 0.5 + 0.1 * (idx % 7)
            shift = np.array([idx * 5.0, (idx % 5) * 4.0, (idx % 3) * -3.0])
            # Add tiny vertex perturbation so each box has non-trivial dihedral/normal angles
            jitter = rng.uniform(-0.02, 0.02, size=base_v.shape)
            v_i = (base_v + jitter) * scale + shift
            f_i = base_f + v_offset
            all_verts.append(v_i)
            all_faces.append(f_i)
            all_labels.append(np.full(len(f_i), lab, dtype=np.int64))
            v_offset += len(v_i)

        verts = np.vstack(all_verts)
        faces = np.vstack(all_faces)
        labels = np.concatenate(all_labels)
        # Shuffle face order so labels are interleaved non-contiguously
        perm = rng.permutation(len(faces))
        faces = faces[perm]
        labels = labels[perm]
        return Triangulation.from_arrays(verts, faces, labels=labels), label_ids

    def test_all_16_functionals_and_sphmink_match_naive_50_labels(self):
        surf, label_ids = self._build_50_label_mesh()
        groups = _group_by_label(surf._labels)
        assert set(groups.keys()) == set(label_ids)

        # Compare scalars
        w000 = calculate_w000(surf)
        w100 = calculate_w100(surf)
        w200 = calculate_w200(surf)
        w300 = calculate_w300(surf)

        # Reference scalars via boolean masks
        com_dot_n = np.sum(surf._coms * surf._normals, axis=1) * surf._areas / 3.0
        area_vals = surf._areas / 3.0
        w2_vals = np.sum(surf._dihedral_angles * surf._edge_lengths / 12.0, axis=1)
        F = surf.n_triangles()
        w3_vals = np.zeros(F, dtype=np.float64)
        for j in range(3):
            vi = surf._faces[:, j]
            ang = surf._vertex_angles[:, j]
            asum = surf._vertex_angle_sums[vi]
            w3_vals += (2.0 * np.pi * (ang / asum) - ang) / 3.0

        for lab, mask in groups.items():
            assert w000[lab].result == pytest.approx(float(np.sum(com_dot_n[mask])), rel=1e-12, abs=1e-12)
            assert w100[lab].result == pytest.approx(float(np.sum(area_vals[mask])), rel=1e-12, abs=1e-12)
            assert w200[lab].result == pytest.approx(float(np.sum(w2_vals[mask])), rel=1e-12, abs=1e-12)
            assert w300[lab].result == pytest.approx(float(np.sum(w3_vals[mask])), rel=1e-12, abs=1e-12)

        # Compare vectors against single-label sub-mesh computation
        w010 = calculate_w010(surf)
        w110 = calculate_w110(surf)
        w210 = calculate_w210(surf)
        w310 = calculate_w310(surf)

        # Compare matrices (origin AND centroid modes) + higher rank + sphmink
        w020_orig = calculate_w020(surf)
        w120_orig = calculate_w120(surf)
        w220_orig = calculate_w220(surf)
        w320_orig = calculate_w320(surf)
        w020_cent = calculate_w020(surf, w000, w010)
        w120_cent = calculate_w120(surf, w100, w110)
        w220_cent = calculate_w220(surf, w200, w210)
        w320_cent = calculate_w320(surf, w300, w310)
        w102 = calculate_w102(surf)
        w202 = calculate_w202(surf)
        w103 = calculate_w103(surf)
        w104 = calculate_w104(surf)
        sph = calculate_sphmink(surf, max_l=4)

        # Verify against per-label isolated submeshes (since labels are disjoint components)
        for lab, mask in groups.items():
            f_lab = surf._faces[mask]
            used = np.unique(f_lab)
            remap = np.full(len(surf._verts), -1, dtype=np.int64)
            remap[used] = np.arange(len(used), dtype=np.int64)
            sub = Triangulation.from_arrays(surf._verts[used], remap[f_lab])
            sub_w000 = calculate_w000(sub)
            sub_w100 = calculate_w100(sub)
            sub_w200 = calculate_w200(sub)
            sub_w300 = calculate_w300(sub)
            sub_w010 = calculate_w010(sub)
            sub_w110 = calculate_w110(sub)
            sub_w210 = calculate_w210(sub)
            sub_w310 = calculate_w310(sub)

            np.testing.assert_allclose(w010[lab].result, sub_w010[0].result, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w110[lab].result, sub_w110[0].result, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w210[lab].result, sub_w210[0].result, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w310[lab].result, sub_w310[0].result, rtol=1e-12, atol=1e-12)

            np.testing.assert_allclose(w020_orig[lab].result.to_numpy(), calculate_w020(sub)[0].result.to_numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w120_orig[lab].result.to_numpy(), calculate_w120(sub)[0].result.to_numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w220_orig[lab].result.to_numpy(), calculate_w220(sub)[0].result.to_numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w320_orig[lab].result.to_numpy(), calculate_w320(sub)[0].result.to_numpy(), rtol=1e-12, atol=1e-12)

            np.testing.assert_allclose(w020_cent[lab].result.to_numpy(), calculate_w020(sub, sub_w000, sub_w010)[0].result.to_numpy(), rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(w120_cent[lab].result.to_numpy(), calculate_w120(sub, sub_w100, sub_w110)[0].result.to_numpy(), rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(w220_cent[lab].result.to_numpy(), calculate_w220(sub, sub_w200, sub_w210)[0].result.to_numpy(), rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(w320_cent[lab].result.to_numpy(), calculate_w320(sub, sub_w300, sub_w310)[0].result.to_numpy(), rtol=1e-11, atol=1e-11)

            np.testing.assert_allclose(w102[lab].result.to_numpy(), calculate_w102(sub)[0].result.to_numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w202[lab].result.to_numpy(), calculate_w202(sub)[0].result.to_numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w103[lab].result.to_numpy(), calculate_w103(sub)[0].result.to_numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(w104[lab].result.to_numpy(), calculate_w104(sub)[0].result.to_numpy(), rtol=1e-12, atol=1e-12)

            sub_sph = calculate_sphmink(sub, max_l=4)[0].result
            np.testing.assert_allclose(sph[lab].result.ql, sub_sph.ql, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(sph[lab].result.wl, sub_sph.wl, rtol=1e-12, atol=1e-12)

    def test_sphmink_mixed_zero_area_and_valid_labels(self):
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
        ], dtype=np.float64)
        faces = np.array([
            [0, 1, 2],  # label -5: valid area 0.5
            [0, 1, 3],  # label 10: degenerate area 0.0
        ], dtype=np.int64)
        labels = np.array([-5, 10], dtype=np.int64)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            surf = Triangulation.from_arrays(verts, faces, labels=labels)
        res = calculate_sphmink(surf, max_l=4)
        assert set(res.keys()) == {-5, 10}
        assert all(math.isfinite(x) for x in res[-5].result.ql)
        assert res[10].result.ql == [0.0] * 5
        assert res[10].result.wl == [0.0] * 5

