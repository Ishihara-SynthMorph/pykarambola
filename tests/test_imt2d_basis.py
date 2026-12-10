# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola.
# See LICENSE for the full license text.
"""
Tests for Wave 1 (#182): complete 2D Minkowski tensor basis on pykarambola.imt2d
(Euler characteristic & topology, position-weighted tensors W_nu^{1,0} / W_nu^{2,0},
curvature-weighted IMTs, selective O(max_s) bispectrum & chirality, and compute gating).
"""

from pathlib import Path
import sys

import numpy as np
import pytest

import pykarambola as pk
from pykarambola import (
    imt_image,
    imt_label_image,
    imt_pointpattern,
    imt_polygon,
)

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_imt2d import (  # noqa: E402
    _extrude_convex_polygon_ccw,
    _mock_image_xy,
    _parse_test_photo,
)

_CONCAVE_VERTS = np.array([
    [2.0, 3.0],
    [0.25, 0.5],
    [-3.0, 4.0],
    [-2.0, 0.0],
    [2.0, 0.0],
])


def _chiral_f_polyomino():
    """Asymmetric chiral F-pentomino mask (6x6)."""
    arr = np.zeros((7, 7), dtype=np.float64)
    arr[2, 2:4] = 1.0
    arr[3, 1:3] = 1.0
    arr[4, 2] = 1.0
    return arr


class TestComputeAndCenterGating:
    def test_default_imt_returns_exact_six_keys(self):
        sq = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
        res_p = imt_polygon(sq)
        assert set(res_p.keys()) == {"area", "perimeter", "w102_beta", "isoper", "psi", "q"}

        img = np.zeros((8, 8))
        img[2:6, 2:6] = 1.0
        res_i = imt_image(img)
        assert set(res_i.keys()) == {"area", "perimeter", "w102_beta", "isoper", "psi", "q"}

        res_l = imt_label_image(img.astype(int))
        assert set(res_l[1].keys()) == {"area", "perimeter", "w102_beta", "isoper", "psi", "q"}

        res_pp = imt_pointpattern([[1.0, 1.0], [3.0, 1.0], [1.0, 3.0], [3.0, 3.0]], box=4.0)
        assert set(res_pp.keys()) == {"area", "perimeter", "w102_beta", "isoper", "psi", "q"}

    def test_presets_and_explicit_lists(self):
        sq = [[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [0.0, 1.0]]
        top = imt_polygon(sq, compute="topology")
        assert set(top.keys()) == {"euler", "w200", "num_components", "num_holes"}
        assert top["euler"] == pytest.approx(1.0)
        assert top["w200"] == pytest.approx(np.pi)
        assert top["num_components"] == 1
        assert top["num_holes"] == 0

        sub = imt_polygon(sq, compute=["imt", "euler", "w020_beta"])
        assert set(sub.keys()) == {
            "area", "perimeter", "w102_beta", "isoper", "psi", "q", "euler", "w020_beta"
        }

        w020_only = imt_polygon(sq, compute=["w020"])
        assert set(w020_only.keys()) == {"w020", "w020_eigvals", "w020_eigvecs"}

        bisp_key_only = imt_polygon(sq, compute=["bispectrum"])
        assert set(bisp_key_only.keys()) == {"bispectrum"}

        bisp_preset = imt_polygon(sq, compute="bispectrum")
        assert "bispectrum_even_odd" in bisp_preset
        assert "chirality" in bisp_preset

    def test_invalid_compute_and_center_raise(self):
        sq = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
        for bad_c in ("unknown", ["area", "not_a_key"], [123], 42):
            with pytest.raises(ValueError):
                imt_polygon(sq, compute=bad_c)

        for bad_center in ("bad", [1.0], [1.0, 2.0, 3.0], [np.nan, 0.0], True, (True, False)):
            with pytest.raises(ValueError):
                imt_polygon(sq, compute="moments", center=bad_center)


class TestTopology2D:
    def test_single_and_multi_components_and_holes(self):
        # Disk with 2 holes
        mask = np.zeros((32, 32), dtype=float)
        mask[3:29, 3:29] = 1.0
        mask[7:12, 7:12] = 0.0
        mask[18:23, 18:23] = 0.0
        res = imt_image(mask, boundary=0.0, compute="topology")
        assert res["num_components"] == 1
        assert res["num_holes"] == 2
        assert res["euler"] == pytest.approx(-1.0)
        assert res["w200"] == pytest.approx(-np.pi)

        # 3 disjoint squares, one with a hole -> C=3, H=1, chi=2
        m2 = np.zeros((30, 30), dtype=float)
        m2[2:6, 2:6] = 1.0
        m2[2:6, 15:20] = 1.0
        m2[12:25, 4:20] = 1.0
        m2[16:20, 9:14] = 0.0
        r2 = imt_image(m2, boundary=0.0, compute=["topology", "total_abs_curvature"])
        assert r2["num_components"] == 3
        assert r2["num_holes"] == 1
        assert r2["euler"] == pytest.approx(2.0)

    def test_diagonal_saddle_and_jordan_duality(self):
        # Diagonal cross ring surrounding one background pixel
        ring = np.array([
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0],
        ], dtype=float)
        r_conn = imt_image(ring, boundary=0.0, connect="white", compute="topology")
        assert r_conn["num_components"] == 1
        assert r_conn["num_holes"] == 1
        assert r_conn["euler"] == pytest.approx(0.0)

        r_disc = imt_image(ring, boundary=0.0, connect="black", compute="topology")
        assert r_disc["num_components"] == 4
        assert r_disc["num_holes"] == 0
        assert r_disc["euler"] == pytest.approx(4.0)

    def test_periodic_complementarity_stripes_and_holes(self):
        # Horizontal periodic stripe -> wraps torus -> 1 component, 0 contractible holes, euler = 0
        stripe = np.zeros((6, 6), dtype=float)
        stripe[2:4, :] = 1.0
        rs = imt_image(stripe, boundary="periodic", compute="topology")
        assert rs["num_components"] == 1
        assert rs["num_holes"] == 0
        assert rs["euler"] == pytest.approx(0.0)

        # Periodic annulus crossing a seam -> 1 component, 1 hole, euler = 0
        ann = np.zeros((16, 16), dtype=float)
        ann[2:12, 2:12] = 1.0
        ann[5:9, 5:9] = 0.0
        ann_rolled = np.roll(ann, shift=(7, -6), axis=(0, 1))
        ra = imt_image(ann, boundary="periodic", compute="topology")
        rr = imt_image(ann_rolled, boundary="periodic", compute="topology")
        assert ra["num_components"] == rr["num_components"] == 1
        assert ra["num_holes"] == rr["num_holes"] == 1
        assert ra["euler"] == rr["euler"] == pytest.approx(0.0)

        # Random periodic field: exact white/black Euler complementarity chi_w + chi_b = 0
        rng = np.random.default_rng(123)
        img = rng.normal(size=(20, 22))
        for conn in ("white", "black"):
            for method in ("interpolated", "regular"):
                rw = imt_image(img, threshold=0.2, boundary="periodic", method=method, analyze="white", connect=conn, compute="topology")
                rb = imt_image(img, threshold=0.2, boundary="periodic", method=method, analyze="black", connect=conn, compute="topology")
                assert rw["euler"] + rb["euler"] == pytest.approx(0.0, abs=1e-13)
                assert rw["w200"] + rb["w200"] == pytest.approx(0.0, abs=1e-13)

        # All-ones torus has euler = 0
        ones = np.ones((8, 8))
        ro = imt_image(ones, boundary="periodic", compute="all")
        assert ro["euler"] == 0.0
        assert ro["num_components"] == 1
        assert ro["num_holes"] == 0

    def test_16_neighborhood_euler_values(self):
        # Single foreground pixel at (1, 1) -> 4 outer cells of type 1,2,4,8 -> 4 * 0.25 = 1
        one_pix = _parse_test_photo("   _ x _   _")
        res = imt_image(one_pix, 0.5, boundary=None, xy_order=True, compute="topology")
        assert res["euler"] == pytest.approx(1.0)
        assert res["num_components"] == 1
        assert res["num_holes"] == 0


class TestPositionMoments2D:
    def test_rectangle_analytic_moments_and_centering(self):
        a, b = 6.0, 2.0
        shift = np.array([10.0, -3.5])
        rect = np.array([[0.0, 0.0], [a, 0.0], [a, b], [0.0, b]]) + shift

        r_origin = imt_polygon(rect, compute="all", center=None)
        c_exp = np.array([a / 2.0, b / 2.0]) + shift
        assert np.allclose(r_origin["w010"] / r_origin["w000"], c_exp, atol=1e-13)
        assert np.allclose(r_origin["w110"] / r_origin["w100"], c_exp, atol=1e-13)
        assert np.allclose(r_origin["w210"] / r_origin["w200"], c_exp, atol=1e-13)

        r_ref = imt_polygon(rect, compute="all", center="reference_centroid")
        assert np.allclose(r_ref["w010"], r_origin["w010"], atol=1e-13)
        assert np.allclose(r_ref["w020"], np.diag([a**3 * b / 12.0, b**3 * a / 12.0]), atol=1e-13)
        assert r_ref["w020_beta"] == pytest.approx((b**2) / (a**2), rel=1e-13)
        assert r_ref["w020_trace"] == pytest.approx(a * b * (a**2 + b**2) / 12.0, rel=1e-13)
        assert r_ref["w020_trace_ratio"] == pytest.approx((a**2 + b**2) / 12.0, rel=1e-13)
        assert r_ref["w102_beta"] == pytest.approx(b / a, rel=1e-13)
        assert r_ref["w102_trace"] == pytest.approx(r_ref["w100"], rel=1e-13)
        assert r_ref["w220_beta"] == pytest.approx((b / a) ** 2, rel=1e-13)
        assert r_ref["w220_trace_ratio"] == pytest.approx(0.25 * (a**2 + b**2), rel=1e-13)
        assert r_ref["centroid_offset_10"] == pytest.approx(0.0, abs=1e-14)
        assert r_ref["centroid_offset_20"] == pytest.approx(0.0, abs=1e-14)
        assert r_ref["w020_w102_angle"] == pytest.approx(0.0, abs=1e-13)
        assert r_ref["w020_w102_align"] == pytest.approx(1.0, abs=1e-13)

        # Rotate rectangle by 37 deg -> alignment angle still 0, align still 1, betas unchanged
        th = np.deg2rad(37.0)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        r_rot = imt_polygon(rect @ rot.T, compute="all", center="reference_centroid")
        assert r_rot["w020_beta"] == pytest.approx(r_ref["w020_beta"], rel=1e-12)
        assert r_rot["w120_beta"] == pytest.approx(r_ref["w120_beta"], rel=1e-12)
        assert r_rot["w220_beta"] == pytest.approx(r_ref["w220_beta"], rel=1e-12)
        assert r_rot["w020_w102_angle"] == pytest.approx(0.0, abs=1e-12)
        assert r_rot["w020_w102_align"] == pytest.approx(1.0, abs=1e-12)

        # Explicit center at c_exp zeroes vectors and matches central tensors
        r_exp = imt_polygon(rect, compute="moments", center=c_exp)
        assert np.allclose(r_exp["w010"], 0.0, atol=1e-13)
        assert np.allclose(r_exp["w020"], r_ref["w020"], atol=1e-13)

    def test_2d_3d_all_ten_tensors_crosscheck(self):
        cases = [
            ([[0.0, 0.0], [3.5, 0.0], [3.5, 1.2], [0.0, 1.2]], 2.0),
            ([[10.0, -4.0], [12.4, -3.3], [13.1, -1.7], [11.2, -1.0], [9.6, -2.5]], 1.7),
        ]
        for verts_2d, h in cases:
            r2 = imt_polygon(verts_2d, compute="all", center=None)
            v3, f3 = _extrude_convex_polygon_ccw(verts_2d, h)
            r3 = pk.minkowski_tensors(v3, f3, center=None, compute="standard")

            assert r3["w000"] == pytest.approx(h * r2["w000"], rel=1e-12)
            assert np.allclose(r3["w010"][:2], h * r2["w010"], rtol=1e-12, atol=1e-12)
            assert np.allclose(r3["w020"][:2, :2], h * r2["w020"], rtol=1e-12, atol=1e-12)

            assert (3.0 * r3["w100"] - 2.0 * r2["w000"]) / (2.0 * h) == pytest.approx(r2["w100"], rel=1e-12)
            assert np.allclose(
                (3.0 * r3["w110"][:2] - 2.0 * r2["w010"]) / (2.0 * h),
                r2["w110"], rtol=1e-12, atol=1e-12,
            )
            assert np.allclose(
                (3.0 * r3["w120"][:2, :2] - 2.0 * r2["w020"]) / (2.0 * h),
                r2["w120"], rtol=1e-12, atol=1e-12,
            )

            assert (3.0 * r3["w200"] - np.pi * r2["w100"]) / h == pytest.approx(r2["w200"], rel=1e-7, abs=1e-7)
            assert np.allclose(
                (3.0 * r3["w210"][:2] - np.pi * r2["w110"]) / h,
                r2["w210"], rtol=1e-7, atol=1e-7,
            )
            assert np.allclose(
                (3.0 * r3["w220"][:2, :2] - np.pi * r2["w120"]) / h,
                r2["w220"], rtol=1e-7, atol=1e-7,
            )

            assert np.allclose(
                (3.0 / (2.0 * h)) * r3["w102"][:2, :2],
                r2["w102"], rtol=1e-12, atol=1e-12,
            )

    def test_far_translation_precision_and_zero_euler_ring_fallback(self):
        v = _CONCAVE_VERTS
        base = imt_polygon(v, compute="all", center="reference_centroid")
        far = imt_polygon(v + np.array([1e7, -2e7]), compute="all", center="reference_centroid")
        for k in (
            "w020", "w120", "w220", "w102",
            "w020_beta", "w120_beta", "w220_beta",
            "centroid_offset_10", "centroid_offset_20", "centroid_offset_21",
            "w020_w102_angle", "w020_w102_align",
            "total_abs_curvature", "ruffling_index",
            "chirality", "chirality_index",
        ):
            assert np.allclose(far[k], base[k], rtol=1e-11, atol=1e-11)

        # Ring with euler=0 -> w200=0 -> w220_trace_ratio is NaN and w220 falls back cleanly
        yy, xx = np.ogrid[:36, :36]
        ring = (((yy - 18) ** 2 + (xx - 18) ** 2 <= 12 ** 2) & ((yy - 18) ** 2 + (xx - 18) ** 2 >= 5 ** 2)).astype(float)
        rr = imt_image(ring, boundary=0.0, compute="all")
        assert rr["euler"] == 0.0
        assert rr["w200"] == 0.0
        assert np.all(np.isfinite(rr["w220"]))
        assert np.isnan(rr["w220_trace_ratio"])
        # Symmetric ring has alignment NaN (isotropic)
        assert np.isnan(rr["w020_w102_angle"])

    def test_label_image_crop_pad_backshift_exact(self):
        lbl = np.zeros((40, 50), dtype=np.int32)
        lbl[0:8, 0:10] = 3  # border touching
        yy, xx = np.ogrid[:40, :50]
        lbl[((yy - 25) ** 2 + (xx - 34) ** 2 <= 7 ** 2)] = 9

        for pad in (True, False):
            for xy_order in (False, True):
                for center in ("reference_centroid", "centroid_area", None, [12.0, -5.0]):
                    spacing = (1.4, 0.7)
                    res_lbl = imt_label_image(
                        lbl, spacing=spacing, pad=pad, xy_order=xy_order,
                        compute="all", center=center,
                    )
                    for lab in (3, 9):
                        res_full = imt_image(
                            (lbl == lab).astype(np.float64),
                            threshold=0.5,
                            spacing=spacing,
                            boundary=0.0 if pad else None,
                            xy_order=xy_order,
                            compute="all",
                            center=center,
                        )
                        for k in res_full:
                            assert np.allclose(res_lbl[lab][k], res_full[k], rtol=1e-12, atol=1e-12, equal_nan=True), (
                                f"mismatch key={k} pad={pad} xy={xy_order} center={center}"
                            )

    def test_image_border_closure_additivity_and_xy_order(self):
        rng = np.random.default_rng(77)
        img_rc = rng.uniform(size=(18, 26))
        sy, sx = 2.1, 0.9

        for boundary in (None, 0.0, "periodic"):
            for analyze in ("white", "black"):
                res_rc = imt_image(
                    img_rc, threshold=0.45, spacing=(sy, sx), boundary=boundary,
                    analyze=analyze, xy_order=False, compute="all", center=None,
                )
                res_xy = imt_image(
                    img_rc.T, threshold=0.45, spacing=(sx, sy), boundary=boundary,
                    analyze=analyze, xy_order=True, compute="all", center=None,
                )
                for k in res_rc:
                    assert np.allclose(res_rc[k], res_xy[k], rtol=1e-12, atol=1e-12, equal_nan=True), (
                        f"xy_order mismatch on key={k}, boundary={boundary}, analyze={analyze}"
                    )

        # Complementary area & w010/w020 sum to full domain integral on boundary=None
        w = imt_image(img_rc, threshold=0.4, spacing=(sy, sx), boundary=None, analyze="white", compute="moments", center=None)
        b = imt_image(img_rc, threshold=0.4, spacing=(sy, sx), boundary=None, analyze="black", compute="moments", center=None)
        full = imt_image(np.ones_like(img_rc), threshold=0.5, spacing=(sy, sx), boundary=None, compute="moments", center=None)
        assert w["w000"] + b["w000"] == pytest.approx(full["w000"], rel=1e-13)
        assert np.allclose(w["w010"] + b["w010"], full["w010"], rtol=1e-13, atol=1e-13)
        assert np.allclose(w["w020"] + b["w020"], full["w020"], rtol=1e-13, atol=1e-13)


class TestCurvatureAndBispectrum:
    def test_curvature_imt_convex_vs_concave_and_covariance(self):
        # Any convex polygon has psi_curv[s >= 1] == 0 and ruffling_index == 0
        pent = [[0.0, 0.0], [2.4, 0.7], [3.1, 2.3], [1.2, 3.0], [-0.4, 1.5]]
        rp = imt_polygon(pent, compute="curvature")
        assert rp["total_abs_curvature"] == pytest.approx(2.0 * np.pi, rel=1e-14)
        assert rp["ruffling_index"] == pytest.approx(0.0, abs=1e-14)
        assert np.all(np.abs(rp["psi_curv"][1:]) < 1e-13)

        # Non-convex polygon has ruffling_index > 0 and non-zero psi_curv[s >= 1]
        v = _CONCAVE_VERTS
        rc = imt_polygon(v, compute="all")
        assert rc["ruffling_index"] > 0.1
        assert np.max(np.abs(rc["psi_curv"][1:])) > 0.1

        # Exact SO(2) covariance and scale invariance
        th = 0.85
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        r_rot = imt_polygon(v @ rot.T, compute="all")
        orders = np.arange(13)
        assert np.allclose(r_rot["psi_curv"], rc["psi_curv"] * np.exp(1j * orders * th), atol=1e-13)
        assert r_rot["ruffling_index"] == pytest.approx(rc["ruffling_index"], rel=1e-13)

        r_scaled = imt_polygon(v * 4.2, compute="all")
        assert np.allclose(r_scaled["psi_curv"], rc["psi_curv"], atol=1e-13)
        assert r_scaled["ruffling_index"] == pytest.approx(rc["ruffling_index"], rel=1e-13)

    def test_exact_threshold_zero_length_segment_contraction(self):
        # Corner vertex equals threshold=0.5 exactly -> produces zero-length segment
        img = np.array([
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ], dtype=float)
        res = imt_image(img, threshold=0.5, boundary=None, compute="all")
        assert res["euler"] == pytest.approx(1.0)
        assert res["total_abs_curvature"] == pytest.approx(2.0 * np.pi, abs=1e-12)
        assert res["ruffling_index"] == pytest.approx(0.0, abs=1e-12)

    def test_selective_bispectrum_invariance_and_chirality(self):
        v = _CONCAVE_VERTS
        base = imt_polygon(v, compute="all")
        assert base["bispectrum"].shape == (9,)
        assert base["bispectrum_curv"].shape == (11,)

        # Rotation + translation + scaling invariance
        th = 1.23
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        trans_rot_scale = imt_polygon((v @ rot.T) * 2.7 + np.array([-40.0, 85.0]), compute="all")
        for k in (
            "bispectrum",
            "bispectrum_even_odd",
            "bispectrum_centroid",
            "bispectrum_centroid_odd",
            "bispectrum_curv",
            "bispectrum_w020",
            "chirality",
            "chirality_index",
        ):
            assert np.allclose(trans_rot_scale[k], base[k], rtol=1e-12, atol=1e-12)

        # Reflection flips imaginary parts and chirality, preserves real parts and chirality_index
        v_refl = np.column_stack([v[:, 0], -v[:, 1]])
        refl = imt_polygon(v_refl, ensure_ccw=True, compute="all")
        for k in (
            "bispectrum",
            "bispectrum_even_odd",
            "bispectrum_centroid",
            "bispectrum_centroid_odd",
            "bispectrum_curv",
            "bispectrum_w020",
        ):
            assert np.allclose(np.real(refl[k]), np.real(base[k]), rtol=1e-12, atol=1e-12)
            assert np.allclose(np.imag(refl[k]), -np.imag(base[k]), rtol=1e-12, atol=1e-12)
        assert refl["chirality"] == pytest.approx(-base["chirality"], rel=1e-12)
        assert refl["chirality_index"] == pytest.approx(base["chirality_index"], rel=1e-12)
        assert base["chirality_index"] > 1e-4

        # Achiral asymmetric kite (symmetric across x-axis) -> zero chirality, non-zero real bispectrum
        kite = [[2.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        rk = imt_polygon(kite, compute="all")
        assert abs(rk["chirality"]) < 1e-14
        assert rk["chirality_index"] < 1e-14
        assert abs(rk["bispectrum_even_odd"].real) > 0.0 or np.max(np.abs(rk["bispectrum"].real)) > 0.0

        # Chiral F-polyomino image: centroid & w020 couplings capture lattice chirality;
        # smooth grayscale F-polyomino breaks 45-deg quantization and shows nonzero pure-normal chirality.
        from scipy.ndimage import gaussian_filter
        f_img = np.pad(_chiral_f_polyomino(), 4, mode="constant")
        rf_bin = imt_image(f_img, boundary=0.0, compute="all")
        rf_bin_mir = imt_image(np.fliplr(f_img), boundary=0.0, compute="all")
        assert rf_bin_mir["bispectrum_centroid"].imag == pytest.approx(
            -rf_bin["bispectrum_centroid"].imag, rel=1e-12, abs=1e-13
        )
        assert rf_bin_mir["bispectrum_w020"].imag == pytest.approx(
            -rf_bin["bispectrum_w020"].imag, rel=1e-12, abs=1e-13
        )

        f_smooth = gaussian_filter(f_img, sigma=0.9)
        rf = imt_image(f_smooth, threshold=0.35, boundary=0.0, compute="all")
        rf_mir = imt_image(np.fliplr(f_smooth), threshold=0.35, boundary=0.0, compute="all")
        assert abs(rf["chirality"]) > 1e-4
        assert rf_mir["chirality"] == pytest.approx(-rf["chirality"], rel=1e-12)


class TestMultiThresholdAndPointPatternAll:
    def test_multithreshold_compute_all_and_empty(self):
        img = _mock_image_xy()
        res = imt_image(img, threshold=[0.1, 0.5], xy_order=True, compute="all")
        assert res["area"].shape == (2,)
        assert res["euler"].shape == (2,)
        assert res["num_components"].dtype == np.int64
        assert res["w020"].shape == (2, 2, 2)
        assert res["w020_eigvecs"].shape == (2, 2, 2)
        assert res["bispectrum"].shape == (2, 9)

        empty = imt_image(img, threshold=[], max_s=6, compute="all")
        assert empty["euler"].shape == (0,)
        assert empty["w020"].shape == (0, 2, 2)
        assert empty["bispectrum"].shape == (0, 3)

    def test_pointpattern_compute_all_periodic_and_open(self):
        xs, ys = np.meshgrid(np.arange(4, dtype=float), np.arange(4, dtype=float))
        seeds = np.column_stack([xs.ravel(), ys.ravel()])
        res_open = imt_pointpattern(seeds, compute="all")
        assert res_open["w020"].shape == (16, 2, 2)
        assert np.all(np.isnan(res_open["euler"][seeds[:, 0] == 0]))
        interior = (seeds[:, 0] > 0) & (seeds[:, 0] < 3) & (seeds[:, 1] > 0) & (seeds[:, 1] < 3)
        assert np.allclose(res_open["euler"][interior], 1.0)
        assert np.allclose(res_open["w020_beta"][interior], 1.0)
        assert np.allclose(res_open["ruffling_index"][interior], 0.0, atol=1e-13)

        rng = np.random.default_rng(19)
        pts = rng.uniform(0.0, 5.0, size=(20, 2))
        res_per = imt_pointpattern(pts, box=5.0, max_s=6, compute="all")
        assert np.allclose(res_per["euler"], 1.0)
        assert np.allclose(res_per["w102_trace"], res_per["w100"], rtol=1e-13)
        assert np.all(np.isfinite(res_per["bispectrum"]))

        # Empty and small N < 4 edge cases
        res_small = imt_pointpattern([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], max_s=6, compute="all")
        assert res_small["w020"].shape == (3, 2, 2)
        assert np.all(np.isnan(res_small["euler"]))


class TestBatch1CoreFixes:
    def test_centroid_area_isolated_beta_and_eccentric_ring_w220(self):
        sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        assert imt_polygon(sq, compute=["w120_beta"], center="centroid_area")["w120_beta"] == pytest.approx(1.0)
        assert imt_polygon(sq, compute=["w220_beta"], center="centroid_area")["w220_beta"] == pytest.approx(1.0)

        # L-shape image & label image (single-pass path for w120_beta)
        l_mask = np.zeros((10, 10), dtype=np.int32)
        l_mask[2:8, 2:4] = 1
        l_mask[6:8, 2:7] = 1
        for k in ("w120_beta", "w220_beta"):
            r_img = imt_image(l_mask.astype(float), compute=[k], center="centroid_area")
            r_img_all = imt_image(l_mask.astype(float), compute="all", center="centroid_area")
            assert r_img[k] == pytest.approx(r_img_all[k], rel=1e-13)

        r_lbl = imt_label_image(l_mask, compute=["w120_beta"], center="centroid_area")[1]
        r_lbl_all = imt_label_image(l_mask, compute="all", center="centroid_area")[1]
        assert r_lbl["w120_beta"] == pytest.approx(r_lbl_all["w120_beta"], rel=1e-13)

        r_pp = imt_pointpattern(
            [[1.0, 1.0], [3.0, 1.0], [1.0, 3.0], [3.0, 3.0]],
            box=4.0,
            compute=["w120_beta"],
            center="centroid_area",
        )
        assert np.allclose(r_pp["w120_beta"], 1.0, atol=1e-13)

        # Eccentric ring (w200 == 0, w210 != 0) falls back to c0_loc under reference_centroid
        yy, xx = np.ogrid[:36, :36]
        ring = (
            ((yy - 18) ** 2 + (xx - 18) ** 2 <= 12 ** 2)
            & ((yy - 22) ** 2 + (xx - 18) ** 2 >= 4 ** 2)
        ).astype(np.float64)
        r_sub = imt_image(ring, compute=["w220", "w220_beta"], center="reference_centroid")
        r_all = imt_image(ring, compute="all", center="reference_centroid")
        assert r_all["w200"] == 0.0
        assert np.allclose(r_sub["w220"], r_all["w220"], rtol=1e-13, atol=1e-13)
        assert r_sub["w220_beta"] == pytest.approx(r_all["w220_beta"], rel=1e-13)

    def test_small_scale_invariance_and_open_boundary_curvature_symmetry(self):
        base_rect = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.3], [0.0, 0.3]])
        r_ref = imt_polygon(base_rect, compute="all")
        for scale in (1e-4, 1e-7):
            r_sc = imt_polygon(base_rect * scale, compute="all")
            for k in ("w020_beta", "w120_beta", "w220_beta", "w020_w102_angle", "w020_w102_align"):
                assert r_sc[k] == pytest.approx(r_ref[k], rel=1e-12, abs=1e-12)
            assert r_sc["bispectrum_w020"] == pytest.approx(r_ref["bispectrum_w020"], rel=1e-12, abs=1e-12)
            assert np.allclose(r_sc["w020"], r_ref["w020"] * (scale ** 4), rtol=1e-12)

        rect_img = np.zeros((16, 16), dtype=np.float64)
        rect_img[4:12, 5:10] = 1.0
        r_img1 = imt_image(rect_img, spacing=(1.0, 1.0), compute="all")
        r_img_small = imt_image(rect_img, spacing=(1e-4, 1e-4), compute="all")
        for k in ("w020_beta", "w120_beta", "w220_beta", "w020_w102_align"):
            assert r_img_small[k] == pytest.approx(r_img1[k], rel=1e-12, abs=1e-12)

        # Open border-touching symmetric image must preserve x <-> y symmetry in w210 and w220
        sym = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
        r_sym = imt_image(sym, threshold=0.5, boundary=None, compute=["w200", "w210", "w220"], center=None)
        assert r_sym["w210"][0] == pytest.approx(r_sym["w210"][1], abs=1e-14)
        assert r_sym["w220"][0, 0] == pytest.approx(r_sym["w220"][1, 1], abs=1e-14)

