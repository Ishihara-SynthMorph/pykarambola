"""Tests for Wave 3A: Euclidean SDF & quantile filtrations, orientational order fields,
ROI/Laguerre Voronoi tessellations, steerable SO(2) tissue GNN features, and
cross-compartment morphometry invariants.
"""

import numpy as np
import pytest

import pykarambola as pk
from pykarambola.imt2d import (
    clip_polygon_convex,
    cross_compartment_invariants,
    imt_pointpattern,
    imt_quantile_filtration,
    imt_sdf_filtration,
    orientational_order_field,
    tissue_gnn_features,
    tissue_order_parameters,
    voronoi_laguerre_cells,
)


def _disk_mask(shape=(80, 80), center=(40.0, 40.0), radius=22.0):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2


def _ellipse_mask(shape, center, rx, ry, angle=0.0):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    dx = xx - center[1]
    dy = yy - center[0]
    c = np.cos(angle)
    s = np.sin(angle)
    xr = c * dx + s * dy
    yr = -s * dx + c * dy
    return (xr / rx) ** 2 + (yr / ry) ** 2 <= 1.0


def _rot2d(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


class TestImtSdfFiltration:
    def test_convex_disk_steiner_zero_and_analytic_erosion_auc(self):
        disk = _disk_mask(shape=(96, 96), center=(48.0, 48.0), radius=24.0)
        res = imt_sdf_filtration(disk, max_s=6, summarize=True, return_format="arrays")
        assert res["label"].tolist() == [1]
        assert res["area"][0] == pytest.approx(np.pi * 24.0 ** 2, rel=0.03)
        assert res["isoper"][0] == pytest.approx(1.0, abs=0.025)
        assert res["euler_0"][0] == pytest.approx(1.0)
        assert res["inradius_ratio"][0] == pytest.approx(1.0, abs=0.04)
        # Steiner theorem: residuals vanish for a convex disk
        assert abs(res["steiner_area_auc"][0]) < 0.015
        assert abs(res["steiner_perim_auc"][0]) < 0.015
        assert abs(res["steiner_area_min"][0]) < 0.04
        # Analytic erosion AUC int_0^1 (1 - u)^2 du = 1/3 (trapezoid at step 0.2 -> ~0.34)
        assert abs(res["erosion_area_auc"][0] - 1.0 / 3.0) < 0.03
        assert res["ecc_total_variation"][0] == pytest.approx(0.0)
        # Ensure explicit bispectrum columns are populated cleanly
        for k in ("bispectrum_2_re", "bispectrum_4_im", "bispectrum_even_odd_re", "chirality", "chirality_index"):
            assert k in res
            assert np.isfinite(res[k][0])
        assert "bispectrum_5_re" not in res

    def test_concave_c_shape_dumbbell_pinchoff_and_ring_closure(self):
        # 1) C-shape / U-channel has deep concavity -> negative Steiner residuals
        c_shape = np.zeros((80, 80), dtype=np.int32)
        c_shape[14:66, 14:64] = 1
        c_shape[35:45, 24:64] = 0  # narrow concave bay that closes under dilation

        # 2) Dumbbell: two wide blobs joined by thin neck -> splits to 2 components under erosion
        db = _disk_mask((90, 120), (45.0, 32.0), 20.0) | _disk_mask((90, 120), (45.0, 88.0), 20.0)
        yy, xx = np.ogrid[:90, :120]
        db |= (np.abs(yy - 45.0) <= 3.0) & (xx >= 32) & (xx <= 88)

        # 3) Ring / annulus: hole closes under dilation (chi: 0 -> 1)
        ring = _disk_mask((80, 80), (40.0, 40.0), 22.0) & ~_disk_mask((80, 80), (40.0, 40.0), 6.0)

        res_c = imt_sdf_filtration(c_shape, summarize=True, return_format="dict")[1]
        assert res_c["steiner_area_min"] < -0.05
        assert res_c["steiner_area_auc"] < -0.015
        assert res_c["steiner_perim_min"] < -0.05

        res_db = imt_sdf_filtration(db, summarize=True, return_format="dict")[1]
        assert res_db["ecc_max"] >= 2.0
        assert res_db["ecc_total_variation"] >= 1.0
        assert res_db["inradius_ratio"] < 0.85

        res_ring = imt_sdf_filtration(ring.astype(np.int32), summarize=True, return_format="dict")[1]
        assert res_ring["euler_0"] == pytest.approx(0.0)
        assert res_ring["ecc_max"] >= 1.0
        assert res_ring["ecc_total_variation"] >= 1.0

    def test_e2_and_scale_invariance(self):
        base = np.zeros((64, 64), dtype=np.int32)
        base[16:48, 12:34] = 1
        base[24:40, 28:52] = 1  # L/T asymmetric shape

        shifted = np.pad(base, ((12, 4), (7, 15)))
        rot90 = np.rot90(base, k=1)
        flipped = np.fliplr(base)

        r0 = imt_sdf_filtration(base, spacing=(1.0, 1.0), return_format="arrays")
        r_tr = imt_sdf_filtration(shifted, spacing=(1.0, 1.0), return_format="arrays")
        r_rot = imt_sdf_filtration(rot90, spacing=(1.0, 1.0), return_format="arrays")
        r_flip = imt_sdf_filtration(flipped, spacing=(1.0, 1.0), return_format="arrays")
        r_sc = imt_sdf_filtration(base, spacing=(2.7, 2.7), return_format="arrays")

        inv_keys = [
            "isoper", "euler_0", "w102_beta", "w020_beta", "inradius_ratio",
            "steiner_area_auc", "steiner_perim_auc", "erosion_area_auc",
            "ecc_total_variation", "ecc_min", "ecc_max",
            "q_2", "q_3", "q_4", "q_5", "q_6",
        ]
        for k in inv_keys:
            assert r_tr[k][0] == pytest.approx(r0[k][0], abs=1e-12)
            assert r_rot[k][0] == pytest.approx(r0[k][0], abs=1e-12)
            assert r_flip[k][0] == pytest.approx(r0[k][0], abs=1e-12)
            assert r_sc[k][0] == pytest.approx(r0[k][0], abs=1e-12)

        assert r_sc["area"][0] == pytest.approx(r0["area"][0] * (2.7 ** 2), rel=1e-12)
        assert r_sc["perimeter"][0] == pytest.approx(r0["perimeter"][0] * 2.7, rel=1e-12)
        assert r_sc["inradius"][0] == pytest.approx(r0["inradius"][0] * 2.7, rel=1e-12)
        # Chirality flips sign under reflection
        assert r_flip["chirality"][0] == pytest.approx(-r0["chirality"][0], abs=1e-12)

    def test_multilabel_formats_curves_empty_and_parallel(self):
        lbl = np.zeros((72, 84), dtype=np.int32)
        lbl[10:34, 10:34] = 5   # touching nothing, near border
        lbl[10:34, 34:58] = 10  # touches label 5 along col 34
        lbl[40:64, 42:72] = -2  # negative label ID

        arr_res = imt_sdf_filtration(lbl, max_s=2, summarize=True, return_format="arrays", n_jobs=1)
        arr_par = imt_sdf_filtration(lbl, max_s=2, summarize=True, return_format="arrays", n_jobs=2)
        tab_res = imt_sdf_filtration(lbl, max_s=2, summarize=True, return_format="table")
        dict_res = imt_sdf_filtration(lbl, max_s=2, summarize=True, return_format="dict")

        assert arr_res["label"].tolist() == [-2, 5, 10]
        assert set(tab_res.dtype.names) == set(arr_res.keys())
        for k in arr_res:
            assert np.allclose(arr_par[k], arr_res[k], equal_nan=True)
            assert np.allclose(tab_res[k], arr_res[k], equal_nan=True)
        assert sorted(dict_res.keys()) == [-2, 5, 10]

        # summarize=False for arrays, dict, table (including max_s=2 edge case)
        c_arr = imt_sdf_filtration(lbl, max_s=2, summarize=False, return_format="arrays")
        c_tab = imt_sdf_filtration(lbl, max_s=2, summarize=False, return_format="table")
        c_dict = imt_sdf_filtration(lbl, max_s=2, summarize=False, return_format="dict")
        n_t = len(c_arr["radii_norm"])
        assert c_arr["area"].shape == (3, n_t)
        assert c_tab.shape == (3 * n_t,)
        for idx_l, lab in enumerate([-2, 5, 10]):
            assert np.allclose(c_dict[lab]["area"], c_arr["area"][idx_l], equal_nan=True)
            sub_tab = c_tab[c_tab["label"] == lab]
            assert np.allclose(sub_tab["area"], c_arr["area"][idx_l], equal_nan=True)

        # autolabel=True splits touching/non-zero regions
        auto_res = imt_sdf_filtration(lbl != 0, autolabel=True, connectivity=1, return_format="arrays")
        assert len(auto_res["label"]) == 2  # {5, 10} merge across col 34; -2 is separate

        # Empty label image preserves exact schema for summarize=True and False
        empty = np.zeros((24, 24), dtype=np.int32)
        e_arr = imt_sdf_filtration(empty, max_s=2, summarize=True, return_format="arrays")
        e_tab = imt_sdf_filtration(empty, max_s=2, summarize=True, return_format="table")
        assert e_arr.keys() == arr_res.keys()
        assert all(v.shape == (0,) for v in e_arr.values())
        assert e_tab.dtype == tab_res.dtype
        assert e_tab.shape == (0,)

        ec_arr = imt_sdf_filtration(empty, max_s=2, summarize=False, return_format="arrays")
        ec_tab = imt_sdf_filtration(empty, max_s=2, summarize=False, return_format="table")
        assert ec_arr["area"].shape == (0, n_t)
        assert ec_tab.shape == (0,)
        assert ec_tab.dtype == c_tab.dtype

    def test_continuous_probability_and_analytic_sdf_inputs(self):
        yy, xx = np.ogrid[:80, :80]
        r = np.hypot(yy - 40.0, xx - 40.0)
        sdf_analytic = 20.0 - r  # exact linear signed distance
        prob_smooth = 1.0 / (1.0 + np.exp(-sdf_analytic / 1.5))

        res_sdf_phys = imt_sdf_filtration(
            sdf_analytic,
            radii=(-4.0, -2.0, 0.0, 4.0, 8.0),
            normalize=None,
            summarize=False,
            return_format="dict",
        )
        assert res_sdf_phys["area"][2] == pytest.approx(np.pi * 20.0 ** 2, rel=0.01)
        assert np.allclose(res_sdf_phys["steiner_area"][:2], 0.0, atol=0.01)

        tab_sdf = imt_sdf_filtration(
            sdf_analytic, radii=(-2.0, 0.0, 2.0), normalize=None, summarize=False, return_format="table"
        )
        assert tab_sdf.shape == (3,)
        assert "label" not in tab_sdf.dtype.names

        res_prob = imt_sdf_filtration(prob_smooth, normalize="auto", summarize=True, return_format="arrays")
        assert res_prob["area"][0] == pytest.approx(np.pi * 20.0 ** 2, rel=0.02)
        assert res_prob["inradius_ratio"][0] == pytest.approx(1.0, abs=0.05)
        assert abs(res_prob["steiner_area_auc"][0]) < 0.02


class TestImtQuantileFiltration:
    def test_gaussian_blob_with_and_without_mask(self):
        yy, xx = np.ogrid[:64, :64]
        blob = np.exp(-((yy - 32.0) ** 2 + (xx - 30.0) ** 2) / (2.0 * 10.0 ** 2))
        roi_mask = (yy - 32.0) ** 2 + (xx - 30.0) ** 2 <= 18.0 ** 2

        res = imt_quantile_filtration(blob, mask=roi_mask, max_s=4, compute="all", summarize=True)
        assert res["area"].shape == (9,)
        assert np.all(np.diff(res["area"]) <= 0.0)
        assert np.allclose(res["w102_beta"], 1.0, atol=0.03)
        assert res["area_auc"] > 0.0
        assert np.isfinite(res["euler_total_variation"])
        assert res["quantiles"].shape == (9,)


class TestOrientationalOrderField:
    def test_horizontal_vertical_stripes_and_periodic_shift(self):
        yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
        horiz = np.sin(2.0 * np.pi * yy / 8.0)
        vert = np.sin(2.0 * np.pi * xx / 8.0)

        f_h = orientational_order_field(horiz, threshold=0.0, s=2, sigma=6.0, boundary="periodic")
        f_v = orientational_order_field(vert, threshold=0.0, s=2, sigma=6.0, boundary="periodic")

        assert np.nanmean(f_h["order"]) > 0.95
        assert np.nanmean(f_v["order"]) > 0.95
        # Horizontal stripes have director near 0; vertical stripes near +/-pi/2
        assert np.nanmean(np.abs(np.sin(f_h["director_angle"]))) < 0.05
        assert np.nanmean(np.abs(np.cos(f_v["director_angle"]))) < 0.05

        # Periodic shift invariance
        rolled = np.roll(horiz, shift=(7, -11), axis=(0, 1))
        f_r = orientational_order_field(rolled, threshold=0.0, s=2, sigma=6.0, boundary="periodic")
        expected_order = np.roll(f_h["order"], shift=(7, -11), axis=(0, 1))
        assert np.allclose(f_r["order"], expected_order, atol=1e-12, rtol=1e-12)

        # Multi-threshold output shapes
        multi = orientational_order_field(horiz, threshold=(-0.2, 0.2), s=2, sigma=4.0, boundary="periodic")
        assert multi["order"].shape == (2, 64, 64)


class TestVoronoiLaguerreAndGNN:
    def test_clip_polygon_convex_exact(self):
        sq = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
        clip = np.array([[1.0, -1.0], [3.0, -1.0], [3.0, 1.5], [1.0, 1.5]])
        inter = clip_polygon_convex(sq, clip)
        assert pk.imt_polygon(inter)["area"] == pytest.approx(1.5)

        disjoint = np.array([[5.0, 5.0], [6.0, 5.0], [6.0, 6.0], [5.0, 6.0]])
        assert clip_polygon_convex(sq, disjoint).shape == (0, 2)

    def test_roi_clipped_and_weighted_laguerre_area_conservation(self):
        rng = np.random.default_rng(42)
        roi = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [2.0, 9.0]])
        seeds = np.column_stack([rng.uniform(0.5, 9.0, size=18), rng.uniform(0.5, 7.5, size=18)])
        weights = rng.uniform(0.0, 4.0, size=18)

        # Standard Voronoi clipped to convex ROI -> no NaN border losses
        res_v = imt_pointpattern(seeds, roi=roi)
        assert np.all(np.isfinite(res_v["area"]))
        assert np.sum(res_v["area"]) == pytest.approx(pk.imt_polygon(roi)["area"], rel=1e-12)

        # Weighted Laguerre clipped to ROI
        res_lw = imt_pointpattern(seeds, roi=roi, weights=weights)
        assert np.sum(res_lw["area"]) == pytest.approx(pk.imt_polygon(roi)["area"], rel=1e-12)

        # Extreme weight swallows neighbor to exact area=0.0 while conserving box area
        pts_p = np.array([[2.0, 2.0], [3.2, 2.0], [7.5, 7.0], [2.0, 7.5], [7.5, 2.5]])
        w_dom = np.array([15.0, -2.0, 0.0, 0.0, 0.0])
        res_dom = imt_pointpattern(pts_p, box=(10.0, 10.0), weights=w_dom)
        assert res_dom["area"][0] > res_dom["area"][1]
        assert res_dom["area"][1] == pytest.approx(0.0, abs=1e-12)
        assert np.sum(res_dom["area"]) == pytest.approx(100.0, rel=1e-12)

        # Open weighted Laguerre interior cells match ROI-clipped cells when ROI contains them
        grid_x, grid_y = np.meshgrid(np.linspace(1.0, 9.0, 5), np.linspace(1.0, 7.0, 5))
        g_pts = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        g_w = 0.25 * np.sin(g_pts[:, 0])
        big_roi = np.array([[-10.0, -10.0], [20.0, -10.0], [20.0, 20.0], [-10.0, 20.0]])
        open_lag = imt_pointpattern(g_pts, weights=g_w)
        clip_lag = imt_pointpattern(g_pts, roi=big_roi, weights=g_w)
        interior = np.isfinite(open_lag["area"])
        assert np.count_nonzero(interior) >= 4
        assert np.allclose(open_lag["area"][interior], clip_lag["area"][interior], rtol=1e-10)

    def test_hex_lattice_order_parameters_and_so2_gnn_equivariance(self):
        # Periodic regular triangular lattice (6-fold Voronoi hexagons)
        nx, ny = 6, 6
        a = 1.0
        dx = a
        dy = np.sqrt(3.0) * a / 2.0
        lx, ly = nx * dx, ny * dy
        pts = []
        for j in range(ny):
            shift = 0.5 * a if (j % 2 == 1) else 0.0
            for i in range(nx):
                pts.append([(i * dx + shift) % lx, j * dy])
        pts = np.asarray(pts, dtype=np.float64)

        top = tissue_order_parameters(pts, box=(lx, ly), orders=(2, 6), max_s=6)
        assert top["mean_q_bond_6"] == pytest.approx(1.0, abs=1e-12)
        assert top["global_psi_bond_6"] == pytest.approx(1.0, abs=1e-12)
        assert top["mean_q_neighbor_6"] == pytest.approx(1.0, abs=1e-12)
        assert top["mean_w102_beta"] == pytest.approx(1.0, abs=1e-12)

        # SO(2) equivariance of tissue_gnn_features under arbitrary rotation theta
        rng = np.random.default_rng(7)
        pts_irreg = rng.uniform(-3.0, 3.0, size=(20, 2))
        w_irreg = rng.uniform(-0.2, 0.4, size=20)
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        roi = 6.0 * np.column_stack([np.cos(angles), np.sin(angles)])

        theta = 0.64577  # ~37 deg
        r_mat = _rot2d(theta)
        pts_rot = pts_irreg @ r_mat.T
        roi_rot = roi @ r_mat.T

        g0 = tissue_gnn_features(pts_irreg, roi=roi, weights=w_irreg, max_s=6, orders=(2, 6))
        g1 = tissue_gnn_features(pts_rot, roi=roi_rot, weights=w_irreg, max_s=6, orders=(2, 6))

        assert np.array_equal(g0["edge_index"], g1["edge_index"])
        assert np.allclose(g1["node_scalars"], g0["node_scalars"], atol=1e-10, equal_nan=True)
        assert np.allclose(g1["edge_dist"], g0["edge_dist"], atol=1e-10)
        assert np.allclose(g1["edge_shared_length"], g0["edge_shared_length"], atol=1e-10)
        assert np.allclose(g1["edge_vec"], g0["edge_vec"] @ r_mat.T, atol=1e-10)

        for idx, s in enumerate(g0["irrep_orders"]):
            rs = _rot2d(float(s) * theta)
            expected_irrep = g0["node_irreps"][:, idx, :] @ rs.T
            assert np.allclose(g1["node_irreps"][:, idx, :], expected_irrep, atol=1e-10, equal_nan=True)


class TestCrossCompartmentInvariants:
    def test_aligned_perpendicular_offset_and_e2_invariance(self):
        h, w = 110, 120
        cell = np.zeros((h, w), dtype=np.int32)
        nuc = np.zeros((h, w), dtype=np.int32)

        # Label 1: concentric horizontally aligned inner & outer ellipses
        cell[_ellipse_mask((h, w), (35.0, 38.0), rx=22.0, ry=10.0, angle=0.2)] = 1
        nuc[_ellipse_mask((h, w), (35.0, 38.0), rx=11.0, ry=5.0, angle=0.2)] = 1

        # Label 2: perpendicular nucleus + offset along cell long axis
        cell[_ellipse_mask((h, w), (75.0, 75.0), rx=24.0, ry=11.0, angle=0.0)] = 2
        nuc[_ellipse_mask((h, w), (75.0, 82.0), rx=4.5, ry=8.5, angle=0.0)] = 2

        # Unmatched labels (should be cleanly excluded)
        cell[5:12, 95:105] = 99
        nuc[5:12, 80:88] = 88

        res = cross_compartment_invariants(nuc, cell, spacing=(1.0, 1.0), smooth="gaussian")
        assert res["label"].tolist() == [1, 2]

        # Label 1 checks
        assert res["containment_fraction"][0] == pytest.approx(1.0)
        assert res["centroid_displacement"][0] < 0.02
        assert res["align_w102"][0] == pytest.approx(1.0, abs=0.01)
        assert res["align_w020"][0] == pytest.approx(1.0, abs=0.01)
        assert res["area_ratio"][0] == pytest.approx(0.25, abs=0.02)

        # Label 2 checks (perpendicular + offset along long x axis)
        assert res["align_w102"][1] == pytest.approx(-1.0, abs=0.02)
        assert res["align_w020"][1] == pytest.approx(-1.0, abs=0.02)
        assert res["displacement_axis_align"][1] == pytest.approx(1.0, abs=0.02)
        assert res["centroid_displacement_phys"][1] == pytest.approx(7.0, abs=0.25)

        # E(2) invariance under translation, 90-deg rotation, and isotropic scaling
        nuc_rot = np.rot90(nuc, k=1)
        cell_rot = np.rot90(cell, k=1)
        res_rot = cross_compartment_invariants(nuc_rot, cell_rot, spacing=(2.5, 2.5), smooth="gaussian")
        for k in (
            "area_ratio", "perimeter_ratio", "isoper_ratio", "beta_diff",
            "centroid_displacement", "align_w102", "align_w020",
            "displacement_axis_align", "phase_coupling_2_re", "containment_fraction",
        ):
            assert np.allclose(res_rot[k], res[k], atol=1e-11, rtol=1e-11, equal_nan=True)
        assert np.allclose(
            res_rot["centroid_displacement_phys"], res["centroid_displacement_phys"] * 2.5, atol=1e-11
        )

        # Dict & table formats + empty schema
        res_dict = cross_compartment_invariants(nuc, cell, return_format="dict")
        res_tab = cross_compartment_invariants(nuc, cell, return_format="table")
        assert sorted(res_dict.keys()) == [1, 2]
        assert res_tab.shape == (2,)
        assert res_dict[1]["align_w102"] == pytest.approx(
            cross_compartment_invariants(nuc, cell, return_format="arrays")["align_w102"][0]
        )

        e_arr = cross_compartment_invariants(np.zeros((20, 20), dtype=int), np.zeros((20, 20), dtype=int))
        e_tab = cross_compartment_invariants(
            np.zeros((20, 20), dtype=int), np.zeros((20, 20), dtype=int), return_format="table"
        )
        assert e_arr.keys() == res.keys()
        assert all(v.shape == (0,) for v in e_arr.values())
        assert e_tab.dtype == res_tab.dtype and e_tab.shape == (0,)
