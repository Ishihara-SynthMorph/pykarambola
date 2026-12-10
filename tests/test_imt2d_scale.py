# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola.
# See LICENSE for the full license text.
"""
Tests for Wave 2 (#183): large-scale imt_label_image (single-pass vectorization,
columnar/tabular return_format, n_jobs parallelism, periodic boundary support,
and smooth/SDF anti-aliasing).
"""

import numpy as np
import pytest

from pykarambola import imt_image, imt_label_image


def _touching_and_sparse_labels():
    lbl = np.zeros((42, 48), dtype=np.int64)
    # Touching labels 1 and 2
    lbl[4:16, 4:14] = 1
    lbl[4:16, 14:24] = 2
    # Negative label touching border
    lbl[0:8, 30:40] = -5
    # Large sparse label with hole
    lbl[22:38, 12:34] = 100000
    lbl[27:33, 19:26] = 0
    # Diagonal pixels (saddle test)
    lbl[24, 4] = 7
    lbl[25, 5] = 7
    return lbl


class TestSinglePassEquivalence:
    @pytest.mark.parametrize("compute", [
        "imt",
        ["imt", "euler", "w000", "w100", "w200"],
        ["imt", "w010", "w020", "w020_beta", "w110", "w120", "w120_beta", "w102", "centroid_offset_10", "w020_w102_angle", "w020_w102_align"],
    ])
    def test_single_pass_matches_full_image_exact(self, compute):
        lbl = _touching_and_sparse_labels()
        for boundary in (0.0, None, "periodic"):
            for xy_order in (False, True):
                for connect in ("white", "black"):
                    for method in ("interpolated", "regular"):
                        spacing = (1.3, 0.8)
                        res = imt_label_image(
                            lbl,
                            spacing=spacing,
                            boundary=boundary,
                            method=method,
                            connect=connect,
                            xy_order=xy_order,
                            compute=compute,
                            center="reference_centroid",
                        )
                        assert sorted(res.keys()) == [-5, 1, 2, 7, 100000]
                        for lab in res:
                            ref = imt_image(
                                (lbl == lab).astype(np.float64),
                                threshold=0.5,
                                spacing=spacing,
                                boundary=boundary,
                                method=method,
                                connect=connect,
                                xy_order=xy_order,
                                compute=compute,
                                center="reference_centroid",
                            )
                            for k in ref:
                                assert np.allclose(
                                    res[lab][k], ref[k], rtol=1e-12, atol=1e-11, equal_nan=True
                                ), (
                                    f"mismatch lab={lab} key={k} boundary={boundary} "
                                    f"xy={xy_order} connect={connect} method={method}"
                                )

    def test_single_pass_many_labels_100(self):
        lbl = np.zeros((100, 100), dtype=np.int32)
        idx = 1
        for r in range(10):
            for c in range(10):
                lbl[r * 10 + 1:r * 10 + 8, c * 10 + 1:c * 10 + 8] = idx
                idx += 1
        res = imt_label_image(lbl, return_format="arrays")
        assert len(res["label"]) == 100
        # 7x7 pixel square in marching squares clips 4 corners at threshold 0.5:
        # area = 49 - 4*(0.5^2 / 2) = 48.5, perimeter = 24 + 4*sqrt(0.5)
        assert np.allclose(res["area"], 48.5, atol=1e-13)
        assert np.allclose(res["perimeter"], 24.0 + 2.0 * np.sqrt(2.0), atol=1e-13)


class TestColumnarAndTableOutputs:
    def test_arrays_and_table_match_dict(self):
        lbl = _touching_and_sparse_labels()
        for compute in ("imt", "all"):
            r_dict = imt_label_image(lbl, compute=compute, return_format="dict")
            r_arr = imt_label_image(lbl, compute=compute, return_format="arrays")
            r_tab = imt_label_image(lbl, compute=compute, return_format="table")

            labels_sorted = sorted(r_dict.keys())
            assert isinstance(r_arr, dict)
            assert np.array_equal(r_arr["label"], np.array(labels_sorted, dtype=np.int64))
            assert r_tab.shape == (len(labels_sorted),)
            assert set(r_tab.dtype.names) == set(r_arr.keys())

            for col, vec in r_arr.items():
                assert isinstance(vec, np.ndarray)
                assert vec.ndim == 1
                assert vec.shape == (len(labels_sorted),)
                assert np.allclose(r_tab[col], vec, equal_nan=True)

            # Spot-check flattened values match dict values
            for i, lab in enumerate(labels_sorted):
                d = r_dict[lab]
                assert r_arr["area"][i] == pytest.approx(d["area"])
                assert r_arr["perimeter"][i] == pytest.approx(d["perimeter"])
                assert r_arr["q_2"][i] == pytest.approx(d["q"][2])
                assert r_arr["psi_2_re"][i] == pytest.approx(d["psi"][2].real)
                assert r_arr["psi_2_im"][i] == pytest.approx(d["psi"][2].imag)
                if compute == "all":
                    assert r_arr["w020_xx"][i] == pytest.approx(d["w020"][0, 0])
                    assert r_arr["w020_xy"][i] == pytest.approx(d["w020"][0, 1])
                    assert r_arr["w020_yy"][i] == pytest.approx(d["w020"][1, 1])
                    assert r_arr["w020_eigval_0"][i] == pytest.approx(d["w020_eigvals"][0])
                    assert r_arr["w020_eigvec_1_x"][i] == pytest.approx(d["w020_eigvecs"][0, 1])
                    assert r_arr["w020_eigvec_1_y"][i] == pytest.approx(d["w020_eigvecs"][1, 1])
                    assert r_arr["bispectrum_2_re"][i] == pytest.approx(d["bispectrum"][0].real)
                    assert r_arr["chirality"][i] == pytest.approx(d["chirality"])

    def test_empty_label_image_schemas(self):
        empty = np.zeros((16, 20), dtype=np.int32)
        non_empty = np.zeros((16, 20), dtype=np.int32)
        non_empty[4:10, 4:10] = 1

        for compute in ("imt", "all"):
            assert imt_label_image(empty, compute=compute, return_format="dict") == {}

            arr_e = imt_label_image(empty, compute=compute, return_format="arrays")
            arr_n = imt_label_image(non_empty, compute=compute, return_format="arrays")
            assert list(arr_e.keys()) == list(arr_n.keys())
            for col in arr_e:
                assert arr_e[col].shape == (0,)
                assert arr_e[col].dtype == arr_n[col].dtype

            tab_e = imt_label_image(empty, compute=compute, return_format="table")
            tab_n = imt_label_image(non_empty, compute=compute, return_format="table")
            assert tab_e.shape == (0,)
            assert tab_e.dtype == tab_n.dtype


class TestPeriodicAndParallel:
    def test_periodic_shift_invariance_and_autolabel(self):
        lbl = np.zeros((24, 28), dtype=np.int32)
        lbl[2:8, 2:9] = 10
        lbl[14:21, 16:25] = 20
        lbl[16:19, 18:22] = 0  # hole in 20
        rolled = np.roll(lbl, shift=(9, -7), axis=(0, 1))

        for compute in ("imt", "all"):
            base = imt_label_image(lbl, boundary="periodic", compute=compute)
            shft = imt_label_image(rolled, boundary="periodic", compute=compute)
            for lab in (10, 20):
                for k in ("area", "perimeter", "euler", "w102_beta", "psi", "q", "chirality"):
                    if k in base[lab]:
                        assert np.allclose(
                            shft[lab][k], base[lab][k], rtol=1e-12, atol=1e-12, equal_nan=True
                        )

        # Periodic autolabel merges across borders (connectivity=1 along edge)
        edge_mask = np.zeros((10, 10), dtype=bool)
        edge_mask[0:2, 2:5] = True
        edge_mask[8:10, 2:5] = True
        edge_mask[2:4, 0:2] = True
        edge_mask[2:4, 8:10] = True
        # Two disjoint wrapped strips -> 2 components under connectivity=1
        assert len(imt_label_image(edge_mask, boundary="periodic", autolabel=True, connectivity=1)) == 2

        single_strip = np.zeros((10, 10), dtype=bool)
        single_strip[0:2, 3:6] = True
        single_strip[8:10, 3:6] = True
        assert len(imt_label_image(single_strip, boundary="periodic", autolabel=True, connectivity=1)) == 1

        # Diagonal corner wrap across both x=0/9 and y=0/9: 2 comps for c=1, 1 comp for c=2
        corner_mask = np.zeros((10, 10), dtype=bool)
        corner_mask[0:2, 0:2] = True
        corner_mask[8:10, 8:10] = True
        rc1 = imt_label_image(corner_mask, boundary="periodic", autolabel=True, connectivity=1)
        rc2 = imt_label_image(corner_mask, boundary="periodic", autolabel=True, connectivity=2)
        assert len(rc1) == 2
        assert len(rc2) == 1

    def test_n_jobs_matches_sequential(self):
        lbl = _touching_and_sparse_labels()
        for smooth in (None, "gaussian", "sdf"):
            r1 = imt_label_image(lbl, compute="all", smooth=smooth, n_jobs=1, return_format="arrays")
            r2 = imt_label_image(lbl, compute="all", smooth=smooth, n_jobs=2, return_format="arrays")
            rm = imt_label_image(lbl, compute="all", smooth=smooth, n_jobs=-1, return_format="arrays")
            for k in r1:
                assert np.array_equal(r1[k], r2[k], equal_nan=True)
                assert np.array_equal(r1[k], rm[k], equal_nan=True)


class TestSmoothAntiAliasing:
    def test_disk_reduces_grid_locking_bias(self):
        yy, xx = np.ogrid[:64, :64]
        disk = (((yy - 32.3) ** 2 + (xx - 31.7) ** 2) <= 16.0 ** 2).astype(np.int32)

        raw = imt_label_image(disk, smooth=None)[1]
        gaus = imt_label_image(disk, smooth="gaussian", smooth_sigma=0.7)[1]
        gaus_f = imt_label_image(disk, smooth=0.7)[1]
        sdf = imt_label_image(disk, smooth="sdf", smooth_sigma=0.7)[1]

        # Shorthand float equals smooth='gaussian'
        for k in raw:
            assert np.allclose(gaus[k], gaus_f[k], atol=1e-14, equal_nan=True)

        # Area preserved within ~0.5% of analytic pi * 16^2
        assert gaus["area"] == pytest.approx(np.pi * 256.0, rel=0.01)
        assert sdf["area"] == pytest.approx(np.pi * 256.0, rel=0.01)

        # Binary q_8 == 1.0 grid-locking is drastically reduced
        assert raw["q"][8] > 0.9
        assert gaus["q"][8] < 0.45 * raw["q"][8]
        assert sdf["q"][8] < 0.25 * raw["q"][8]

    def test_smooth_ellipse_anisotropy_and_periodic_shift(self):
        yy, xx = np.ogrid[:64, :64]
        # Rotated 2:1 ellipse
        th = np.deg2rad(28.0)
        dy = yy - 30.0
        dx = xx - 31.0
        u = dx * np.cos(th) + dy * np.sin(th)
        v = -dx * np.sin(th) + dy * np.cos(th)
        ell = ((u / 18.0) ** 2 + (v / 9.0) ** 2 <= 1.0).astype(np.int32)

        for sm in ("gaussian", "sdf"):
            r = imt_label_image(ell, smooth=sm, compute="all")[1]
            # Area = pi * 18 * 9, w020_beta = (9/18)^2 = 0.25
            assert r["area"] == pytest.approx(np.pi * 18.0 * 9.0, rel=0.02)
            assert r["w020_beta"] == pytest.approx(0.25, abs=0.03)
            assert r["w020_w102_align"] == pytest.approx(1.0, abs=0.02)

            # Periodic shift invariance of smoothed mask crossing image boundary
            ell_roll = np.roll(ell, shift=(30, 32), axis=(0, 1))
            r_b = imt_label_image(ell, boundary="periodic", smooth=sm)[1]
            r_r = imt_label_image(ell_roll, boundary="periodic", smooth=sm)[1]
            assert r_r["area"] == pytest.approx(r_b["area"], rel=1e-12)
            assert r_r["perimeter"] == pytest.approx(r_b["perimeter"], rel=1e-12)
            assert np.allclose(r_r["psi"], r_b["psi"], rtol=1e-12, atol=1e-12)


class TestWave2Validation:
    def test_invalid_arguments_raise(self):
        lbl = np.ones((6, 6), dtype=np.int32)
        with pytest.raises(ValueError, match="return_format"):
            imt_label_image(lbl, return_format="pandas")
        with pytest.raises(ValueError, match="n_jobs"):
            imt_label_image(lbl, n_jobs=0)
        with pytest.raises(ValueError, match="n_jobs"):
            imt_label_image(lbl, n_jobs=True)
        with pytest.raises(ValueError, match="boundary"):
            imt_label_image(lbl, boundary="mirror")
        with pytest.raises(ValueError, match="boundary"):
            imt_label_image(lbl, boundary=1.0)
        with pytest.raises(ValueError, match="boundary"):
            imt_label_image(lbl, boundary=True)
        for bad_sm in ("bilateral", -0.5, 0.0, True, np.nan):
            with pytest.raises(ValueError):
                imt_label_image(lbl, smooth=bad_sm)
        with pytest.raises(ValueError):
            imt_label_image(lbl, smooth="gaussian", smooth_sigma=0.0)
        with pytest.raises(ValueError):
            imt_label_image(lbl, smooth="sdf", smooth_sigma=-0.1)


class TestBatch1LabelFixes:
    def test_regular_method_extreme_levels_match_imt_image(self):
        lbl = np.zeros((10, 10), dtype=np.int32)
        lbl[3:7, 3:7] = 1
        for lvl in (0.0, 1.0, 1.5, -0.5):
            r_imt = imt_label_image(lbl, level=lvl, method="regular", compute="imt")[1]
            r_all = imt_label_image(lbl, level=lvl, method="regular", compute="all")[1]
            ref = imt_image((lbl == 1).astype(np.float64), threshold=lvl, method="regular")
            assert r_imt["area"] == pytest.approx(ref["area"], abs=1e-13)
            assert r_imt["perimeter"] == pytest.approx(ref["perimeter"], abs=1e-13)
            assert r_all["area"] == pytest.approx(ref["area"], abs=1e-13)
            assert r_all["perimeter"] == pytest.approx(ref["perimeter"], abs=1e-13)

    def test_uint64_high_bit_labels_preserved(self):
        big1 = np.uint64((1 << 63) + 5)
        big2 = np.uint64((1 << 55) + 1)
        lbl = np.zeros((12, 12), dtype=np.uint64)
        lbl[2:5, 2:5] = big1
        lbl[7:10, 7:10] = big2

        arr = imt_label_image(lbl, return_format="arrays")
        tab = imt_label_image(lbl, return_format="table")
        dic = imt_label_image(lbl, return_format="dict")
        assert arr["label"].dtype == np.uint64
        assert set(arr["label"].tolist()) == {int(big1), int(big2)}
        assert tab["label"].dtype == np.uint64
        assert set(dic.keys()) == {int(big1), int(big2)}

