# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola.
# See LICENSE for the full license text.
"""
Tests for multi-scale gradient-harmonic 2D Irreducible Minkowski Tensors
(pykarambola.imt2d_gradient): coarea-formula convergence, E(2)/offset/contrast
invariances, unmasked ROI pooling, multi-label consistency, columnar/table
schemas, edge cases, and input validation.
"""

import warnings

import numpy as np
import pytest

import pykarambola as pk
from pykarambola import imt2d, imt_image
from pykarambola import imt2d_gradient as imt2d_grad
from pykarambola import (
    imt_gradient_label_image,
    imt_gradient_map,
    imt_gradient_multiscale,
)

_trapezoid = getattr(np, "trapezoid", None)
if _trapezoid is None:  # NumPy < 2.0
    _trapezoid = np.trapz


def _coarea_integrate_imt_image(
    image,
    thresholds,
    *,
    orders=(2, 3, 4),
    spacing=(1.0, 1.0),
    boundary=0.0,
    analyze="black",
    xy_order=False,
):
    """Integrate binary boundary IMTs over intensity thresholds via trapezoid rule."""
    max_s = max(orders)
    res = imt_image(
        image,
        threshold=thresholds,
        spacing=spacing,
        boundary=boundary,
        method="interpolated",
        analyze=analyze,
        max_s=max_s,
        xy_order=xy_order,
    )
    psi_0 = float(_trapezoid(res["psi"][:, 0].real, thresholds))
    psi = {
        s: complex(
            float(_trapezoid(res["psi"][:, s].real, thresholds)),
            float(_trapezoid(res["psi"][:, s].imag, thresholds)),
        )
        for s in orders
    }
    return psi_0, psi


class TestExportsAndBasicContracts:
    def test_exports_present(self):
        for name in (
            "imt_gradient_map",
            "imt_gradient_multiscale",
            "imt_gradient_label_image",
        ):
            assert hasattr(pk, name)
            assert hasattr(imt2d, name)
            assert name in imt2d.__all__
            assert name in imt2d_grad.__all__

    def test_gradient_map_contracts_and_pooling_parity(self):
        rng = np.random.default_rng(42)
        img = rng.normal(loc=10.0, scale=2.5, size=(36, 44))
        spacing = (1.2, 0.8)
        orders = (1, 2, 3, 4, 6)
        eps = 1e-12

        gmap = imt_gradient_map(
            img, sigma=1.5, orders=orders, spacing=spacing, boundary="reflect", eps=eps
        )
        assert set(gmap.keys()) == {"m0", "m", "gx", "gy", "sigma", "orders"}
        assert gmap["sigma"] == pytest.approx(1.5)
        assert gmap["orders"] == orders
        assert gmap["m0"].shape == img.shape
        assert gmap["m0"].dtype == np.float64
        assert np.all(gmap["m0"] >= 0.0)
        assert gmap["gx"].shape == img.shape and gmap["gx"].dtype == np.float64
        assert gmap["gy"].shape == img.shape and gmap["gy"].dtype == np.float64
        assert np.allclose(gmap["m0"], np.hypot(gmap["gx"], gmap["gy"]))

        u = (gmap["gx"] + 1j * gmap["gy"]) / (gmap["m0"] + eps)
        for s in orders:
            assert gmap["m"][s].shape == img.shape
            assert gmap["m"][s].dtype == np.complex128
            assert np.allclose(gmap["m"][s], gmap["m0"] * (u ** s), atol=1e-12, rtol=1e-12)

        ms = imt_gradient_multiscale(
            img, sigmas=(1.5,), orders=orders, spacing=spacing, boundary="reflect", eps=eps
        )
        pix_area = spacing[0] * spacing[1]
        assert ms["psi_0"][0] == pytest.approx(float(np.sum(gmap["m0"])) * pix_area, rel=1e-13)
        for s in orders:
            assert ms["psi"][s][0] == pytest.approx(
                complex(np.sum(gmap["m"][s])) * pix_area, rel=1e-13
            )

    def test_xy_order_equivalence(self):
        yy, xx = np.mgrid[:40, :52]
        img_rc = np.exp(-((xx - 24.0) ** 2 / 70.0 + (yy - 18.0) ** 2 / 35.0)) + 0.1 * np.sin(
            0.3 * xx - 0.2 * yy
        )
        labels_rc = np.zeros(img_rc.shape, dtype=np.int32)
        labels_rc[5:20, 6:22] = 1
        labels_rc[18:35, 25:46] = 2
        mask_rc = labels_rc == 1
        sp_rc = (1.3, 0.7)
        sp_xy = (0.7, 1.3)

        g_rc = imt_gradient_map(img_rc, sigma=1.4, spacing=sp_rc, xy_order=False)
        g_xy = imt_gradient_map(img_rc.T, sigma=1.4, spacing=sp_xy, xy_order=True)
        assert np.allclose(g_rc["m0"], g_xy["m0"].T, rtol=1e-13, atol=1e-13)
        assert np.allclose(g_rc["gx"], g_xy["gx"].T, rtol=1e-13, atol=1e-13)
        assert np.allclose(g_rc["gy"], g_xy["gy"].T, rtol=1e-13, atol=1e-13)
        for s in g_rc["orders"]:
            assert np.allclose(g_rc["m"][s], g_xy["m"][s].T, rtol=1e-13, atol=1e-13)

        ms_rc = imt_gradient_multiscale(
            img_rc, sigmas=(0.8, 2.0, 4.0), mask=mask_rc, spacing=sp_rc, xy_order=False
        )
        ms_xy = imt_gradient_multiscale(
            img_rc.T, sigmas=(0.8, 2.0, 4.0), mask=mask_rc.T, spacing=sp_xy, xy_order=True
        )
        assert ms_rc["area"] == pytest.approx(ms_xy["area"])
        assert ms_rc["n_pixels"] == ms_xy["n_pixels"]
        assert np.allclose(ms_rc["psi_0"], ms_xy["psi_0"], rtol=1e-13, atol=1e-13)
        assert np.allclose(ms_rc["w102_beta"], ms_xy["w102_beta"], rtol=1e-13, atol=1e-13)
        assert np.allclose(ms_rc["align_2_4"], ms_xy["align_2_4"], rtol=1e-13, atol=1e-13)
        for s in ms_rc["orders"]:
            assert np.allclose(ms_rc["psi"][s], ms_xy["psi"][s], rtol=1e-13, atol=1e-13)
            assert np.allclose(ms_rc["q"][s], ms_xy["q"][s], rtol=1e-13, atol=1e-13)
            assert np.allclose(ms_rc["coherence"][s], ms_xy["coherence"][s], rtol=1e-13, atol=1e-13)

        lbl_rc = imt_gradient_label_image(
            img_rc, labels_rc, sigmas=(0.8, 2.0), spacing=sp_rc, xy_order=False, return_format="arrays"
        )
        lbl_xy = imt_gradient_label_image(
            img_rc.T, labels_rc.T, sigmas=(0.8, 2.0), spacing=sp_xy, xy_order=True, return_format="arrays"
        )
        assert list(lbl_rc.keys()) == list(lbl_xy.keys())
        for k in lbl_rc:
            assert np.allclose(lbl_rc[k], lbl_xy[k], rtol=1e-13, atol=1e-13)


class TestCoareaFormulaVerification:
    def test_anisotropic_gaussian_coarea_and_convergence(self):
        # Fixed physical domain [-6, 6]^2 with anisotropic Gaussian a=1.6, b=0.8
        L = 6.0
        a, b = 1.6, 0.8
        sigmas_test = (0.6, 0.25, 0.0)
        grids = (48, 96, 192)
        thresholds = np.linspace(1e-4, 0.9999, 250)

        err_by_grid = []
        for n in grids:
            h = 2.0 * L / n
            coords = (np.arange(n, dtype=np.float64) + 0.5) * h - L
            yy, xx = np.meshgrid(coords, coords, indexing="ij")
            field = np.exp(-0.5 * ((xx / a) ** 2 + (yy / b) ** 2))

            ref0, ref_psi = _coarea_integrate_imt_image(
                field,
                thresholds,
                orders=(2, 4),
                spacing=(h, h),
                boundary=0.0,
                analyze="black",
            )
            ms = imt_gradient_multiscale(
                field,
                sigmas=sigmas_test,
                orders=(2, 4),
                spacing=(h, h),
                boundary="constant",
            )
            # Monotonic error reduction as sigma -> 0 on the fine grid
            if n == grids[-1]:
                errs_sigma = [abs(ms["psi_0"][i] - ref0) / ref0 for i in range(len(sigmas_test))]
                assert errs_sigma[0] > errs_sigma[1] > errs_sigma[2]
                assert errs_sigma[2] < 0.005

                for s in (2, 4):
                    assert ms["psi"][s][-1].real == pytest.approx(ref_psi[s].real, rel=0.015)
                    assert abs(ms["psi"][s][-1].imag) < 1e-10
                    q_ref = abs(ref_psi[s]) / ref0
                    assert ms["q"][s][-1] == pytest.approx(q_ref, abs=0.01)

                # Superlevel ('white') flips odd moments and keeps even moments identical
                _, ref_white = _coarea_integrate_imt_image(
                    field, thresholds, orders=(2, 4), spacing=(h, h), boundary=0.0, analyze="white"
                )
                assert ms["psi"][2][-1].real == pytest.approx(ref_white[2].real, rel=0.015)
                assert ms["psi"][4][-1].real == pytest.approx(ref_white[4].real, rel=0.015)

            err_by_grid.append(abs(ms["psi_0"][-1] - ref0) / ref0)

        assert err_by_grid[0] > err_by_grid[1] > err_by_grid[2]

    @pytest.mark.parametrize("spacing", [(1.0, 1.0), (1.3, 0.85)])
    def test_periodic_sinusoidal_grating_coarea_and_analytic(self, spacing):
        sy, sx = spacing
        ny, nx = 96, 128
        Lx = nx * sx
        Ly = ny * sy
        y = np.arange(ny, dtype=np.float64) * sy
        x = np.arange(nx, dtype=np.float64) * sx
        yy, xx = np.meshgrid(y, x, indexing="ij")

        # Integer cycles over domain -> exact periodicity
        kx = 2.0 * np.pi * 3.0 / Lx
        ky = 2.0 * np.pi * 2.0 / Ly
        k_mag = float(np.hypot(kx, ky))
        grating = np.cos(kx * xx + ky * yy)

        thresholds = np.linspace(-0.999, 0.999, 250)
        ref0, ref_psi = _coarea_integrate_imt_image(
            grating,
            thresholds,
            orders=(2, 3, 4),
            spacing=spacing,
            boundary="periodic",
            analyze="black",
        )

        sigmas = (0.0, 1.0, 2.5)
        ms = imt_gradient_multiscale(
            grating,
            sigmas=sigmas,
            orders=(2, 3, 4),
            spacing=spacing,
            boundary="periodic",
        )

        # sigma=0 matches coarea integral
        assert ms["psi_0"][0] == pytest.approx(ref0, rel=0.015)
        assert ms["psi"][2][0].real == pytest.approx(ref_psi[2].real, rel=0.02)
        assert ms["psi"][2][0].imag == pytest.approx(ref_psi[2].imag, rel=0.02)
        assert ms["psi"][4][0].real == pytest.approx(ref_psi[4].real, rel=0.03)
        assert ms["psi"][4][0].imag == pytest.approx(ref_psi[4].imag, rel=0.03)
        assert abs(ms["psi"][3][0]) < 1e-10

        # Exact analytic closed form across scales:
        # psi_0(sigma) = (2/pi) * k * exp(-0.5 * sigma^2 * k^2) * Lx * Ly
        for idx, sig in enumerate(sigmas):
            analytic_psi0 = (2.0 / np.pi) * k_mag * np.exp(-0.5 * (sig * k_mag) ** 2) * Lx * Ly
            assert ms["psi_0"][idx] == pytest.approx(analytic_psi0, rel=0.02)
            assert ms["q"][2][idx] == pytest.approx(1.0, abs=1e-4)
            assert ms["q"][3][idx] == pytest.approx(0.0, abs=1e-10)
            assert ms["q"][4][idx] == pytest.approx(1.0, abs=1e-4)
            assert ms["w102_beta"][idx] == pytest.approx(0.0, abs=1e-4)
            assert ms["align_2_4"][idx] == pytest.approx(1.0, abs=1e-4)

        assert np.allclose(ms["coherence"][2], 1.0, atol=1e-4)
        assert np.allclose(ms["coherence"][4], 1.0, atol=1e-4)

    def test_smoothed_ellipse_coarea(self):
        L = 8.0
        a, b, w = 2.6, 1.3, 0.6
        errs = []
        thresholds = np.linspace(1e-4, 0.9999, 400)
        for n in (48, 96, 192):
            h = 2.0 * L / n
            coords = (np.arange(n, dtype=np.float64) + 0.5) * h - L
            yy, xx = np.meshgrid(coords, coords, indexing="ij")
            r2_ell = (xx / a) ** 2 + (yy / b) ** 2
            field = 0.5 * (1.0 - np.tanh((r2_ell - 1.0) / w))

            ref0, ref_psi = _coarea_integrate_imt_image(
                field, thresholds, orders=(2, 4), spacing=(h, h), boundary=0.0, analyze="black"
            )
            ms = imt_gradient_multiscale(
                field, sigmas=(0.0,), orders=(2, 4), spacing=(h, h), boundary="constant"
            )
            errs.append(abs(ms["psi_0"][0] - ref0) / ref0)
            if n == 192:
                assert ms["psi_0"][0] == pytest.approx(ref0, rel=1e-3)
                assert ms["psi"][2][0].real == pytest.approx(ref_psi[2].real, rel=5e-3)
                assert ms["psi"][4][0].real == pytest.approx(ref_psi[4].real, rel=5e-3)
                q2_ref = abs(ref_psi[2]) / ref0
                assert ms["q"][2][0] == pytest.approx(q2_ref, abs=5e-3)
                beta_ref = (1.0 - q2_ref) / (1.0 + q2_ref)
                assert ms["w102_beta"][0] == pytest.approx(beta_ref, abs=5e-3)
        assert errs[0] > errs[1] > errs[2]

    def test_threefold_asymmetric_coarea_sign_convention(self):
        # Smooth C^inf 3-fold field: verify nonzero psi_3 sign matches analyze='black'
        # and is negated relative to analyze='white'.
        n = 160
        L = 6.0
        h = 2.0 * L / n
        coords = (np.arange(n, dtype=np.float64) + 0.5) * h - L
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        r2 = xx ** 2 + yy ** 2
        # Rotate (x, y) by 0.3 rad so real and imaginary parts of psi_3 are both nonzero
        c, s = np.cos(0.3), np.sin(0.3)
        xr = c * xx + s * yy
        yr = -s * xx + c * yy
        field = np.maximum((1.0 + 0.25 * (xr ** 3 - 3.0 * xr * (yr ** 2))) * np.exp(-0.5 * r2 / (1.5 ** 2)), 0.0)

        thresholds = np.linspace(1e-4, float(np.max(field)) * 0.9999, 400)
        ref0_b, ref_psi_b = _coarea_integrate_imt_image(
            field, thresholds, orders=(2, 3), spacing=(h, h), boundary=0.0, analyze="black"
        )
        ref0_w, ref_psi_w = _coarea_integrate_imt_image(
            field, thresholds, orders=(2, 3), spacing=(h, h), boundary=0.0, analyze="white"
        )
        ms = imt_gradient_multiscale(
            field, sigmas=(0.0,), orders=(2, 3), spacing=(h, h), boundary="constant"
        )

        assert ms["q"][3][0] > 0.1
        q3_ref = abs(ref_psi_b[3]) / ref0_b
        assert ms["q"][3][0] == pytest.approx(q3_ref, abs=5e-3)
        # Same sign as analyze='black', opposite sign (-1)^3 to analyze='white'
        assert ms["psi"][3][0].real == pytest.approx(ref_psi_b[3].real, rel=0.015)
        assert ms["psi"][3][0].imag == pytest.approx(ref_psi_b[3].imag, rel=0.015)
        assert ms["psi"][3][0].real == pytest.approx(-ref_psi_w[3].real, rel=0.015)
        assert ms["psi"][3][0].imag == pytest.approx(-ref_psi_w[3].imag, rel=0.015)
        assert ref0_w == pytest.approx(ref0_b, rel=1e-12)


class TestInvariancesAndDescriptors:
    def test_exact_90deg_rotation_invariance(self):
        rng = np.random.default_rng(7)
        base = np.zeros((48, 48), dtype=np.float64)
        yy, xx = np.mgrid[:48, :48]
        base += np.exp(-((xx - 22.0) ** 2 / 40.0 + (yy - 25.0) ** 2 / 14.0))
        base += 0.3 * np.exp(-((xx - 30.0) ** 2 + (yy - 15.0) ** 2) / 9.0)
        base += 0.05 * rng.normal(size=base.shape)

        r0 = imt_gradient_multiscale(base, sigmas=(1.0, 2.5, 5.0), orders=(2, 3, 4))
        rot = np.rot90(base, k=1)
        r90 = imt_gradient_multiscale(rot, sigmas=(1.0, 2.5, 5.0), orders=(2, 3, 4))

        assert np.allclose(r90["psi_0"], r0["psi_0"], rtol=1e-12, atol=1e-12)
        assert np.allclose(r90["psi_0_density"], r0["psi_0_density"], rtol=1e-12, atol=1e-12)
        assert np.allclose(r90["w102_beta"], r0["w102_beta"], rtol=1e-12, atol=1e-12)
        assert np.allclose(r90["align_2_4"], r0["align_2_4"], rtol=1e-12, atol=1e-12)
        for s in (2, 3, 4):
            assert np.allclose(r90["q"][s], r0["q"][s], rtol=1e-12, atol=1e-12)
            assert np.allclose(r90["coherence"][s], r0["coherence"][s], rtol=1e-12, atol=1e-12)
            # In (row, col) -> (x=col, y=row), np.rot90(..., k=1) rotates (x, y) by -90 deg
            expected_psi = r0["psi"][s] * ((-1j) ** s)
            assert np.allclose(r90["psi"][s], expected_psi, rtol=1e-12, atol=1e-12)

    def test_continuous_rotation_invariance(self):
        n = 128
        coords = np.linspace(-10.0, 10.0, n)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        h = float(coords[1] - coords[0])

        def _synth(theta):
            c, s = np.cos(theta), np.sin(theta)
            xr = c * xx + s * yy
            yr = -s * xx + c * yy
            return (
                np.exp(-0.5 * ((xr / 2.2) ** 2 + (yr / 1.0) ** 2))
                + 0.35 * np.exp(-0.5 * (((xr - 1.1) / 0.7) ** 2 + ((yr + 0.5) / 0.5) ** 2))
            )

        r0 = imt_gradient_multiscale(
            _synth(0.0), sigmas=(0.2, 0.5, 1.0), orders=(2, 3, 4), spacing=(h, h)
        )
        r37 = imt_gradient_multiscale(
            _synth(np.deg2rad(37.0)), sigmas=(0.2, 0.5, 1.0), orders=(2, 3, 4), spacing=(h, h)
        )

        assert np.allclose(r37["w102_beta"], r0["w102_beta"], atol=1e-3)
        assert np.allclose(r37["align_2_4"], r0["align_2_4"], atol=1e-3)
        for s in (2, 3, 4):
            assert np.allclose(r37["q"][s], r0["q"][s], atol=1e-3)
            assert np.allclose(r37["coherence"][s], r0["coherence"][s], atol=1e-3)

    def test_additive_offset_and_multiplicative_scaling_invariance(self):
        yy, xx = np.mgrid[:48, :48]
        img = (
            np.exp(-((xx - 20.0) ** 2 / 36.0 + (yy - 26.0) ** 2 / 18.0))
            + 0.25 * np.cos(0.4 * xx + 0.2 * yy)
        )
        sigmas = (1.0, 2.0, 4.0)

        for bmode in ("reflect", "nearest", "periodic"):
            base_map = imt_gradient_map(img, sigma=1.5, boundary=bmode)
            base_ms = imt_gradient_multiscale(img, sigmas=sigmas, boundary=bmode)

            for c in (1000.0, -42.5):
                off_map = imt_gradient_map(img + c, sigma=1.5, boundary=bmode)
                off_ms = imt_gradient_multiscale(img + c, sigmas=sigmas, boundary=bmode)
                assert np.allclose(off_map["gx"], base_map["gx"], rtol=1e-11, atol=1e-11)
                assert np.allclose(off_map["gy"], base_map["gy"], rtol=1e-11, atol=1e-11)
                assert np.allclose(off_map["m0"], base_map["m0"], rtol=1e-11, atol=1e-11)
                assert np.allclose(off_ms["psi_0"], base_ms["psi_0"], rtol=1e-11, atol=1e-11)
                assert np.allclose(off_ms["w102_beta"], base_ms["w102_beta"], rtol=1e-11, atol=1e-11)
                assert np.allclose(off_ms["align_2_4"], base_ms["align_2_4"], rtol=1e-11, atol=1e-11)
                for s in (2, 3, 4):
                    assert np.allclose(off_ms["psi"][s], base_ms["psi"][s], rtol=1e-11, atol=1e-11)
                    assert np.allclose(off_ms["q"][s], base_ms["q"][s], rtol=1e-11, atol=1e-11)
                    assert np.allclose(
                        off_ms["coherence"][s], base_ms["coherence"][s], rtol=1e-11, atol=1e-11
                    )

        base = imt_gradient_multiscale(img, sigmas=sigmas, eps=1e-12)
        for alpha in (1e-5, 0.05, 7.3, 100.0, 1e120):
            # Contrast invariance with fixed default eps=1e-12 across tiny and huge intensities
            scaled = imt_gradient_multiscale(alpha * img, sigmas=sigmas, eps=1e-12)
            assert np.allclose(scaled["psi_0"], alpha * base["psi_0"], rtol=1e-6)
            assert np.allclose(scaled["psi_0_density"], alpha * base["psi_0_density"], rtol=1e-6)
            assert np.allclose(scaled["w102_beta"], base["w102_beta"], rtol=1e-5, atol=1e-5)
            assert np.allclose(scaled["align_2_4"], base["align_2_4"], rtol=1e-6, atol=1e-6)
            for s in (2, 3, 4):
                assert np.allclose(scaled["psi"][s], alpha * base["psi"][s], rtol=1e-4, atol=1e-12 * alpha + 1e-12)
                assert np.allclose(scaled["q"][s], base["q"][s], rtol=1e-4, atol=1e-4)
                assert np.allclose(scaled["coherence"][s], base["coherence"][s], rtol=1e-6, atol=1e-6)
            if alpha <= 100.0:
                scaled_exact = imt_gradient_multiscale(alpha * img, sigmas=sigmas, eps=alpha * 1e-12)
                assert np.allclose(scaled_exact["psi_0"], alpha * base["psi_0"], rtol=1e-12)
                for s in (2, 3, 4):
                    assert np.allclose(scaled_exact["psi"][s], alpha * base["psi"][s], rtol=1e-12)

        # Millimeter-scale physical spacing + low contrast (e.g. WSI 0.5 um/px in mm)
        sp_mm = (0.0005, 0.0005)
        sig_mm = (0.0005, 0.001, 0.002)
        mm_ref = imt_gradient_multiscale(img, sigmas=sig_mm, spacing=sp_mm)
        mm_low = imt_gradient_multiscale(0.01 * img, sigmas=sig_mm, spacing=sp_mm)
        assert np.allclose(mm_low["w102_beta"], mm_ref["w102_beta"], atol=1e-6)
        assert np.allclose(mm_low["align_2_4"], mm_ref["align_2_4"], atol=1e-6)
        for s in (2, 3, 4):
            assert np.allclose(mm_low["q"][s], mm_ref["q"][s], atol=1e-6)
            assert np.allclose(mm_low["coherence"][s], mm_ref["coherence"][s], atol=1e-6)

        lbl_mm = np.ones(img.shape, dtype=np.int32)
        lbl_mm_res = imt_gradient_label_image(0.01 * img, lbl_mm, sigmas=sig_mm, spacing=sp_mm, return_format="dict")[1]
        assert np.allclose(lbl_mm_res["align_2_4"], mm_ref["align_2_4"], atol=1e-6)
        for s in (2, 3, 4):
            assert np.allclose(lbl_mm_res["coherence"][s], mm_ref["coherence"][s], atol=1e-6)

    def test_anisotropic_spacing_preserves_physical_isotropy(self):
        # Circular disk in physical space sampled on 2:1 anisotropic pixel grid
        sy, sx = 2.0, 1.0
        ny, nx = 64, 128
        y = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * sy
        x = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * sx
        yy, xx = np.meshgrid(y, x, indexing="ij")
        blob = np.exp(-0.5 * (xx ** 2 + yy ** 2) / (16.0 ** 2))

        res = imt_gradient_multiscale(blob, sigmas=(2.0, 4.0, 8.0), spacing=(sy, sx))
        assert np.all(res["q"][2] < 1e-2)
        assert np.all(res["w102_beta"] > 0.98)

    def test_align_2_4_and_cross_scale_coherence_physics(self):
        ny, nx = 96, 96
        yy, xx = np.mgrid[:ny, :nx]
        # Symmetric +/- 35 deg intersecting ridges: normals at +/- 35 deg flip
        # 4-fold alignment relative to psi_2^2 (align_2_4 == -1)
        ang = np.deg2rad(35.0)
        d1 = np.abs((xx - 48.0) * np.cos(ang) + (yy - 48.0) * np.sin(ang))
        d2 = np.abs((xx - 48.0) * np.cos(ang) - (yy - 48.0) * np.sin(ang))
        crossed = np.maximum(np.exp(-0.5 * (d1 / 2.5) ** 2), np.exp(-0.5 * (d2 / 2.5) ** 2))
        res_cross = imt_gradient_multiscale(crossed, sigmas=(1.0, 2.0))
        assert np.all(res_cross["align_2_4"] < -0.9)

        # Multi-scale transition: fine horizontal ripples (damped by sigma=6) + coarse vertical wave
        kx_coarse = 2.0 * np.pi * 2.0 / nx
        ky_fine = 2.0 * np.pi * 16.0 / ny
        multi_perp = np.cos(ky_fine * yy) + 0.35 * np.cos(kx_coarse * xx)
        res_perp = imt_gradient_multiscale(multi_perp, sigmas=(0.5, 6.0), boundary="periodic")
        assert res_perp["coherence"][2][0] < -0.8

        # Co-aligned fine + coarse horizontal waves
        ky_coarse = 2.0 * np.pi * 2.0 / ny
        multi_aligned = np.cos(ky_fine * yy) + 0.35 * np.cos(ky_coarse * yy)
        res_aln = imt_gradient_multiscale(multi_aligned, sigmas=(0.5, 6.0), boundary="periodic")
        assert res_aln["coherence"][2][0] > 0.9


class TestUnmaskedRoiPooling:
    def test_constant_and_linear_ramp_have_zero_roi_border_bias(self):
        # Use 128x128 grid so interior ROIs stay well inside outer boundary
        # even at sigma=4.0 with dx=0.7 (kernel radius ~23 pixels).
        ny, nx = 128, 128
        sy, sx = 1.5, 0.7
        yy, xx = np.mgrid[:ny, :nx]
        y_phys = yy * sy
        x_phys = xx * sx

        circ_mask = ((yy - 64.0) ** 2 + (xx - 64.0) ** 2) <= 20.0 ** 2
        rect_mask = np.zeros((ny, nx), dtype=bool)
        rect_mask[40:88, 40:88] = True

        # 1. Constant field -> exact zero everywhere inside both ROIs
        const_img = np.full((ny, nx), 42.0, dtype=np.float64)
        for m in (circ_mask, rect_mask):
            res = imt_gradient_multiscale(const_img, mask=m, spacing=(sy, sx))
            assert np.all(res["psi_0"] == 0.0)
            assert np.all(res["psi_0_density"] == 0.0)
            assert np.all(res["w102_beta"] == 1.0)
            for s in res["orders"]:
                assert np.all(res["psi"][s] == 0.0j)
                assert np.all(res["q"][s] == 0.0)

        # 2. Linear ramp I(y, x) = a*x + b*y + c under nearest boundary
        a, b, c = 2.3, -1.4, 100.0
        ramp = a * x_phys + b * y_phys + c
        expected_grad_mag = float(np.hypot(a, b))
        for m in (circ_mask, rect_mask):
            res = imt_gradient_multiscale(
                ramp, sigmas=(1.0, 2.0, 4.0), mask=m, spacing=(sy, sx), boundary="nearest"
            )
            assert np.allclose(res["psi_0_density"], expected_grad_mag, rtol=1e-12, atol=1e-12)
            assert np.allclose(res["w102_beta"], 0.0, atol=1e-12)
            assert np.allclose(res["align_2_4"], 1.0, atol=1e-12)
            for s in res["orders"]:
                assert np.allclose(res["q"][s], 1.0, atol=1e-12)
                assert np.allclose(res["coherence"][s], 1.0, atol=1e-12)

            # Confirm naive pre-masking would introduce severe ROI border artifacts
            naive = imt_gradient_multiscale(
                ramp * m, sigmas=(1.0, 2.0, 4.0), mask=m, spacing=(sy, sx), boundary="nearest"
            )
            assert naive["psi_0_density"][0] > 1.5 * expected_grad_mag
            assert naive["q"][2][0] < 0.95


class TestMultiLabelConsistencyAndFormats:
    def _mixed_scene(self):
        yy, xx = np.mgrid[:48, :56]
        img = (
            np.exp(-((xx - 15.0) ** 2 / 45.0 + (yy - 16.0) ** 2 / 16.0))
            + 0.4 * np.cos(0.35 * xx - 0.15 * yy)
        )
        lbl = np.zeros(img.shape, dtype=np.int64)
        lbl[4:18, 4:16] = 1
        lbl[4:18, 16:28] = 2        # touching label 1
        lbl[0:10, 32:44] = -5       # negative label touching border
        lbl[24:42, 14:38] = 100000  # large sparse label with hole
        lbl[29:37, 21:30] = 0
        return img, lbl

    def test_label_image_matches_per_roi_multiscale_dict_arrays_table(self):
        img, lbl = self._mixed_scene()
        sigmas = (0.8, 1.8, 3.5)
        orders = (2, 3, 4)
        spacing = (1.1, 0.8)

        res_dict = imt_gradient_label_image(
            img, lbl, sigmas=sigmas, orders=orders, spacing=spacing, return_format="dict"
        )
        res_arr = imt_gradient_label_image(
            img, lbl, sigmas=sigmas, orders=orders, spacing=spacing, return_format="arrays"
        )
        res_tab = imt_gradient_label_image(
            img, lbl, sigmas=sigmas, orders=orders, spacing=spacing, return_format="table"
        )

        expected_labels = [-5, 1, 2, 100000]
        assert sorted(res_dict.keys()) == expected_labels
        assert res_arr["label"].tolist() == expected_labels
        assert res_tab.shape == (len(expected_labels),)
        assert list(res_tab.dtype.names) == list(res_arr.keys())

        for col, vec in res_arr.items():
            assert isinstance(vec, np.ndarray) and vec.ndim == 1
            assert np.array_equal(res_tab[col], vec)

        tags = ["0p8", "1p8", "3p5"]
        for idx, lab in enumerate(expected_labels):
            ref = imt_gradient_multiscale(
                img, sigmas=sigmas, orders=orders, mask=(lbl == lab), spacing=spacing
            )
            got = res_dict[lab]
            assert set(got.keys()) == set(ref.keys())
            assert got["area"] == pytest.approx(ref["area"], rel=1e-13)
            assert got["n_pixels"] == ref["n_pixels"]
            assert got["coherence_pairs"] == ref["coherence_pairs"]
            assert np.allclose(got["psi_0"], ref["psi_0"], rtol=1e-13, atol=1e-13)
            assert np.allclose(got["psi_0_density"], ref["psi_0_density"], rtol=1e-13, atol=1e-13)
            assert np.allclose(got["w102_beta"], ref["w102_beta"], rtol=1e-13, atol=1e-13)
            assert np.allclose(got["align_2_4"], ref["align_2_4"], rtol=1e-13, atol=1e-13)
            for s in orders:
                assert np.allclose(got["psi"][s], ref["psi"][s], rtol=1e-13, atol=1e-13)
                assert np.allclose(got["q"][s], ref["q"][s], rtol=1e-13, atol=1e-13)
                assert np.allclose(got["coherence"][s], ref["coherence"][s], rtol=1e-13, atol=1e-13)

            # Spot-check flat arrays match dict values
            assert res_arr["area"][idx] == pytest.approx(got["area"])
            assert res_arr["n_pixels"][idx] == got["n_pixels"]
            for k_idx, tag in enumerate(tags):
                assert res_arr[f"psi_0_s{tag}"][idx] == pytest.approx(got["psi_0"][k_idx])
                assert res_arr[f"psi_0_density_s{tag}"][idx] == pytest.approx(
                    got["psi_0_density"][k_idx]
                )
                assert res_arr[f"w102_beta_s{tag}"][idx] == pytest.approx(got["w102_beta"][k_idx])
                assert res_arr[f"align_2_4_s{tag}"][idx] == pytest.approx(got["align_2_4"][k_idx])
                for s in orders:
                    assert res_arr[f"psi_{s}_re_s{tag}"][idx] == pytest.approx(
                        got["psi"][s][k_idx].real
                    )
                    assert res_arr[f"psi_{s}_im_s{tag}"][idx] == pytest.approx(
                        got["psi"][s][k_idx].imag
                    )
                    assert res_arr[f"q_{s}_s{tag}"][idx] == pytest.approx(got["q"][s][k_idx])
            for s in orders:
                assert res_arr[f"coh_{s}_s0p8_s1p8"][idx] == pytest.approx(got["coherence"][s][0])
                assert res_arr[f"coh_{s}_s1p8_s3p5"][idx] == pytest.approx(got["coherence"][s][1])

    def test_contiguous_direct_bincount_and_dtypes(self):
        img, lbl = self._mixed_scene()
        lbl_pos = np.where(lbl > 0, np.minimum(lbl, 3), 0).astype(np.int32)
        d_pos = imt_gradient_label_image(img, lbl_pos, return_format="dict")
        for lab in sorted(d_pos):
            ref = imt_gradient_multiscale(img, mask=(lbl_pos == lab))
            assert np.allclose(d_pos[lab]["psi_0"], ref["psi_0"], rtol=1e-13)
            for s in (2, 3, 4):
                assert np.allclose(d_pos[lab]["psi"][s], ref["psi"][s], rtol=1e-13)

        # Bool mask accepted silently
        bool_lbl = lbl_pos == 1
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res_bool = imt_gradient_label_image(img, bool_lbl, return_format="dict")
        assert len(rec) == 0
        assert list(res_bool.keys()) == [1]
        assert np.allclose(res_bool[1]["psi_0"], d_pos[1]["psi_0"])

        # Float label image emits UserWarning and casts to int64
        with pytest.warns(UserWarning, match="converting to int"):
            res_float = imt_gradient_label_image(img, lbl_pos.astype(np.float64), return_format="dict")
        assert list(res_float.keys()) == sorted(d_pos.keys())
        for lab in d_pos:
            assert np.allclose(res_float[lab]["psi_0"], d_pos[lab]["psi_0"])

        # uint16, int8, high-bit valid uint64 (< 2^63), F-contiguous, and strided arrays
        for dt in (np.uint16, np.int8):
            d_dt = imt_gradient_label_image(img, lbl_pos.astype(dt), return_format="dict")
            assert list(d_dt.keys()) == sorted(d_pos.keys())
            for lab in d_pos:
                assert np.allclose(d_dt[lab]["psi_0"], d_pos[lab]["psi_0"])

        lbl_u64 = np.where(lbl_pos > 0, lbl_pos.astype(np.uint64) + np.uint64(2 ** 55), np.uint64(0))
        d_u64 = imt_gradient_label_image(img, lbl_u64, return_format="dict")
        assert sorted(d_u64.keys()) == [int(2 ** 55 + k) for k in sorted(d_pos.keys())]
        arr_u64_low = imt_gradient_label_image(img, lbl_u64, return_format="arrays")
        assert arr_u64_low["label"].dtype == np.int64

        big1 = np.uint64((1 << 63) + 5)
        big2 = np.uint64((1 << 55) + 1)
        lbl_hi64 = np.zeros(img.shape, dtype=np.uint64)
        lbl_hi64[lbl_pos == 1] = np.uint64(1)
        lbl_hi64[lbl_pos == 2] = big1
        lbl_hi64[lbl_pos == 3] = big2
        arr_hi = imt_gradient_label_image(img, lbl_hi64, return_format="arrays")
        tab_hi = imt_gradient_label_image(img, lbl_hi64, return_format="table")
        dic_hi = imt_gradient_label_image(img, lbl_hi64, return_format="dict")
        assert arr_hi["label"].dtype == np.uint64
        assert tab_hi["label"].dtype == np.uint64
        assert arr_hi["label"].tolist() == [1, int(big2), int(big1)]
        assert list(dic_hi.keys()) == [1, int(big2), int(big1)]
        for lab_u64 in (np.uint64(1), big2, big1):
            ref = imt_gradient_multiscale(img, mask=(lbl_hi64 == lab_u64))
            assert np.allclose(dic_hi[int(lab_u64)]["psi_0"], ref["psi_0"], rtol=1e-13)
            for s in (2, 3, 4):
                assert np.allclose(dic_hi[int(lab_u64)]["psi"][s], ref["psi"][s], rtol=1e-13)

        d_f = imt_gradient_label_image(
            np.asfortranarray(img), np.asfortranarray(lbl_pos), return_format="dict"
        )
        for lab in d_pos:
            assert np.allclose(d_f[lab]["psi_0"], d_pos[lab]["psi_0"])

        img_strided = img[::2, ::2]
        lbl_strided = lbl_pos[::2, ::2]
        d_str = imt_gradient_label_image(img_strided, lbl_strided, return_format="dict")
        for lab in sorted(d_str):
            ref = imt_gradient_multiscale(img_strided, mask=(lbl_strided == lab))
            assert np.allclose(d_str[lab]["psi_0"], ref["psi_0"], rtol=1e-13)

    @pytest.mark.parametrize(
        "sigmas,orders",
        [
            ((1.0, 2.0, 4.0), (2, 3, 4)),
            ((1.0, 2.0), (3,)),
            ((1.0, 2.0), (2, 6)),
            ((2.0,), (2, 3, 4)),
        ],
    )
    def test_empty_label_image_schemas(self, sigmas, orders):
        img = np.ones((16, 20), dtype=np.float64)
        empty = np.zeros((16, 20), dtype=np.int32)
        non_empty = np.zeros((16, 20), dtype=np.int32)
        non_empty[4:10, 5:12] = 1

        dict_n = imt_gradient_label_image(
            img, non_empty, sigmas=sigmas, orders=orders, return_format="dict"
        )
        assert list(dict_n.keys()) == [1]
        if 2 in orders:
            assert "w102_beta" in dict_n[1]
        else:
            assert "w102_beta" not in dict_n[1]
        if 2 in orders and 4 in orders:
            assert "align_2_4" in dict_n[1]
        else:
            assert "align_2_4" not in dict_n[1]

        assert imt_gradient_label_image(
            img, empty, sigmas=sigmas, orders=orders, return_format="dict"
        ) == {}

        arr_e = imt_gradient_label_image(
            img, empty, sigmas=sigmas, orders=orders, return_format="arrays"
        )
        arr_n = imt_gradient_label_image(
            img, non_empty, sigmas=sigmas, orders=orders, return_format="arrays"
        )
        assert list(arr_e.keys()) == list(arr_n.keys())
        for col in arr_e:
            assert arr_e[col].shape == (0,)
            assert arr_e[col].dtype == arr_n[col].dtype

        tab_e = imt_gradient_label_image(
            img, empty, sigmas=sigmas, orders=orders, return_format="table"
        )
        tab_n = imt_gradient_label_image(
            img, non_empty, sigmas=sigmas, orders=orders, return_format="table"
        )
        assert tab_e.shape == (0,)
        assert tab_e.dtype == tab_n.dtype


class TestEdgeCasesAndValidation:
    def test_edge_cases(self):
        # Empty images (0x0 and 0x5)
        for sh in ((0, 0), (0, 5)):
            empty = np.empty(sh, dtype=np.float64)
            gm = imt_gradient_map(empty, sigma=1.0)
            assert gm["m0"].shape == sh
            assert gm["m"][2].shape == sh
            ms = imt_gradient_multiscale(empty, sigmas=(1.0, 2.0))
            assert ms["area"] == 0.0 and ms["n_pixels"] == 0
            assert np.all(ms["psi_0"] == 0.0)
            assert np.all(np.isnan(ms["psi_0_density"]))
            assert np.all(np.isnan(ms["w102_beta"]))
            assert np.all(np.isnan(ms["align_2_4"]))
            for s in ms["orders"]:
                assert np.all(ms["psi"][s] == 0.0j)
                assert np.all(np.isnan(ms["q"][s]))
                assert ms["coherence"][s].shape == (1,)
                assert np.all(np.isnan(ms["coherence"][s]))

            lbl = np.empty(sh, dtype=np.int32)
            assert imt_gradient_label_image(empty, lbl, return_format="dict") == {}
            arr = imt_gradient_label_image(empty, lbl, return_format="arrays")
            assert arr["label"].shape == (0,)

        # 1x1 image across all valid boundaries
        one = np.array([[3.0]], dtype=np.float64)
        for bmode in ("reflect", "nearest", "mirror", "wrap", "constant", "periodic"):
            gm = imt_gradient_map(one, sigma=1.0, boundary=bmode)
            assert gm["m0"].shape == (1, 1)
            assert np.isfinite(gm["m0"][0, 0])

        # Empty all-False mask yields NaN normalized descriptors
        img = np.arange(20, dtype=np.float64).reshape(4, 5)
        ms_empty = imt_gradient_multiscale(img, mask=np.zeros((4, 5), dtype=bool))
        assert ms_empty["area"] == 0.0 and ms_empty["n_pixels"] == 0
        assert np.all(ms_empty["psi_0"] == 0.0)
        assert np.all(np.isnan(ms_empty["psi_0_density"]))
        assert np.all(np.isnan(ms_empty["w102_beta"]))
        assert np.all(np.isnan(ms_empty["align_2_4"]))
        for s in ms_empty["orders"]:
            assert np.all(ms_empty["psi"][s] == 0.0j)
            assert np.all(np.isnan(ms_empty["q"][s]))
            assert np.all(np.isnan(ms_empty["coherence"][s]))

        # Non-empty constant full image yields finite zero densities and coherence=0
        const_img = np.full((6, 7), 5.0, dtype=np.float64)
        ms_const = imt_gradient_multiscale(const_img, sigmas=(1.0, 2.0))
        assert ms_const["n_pixels"] == 42
        assert np.all(ms_const["psi_0"] == 0.0)
        assert np.all(ms_const["psi_0_density"] == 0.0)
        assert np.all(ms_const["w102_beta"] == 1.0)
        assert np.all(ms_const["align_2_4"] == 0.0)
        for s in ms_const["orders"]:
            assert np.all(ms_const["psi"][s] == 0.0j)
            assert np.all(ms_const["q"][s] == 0.0)
            assert np.all(ms_const["coherence"][s] == 0.0)

        # Custom orders (including high order > 4), scalar/0-D/iterator inputs, duplicate sigmas
        ms_custom = imt_gradient_multiscale(img, sigmas=(2.0, 2.0), orders=(1, 2, 6, 2))
        assert ms_custom["orders"] == (1, 2, 6)
        assert "w102_beta" in ms_custom
        assert "align_2_4" not in ms_custom
        assert ms_custom["coherence"][6][0] == pytest.approx(1.0, abs=1e-6)

        gm_0d = imt_gradient_map(img, orders=np.array(2))
        assert gm_0d["orders"] == (2,)
        ms_iter = imt_gradient_multiscale(
            img, sigmas=(2.0 ** i for i in range(3)), orders=(s for s in (2, 4))
        )
        assert np.allclose(ms_iter["sigmas"], [1.0, 2.0, 4.0])
        assert ms_iter["orders"] == (2, 4)

        # High-order binary exponentiation branch (max_s > 16) matches complex powers
        eps = 1e-12
        gm_hi = imt_gradient_map(img, sigma=1.2, orders=(2, 17, 20), eps=eps)
        u = (gm_hi["gx"] + 1j * gm_hi["gy"]) / (gm_hi["m0"] + eps)
        for s in (2, 17, 20):
            assert np.allclose(gm_hi["m"][s], gm_hi["m0"] * (u ** s), rtol=1e-12, atol=1e-12)
        ms_hi = imt_gradient_multiscale(img, sigmas=(1.2,), orders=(2, 17, 20), eps=eps)
        for s in (2, 17, 20):
            assert ms_hi["psi"][s][0] == pytest.approx(complex(np.sum(gm_hi["m"][s])), rel=1e-12)

        # Excessive physical sigma / spacing emits UserWarning
        with pytest.warns(UserWarning, match="physical units"):
            imt_gradient_map(np.ones((8, 8)), sigma=1.0, spacing=(0.001, 0.001))

        # Extreme sub-underflow sigma converges cleanly to sigma=0 without warnings or NaNs
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            gm_zero = imt_gradient_map(img, sigma=0.0)
            gm_tiny = imt_gradient_map(img, sigma=1e-200)
        assert len(rec) == 0
        assert np.array_equal(gm_tiny["m0"], gm_zero["m0"])
        for s in gm_zero["orders"]:
            assert np.array_equal(gm_tiny["m"][s], gm_zero["m"][s])

        lbl = np.ones((4, 5), dtype=np.int32)
        arr_dup = imt_gradient_label_image(
            img, lbl, sigmas=(2.0, 2.0), orders=2, return_format="arrays"
        )
        assert "psi_0_s2" in arr_dup and "psi_0_s2_1" in arr_dup
        assert "coh_2_s2_s2_1" in arr_dup

    def test_invalid_inputs_raise_value_error(self):
        img = np.ones((8, 8), dtype=np.float64)
        lbl = np.ones((8, 8), dtype=np.int32)

        # Bad image dims, non-finite, bad dtypes
        with pytest.raises(ValueError):
            imt_gradient_map(np.ones((2, 4, 4)))
        with pytest.raises(ValueError):
            imt_gradient_map(np.array([[1.0, np.nan], [0.0, 1.0]]))
        with pytest.raises(ValueError):
            imt_gradient_map(np.array([[1.0, np.inf], [0.0, 1.0]]))
        with pytest.raises(ValueError):
            imt_gradient_map(np.array([[1.0 + 1j, 0.0], [0.0, 1.0]]))

        # Bad sigma / sigmas
        for bad_sig in (-0.5, np.nan, np.inf, True, None, "1.0", [1.0]):
            with pytest.raises(ValueError):
                imt_gradient_map(img, sigma=bad_sig)
        for bad_sigs in (
            -0.5, [1.0, -0.1], [1.0, True], [np.nan], [], True, None,
            [[1.0, 2.0]], "1.0", {1.0, 2.0}, {"a": 1.0}, (x for x in ()),
        ):
            with pytest.raises(ValueError):
                imt_gradient_multiscale(img, sigmas=bad_sigs)

        # Bad orders
        for bad_ord in (
            0, -2, (0, 2), (2.5,), (True,), True, np.array(True), None,
            "2", [], [[2, 4]], {2, 4}, {"a": 2}, (x for x in ()),
        ):
            with pytest.raises(ValueError):
                imt_gradient_map(img, orders=bad_ord)

        # Bad spacing, boundary, eps
        for bad_sp in (0.0, -1.0, (1.0, 0.0), (1.0,), True, (True, False), np.nan):
            with pytest.raises(ValueError):
                imt_gradient_map(img, spacing=bad_sp)
        for bad_bnd in ("invalid", 0.0, None, 123):
            with pytest.raises(ValueError):
                imt_gradient_map(img, boundary=bad_bnd)
        for bad_eps in (0.0, -1e-6, np.nan, np.inf, True, None, "1e-12"):
            with pytest.raises(ValueError):
                imt_gradient_map(img, eps=bad_eps)

        # Bad mask, labels, return_format
        with pytest.raises(ValueError):
            imt_gradient_multiscale(img, mask=np.ones((8, 7), dtype=bool))
        with pytest.raises(ValueError):
            imt_gradient_multiscale(img, mask=np.ones((8, 8, 1), dtype=bool))
        with pytest.raises(ValueError):
            imt_gradient_multiscale(img, mask=np.full((8, 8), np.nan))
        with pytest.raises(ValueError):
            imt_gradient_multiscale(img, mask=np.full((8, 8), np.inf))
        with pytest.raises(ValueError):
            imt_gradient_label_image(img, np.ones((8, 7), dtype=np.int32))
        with pytest.raises(ValueError):
            imt_gradient_label_image(img, np.full((8, 8), np.nan))
        with pytest.raises(ValueError):
            imt_gradient_label_image(img, np.ones((8, 8), dtype=np.complex128))
        with pytest.raises(ValueError):
            imt_gradient_label_image(img, lbl, return_format="invalid")
