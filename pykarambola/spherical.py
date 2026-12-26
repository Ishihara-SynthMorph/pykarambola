# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola, a Python port of karambola.
# See LICENSE for the full license text.
"""
Spherical Minkowski tensors using spherical harmonics.
"""

import math
from functools import lru_cache

import numpy as np
try:
    from scipy.special import sph_harm_y
    def _sph_harm(m, l, phi, theta):
        """Wrapper matching old sph_harm(m, l, phi, theta) convention."""
        return sph_harm_y(l, m, theta, phi)
except ImportError:
    from scipy.special import sph_harm as _sph_harm
from .results import MinkValResult

@lru_cache(maxsize=None)
def _wigner3j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j symbol via the Racah formula in log-gamma space.

    All arguments must be integers (not half-integers).
    """
    # Selection rules
    if m1 + m2 + m3 != 0:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    J = j1 + j2 + j3
    if m1 == 0 and m2 == 0 and m3 == 0 and J % 2 != 0:
        return 0.0

    log_pref = 0.5 * (
        math.lgamma(j1 + j2 - j3 + 1)
        + math.lgamma(j1 - j2 + j3 + 1)
        + math.lgamma(-j1 + j2 + j3 + 1)
        - math.lgamma(j1 + j2 + j3 + 2)
        + math.lgamma(j1 + m1 + 1)
        + math.lgamma(j1 - m1 + 1)
        + math.lgamma(j2 + m2 + 1)
        + math.lgamma(j2 - m2 + 1)
        + math.lgamma(j3 + m3 + 1)
        + math.lgamma(j3 - m3 + 1)
    )

    # Sum over t
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    s = 0.0
    for t in range(t_min, t_max + 1):
        log_denom = (
            math.lgamma(t + 1)
            + math.lgamma(j1 + j2 - j3 - t + 1)
            + math.lgamma(j1 - m1 - t + 1)
            + math.lgamma(j2 + m2 - t + 1)
            + math.lgamma(j3 - j2 + m1 + t + 1)
            + math.lgamma(j3 - j1 - m2 + t + 1)
        )
        sign_t = 1.0 if t % 2 == 0 else -1.0
        s += sign_t * math.exp(log_pref - log_denom)

    sign = 1.0 if (j1 - j2 - m3) % 2 == 0 else -1.0
    return sign * s


class SphMinkData:
    """Container for ql and wl arrays of length max_l + 1."""
    def __init__(self, max_l=8):
        self.max_l = max_l
        size = max_l + 1
        self.ql = [0.0] * size
        self.wl = [0.0] * size


def _default_sphmink(max_l=8):
    return MinkValResult(result=SphMinkData(max_l=max_l))


class SphericalMinkowskis:
    """Accumulates spherical harmonic coefficients for Minkowski tensors."""

    def __init__(self, max_l=8):
        self._max_l = max_l
        # Store d_lm coefficients: for each l, store m = 0..l as complex
        self._d = {}  # (l, m) -> complex
        for l in range(self._max_l + 1):
            for m in range(l + 1):
                self._d[(l, m)] = 0.0 + 0.0j
        self.total_area = 0.0

    def add_facets_batch(self, normals, areas):
        """Add contributions from multiple facets at once.

        Parameters
        ----------
        normals : (N, 3) array — unit normals
        areas : (N,) array — triangle areas
        """
        f = normals * areas[:, None]  # (N, 3)
        f_norms = np.linalg.norm(f, axis=1)
        safe_norms = np.where(f_norms > 0, f_norms, 1.0)
        f_normalized = f / safe_norms[:, None]

        cos_th = f_normalized[:, 2]
        phi = np.arctan2(f_normalized[:, 1], f_normalized[:, 0])
        theta = np.arccos(np.clip(cos_th, -1.0, 1.0))
        self.total_area += float(np.sum(f_norms))

        for l in range(self._max_l + 1):
            l_prefactor = np.sqrt(4.0 * np.pi / (2 * l + 1))
            for m in range(l + 1):
                ylm = _sph_harm(m, l, phi, theta)  # (N,) complex
                self._d[(l, m)] += np.sum(f_norms * l_prefactor * ylm)

    def add_facet(self, f):
        """Add a facet contribution (f = normal * area)."""
        area = np.linalg.norm(f)
        if area == 0:
            return
        f_normalized = f / area
        cos_th = f_normalized[2]
        phi = np.arctan2(f_normalized[1], f_normalized[0])
        self.total_area += area

        for l in range(self._max_l + 1):
            l_prefactor = np.sqrt(4.0 * np.pi / (2 * l + 1))
            for m in range(l + 1):
                theta = np.arccos(np.clip(cos_th, -1, 1))
                ylm = _sph_harm(m, l, phi, theta)
                self._d[(l, m)] += area * l_prefactor * ylm

    def ql(self, l):
        """Compute q_l rotation invariant."""
        if self.total_area == 0:
            return 0.0
        r = abs(self._d[(l, 0)])**2
        for m in range(1, l + 1):
            r += 2 * abs(self._d[(l, m)])**2
        return np.sqrt(r) / self.total_area

    def wl(self, l):
        """Compute w_l rotation invariant using Wigner 3j symbols."""
        if self.total_area == 0 or l % 2 != 0:
            return 0.0
        v = 0.0 + 0.0j

        for ma in range(-l, l + 1):
            for mb in range(-l, l + 1):
                mc = -(ma + mb)
                if abs(mc) > l:
                    continue

                # Wigner 3j symbol
                w3j = _wigner3j(l, l, l, ma, mb, mc)
                if w3j == 0.0:
                    continue

                # Get coefficients, handling negative m
                a = self._get_coeff(l, ma)
                b = self._get_coeff(l, mb)
                c = self._get_coeff(l, mc)

                v += w3j * a * b * c

        if abs(v.imag) > 1e-4:
            import sys
            print(f"large spurious imaginary component (l = {l}: "
                  f"{v.real}, {v.imag}i)", file=sys.stderr)

        absv = abs(v)
        if absv == 0:
            return 0.0
        sign = 1.0 if v.real >= 0 else -1.0
        return absv**(1.0 / 3.0) / self.total_area * sign

    def _get_coeff(self, l, m):
        """Get C_lm coefficient, handling negative m via conjugate relation."""
        if m >= 0:
            return self._d[(l, m)]
        else:
            val = np.conj(self._d[(l, -m)])
            if (-m) % 2:
                val = -val
            return val


def calculate_sphmink(surface, max_l=8):
    """Calculate spherical Minkowski tensors for each label.

    Parameters
    ----------
    surface : Triangulation
    max_l : int, optional
        Maximum spherical harmonic order. Default is 8 (matching C++ karambola).
        The output arrays ``ql`` and ``wl`` have length ``max_l + 1``.

    Raises
    ------
    ValueError
        If ``max_l < 0``.
    """
    if max_l < 0:
        raise ValueError(f"max_l must be >= 0, got {max_l}")
    if len(surface._faces) == 0:
        return {}

    unique_labels, inv = np.unique(surface._labels, return_inverse=True)
    L = len(unique_labels)

    f = surface._normals * surface._areas[:, None]  # (F, 3)
    f_norms = np.linalg.norm(f, axis=1)
    safe_norms = np.where(f_norms > 0, f_norms, 1.0)
    f_normalized = f / safe_norms[:, None]

    cos_th = f_normalized[:, 2]
    phi = np.arctan2(f_normalized[:, 1], f_normalized[:, 0])
    theta = np.arccos(np.clip(cos_th, -1.0, 1.0))

    total_areas = np.bincount(inv, weights=f_norms, minlength=L)

    sms = []
    for idx in range(L):
        sm = SphericalMinkowskis(max_l=max_l)
        sm.total_area = float(total_areas[idx])
        sms.append(sm)

    for l in range(max_l + 1):
        l_prefactor = np.sqrt(4.0 * np.pi / (2 * l + 1))
        for m in range(l + 1):
            ylm = _sph_harm(m, l, phi, theta)  # (F,) complex
            contrib = f_norms * l_prefactor * ylm
            re_sums = np.bincount(inv, weights=contrib.real, minlength=L)
            im_sums = np.bincount(inv, weights=contrib.imag, minlength=L)
            for idx in range(L):
                sms[idx]._d[(l, m)] = complex(re_sums[idx], im_sums[idx])

    results = {}
    for idx, lab in enumerate(unique_labels):
        sm = sms[idx]
        r = _default_sphmink(max_l=max_l)
        for l in range(max_l + 1):
            r.result.ql[l] = sm.ql(l)
            r.result.wl[l] = sm.wl(l)
        results[int(lab)] = r

    return results
