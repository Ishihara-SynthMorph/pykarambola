# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Keisuke Ishihara, Yajushi Khurana
# This file is part of pykarambola.
# See LICENSE for the full license text.
"""Multi-scale gradient-harmonic 2D Irreducible Minkowski Tensors.

By the coarea formula, integrating the binary boundary 2D IMT
:math:`\\psi_s(K_t)` across all intensity level sets :math:`t` yields a
threshold-free continuous 2D IMT density weighted by the local gradient
magnitude :math:`|\\nabla I|`:

.. math::

    \\psi_s^{\\text{grad}}(I; \\sigma) =
    \\int |\\nabla (G_\\sigma * I)(\\mathbf{x})|\\,
    e^{i s \\theta_{\\nabla I}(\\mathbf{x})}\\, d\\mathbf{x},

where :math:`\\theta_{\\nabla I} = \\operatorname{atan2}(\\partial_y (G_\\sigma * I),
\\partial_x (G_\\sigma * I))` is the local gradient orientation angle.

Sign convention relative to :func:`imt_image`
---------------------------------------------
In :func:`imt_image`, the default superlevel foreground ``analyze='white'``
(:math:`I \\ge t`) has outward unit normal :math:`\\mathbf{n} = -\\nabla I / |\\nabla I|`,
whereas the sublevel foreground ``analyze='black'`` (:math:`I < t`) has outward
unit normal :math:`+\\nabla I / |\\nabla I|`. Consequently, as
:math:`\\sigma \\to 0` and grid resolution refines:

- :math:`\\int \\text{imt\\_image}(I, t, \\text{analyze='black'})[\\text{'psi'}][s]\\, dt \\to +\\psi_s^{\\text{grad}}(I)`,
- :math:`\\int \\text{imt\\_image}(I, t, \\text{analyze='white'})[\\text{'psi'}][s]\\, dt \\to (-1)^s \\psi_s^{\\text{grad}}(I)`
  (identical sign for all even :math:`s`, opposite sign for odd :math:`s`),

and all rotation-invariant magnitudes ``q[s]``, ``w102_beta``, ``align_2_4``,
and cross-scale ``coherence[s]`` match identically under both conventions.
"""

from collections.abc import Iterator
import warnings

import numpy as np
from scipy.ndimage import correlate1d as _ndimage_correlate1d

from .imt2d import (
    _flat_columns_to_table,
    _parse_return_format,
    _parse_spacing,
    _validate_s_order,
)

_VALID_GRADIENT_BOUNDARIES = (
    "reflect",
    "nearest",
    "mirror",
    "wrap",
    "constant",
    "periodic",
)


def _validate_image_2d(image):
    """Validate 2D finite real scalar image and convert to float64."""
    raw = np.asarray(image)
    if raw.ndim != 2:
        raise ValueError(
            f"image must be 2D, got {raw.ndim}D array with shape {raw.shape}"
        )
    if (
        np.issubdtype(raw.dtype, np.complexfloating)
        or raw.dtype == object
        or not (np.issubdtype(raw.dtype, np.bool_) or np.issubdtype(raw.dtype, np.number))
    ):
        raise ValueError(f"image has unsupported dtype {raw.dtype}")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _parse_gradient_boundary(boundary):
    """Validate gradient boundary mode and map to scipy.ndimage mode."""
    if not isinstance(boundary, str) or boundary not in _VALID_GRADIENT_BOUNDARIES:
        raise ValueError(
            f"boundary must be one of {_VALID_GRADIENT_BOUNDARIES}, got {boundary!r}"
        )
    return "wrap" if boundary == "periodic" else boundary


def _parse_sigma(sigma):
    """Validate a single non-negative finite smoothing scale sigma."""
    if sigma is None or isinstance(sigma, (bool, np.bool_, str, bytes)):
        raise ValueError(f"sigma must be a non-negative finite scalar, got {sigma!r}")
    raw = np.asarray(sigma)
    if (
        raw.ndim != 0
        or raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.complexfloating)
        or raw.dtype == object
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValueError(f"sigma must be a non-negative finite scalar, got {sigma!r}")
    val = float(raw)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}")
    return val


def _parse_sigmas(sigmas):
    """Validate scalar or non-empty 1D sequence of non-negative finite sigmas."""
    if isinstance(sigmas, Iterator):
        sigmas = list(sigmas)
    if sigmas is None or isinstance(sigmas, (bool, np.bool_, str, bytes, dict, set, frozenset)):
        raise ValueError(
            f"sigmas must be a non-empty 1D sequence of finite numbers >= 0, got {sigmas!r}"
        )
    if not isinstance(sigmas, np.ndarray) and np.ndim(sigmas) == 1:
        if any(isinstance(x, (bool, np.bool_)) for x in sigmas):
            raise ValueError(
                f"sigmas must be a non-empty 1D sequence of finite numbers >= 0, got {sigmas!r}"
            )
    raw = np.asarray(sigmas)
    if (
        raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.complexfloating)
        or raw.dtype == object
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValueError(
            f"sigmas must be a non-empty 1D sequence of finite numbers >= 0, got {sigmas!r}"
        )
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.array([float(arr)], dtype=np.float64)
    elif arr.ndim != 1 or arr.size == 0:
        raise ValueError("sigmas must be a non-empty 1D sequence of finite numbers >= 0")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("sigmas must contain only finite values >= 0")
    return arr.copy()


def _parse_orders(orders):
    """Validate and deduplicate harmonic orders s >= 1, preserving order."""
    if isinstance(orders, Iterator):
        orders = list(orders)
    if orders is None or isinstance(orders, (bool, np.bool_, str, bytes, dict, set, frozenset)):
        raise ValueError(f"orders must be a non-empty sequence of integers >= 1, got {orders!r}")
    if isinstance(orders, np.ndarray) and orders.ndim == 0:
        if orders.dtype == np.bool_:
            raise ValueError(f"orders must be a non-empty sequence of integers >= 1, got {orders!r}")
        items = [orders.item()]
    elif np.ndim(orders) == 0:
        items = [orders]
    else:
        raw = np.asarray(orders)
        if raw.ndim != 1:
            raise ValueError(
                f"orders must be a scalar or 1D sequence of integers >= 1, got shape {raw.shape}"
            )
        items = list(orders)

    out = []
    seen = set()
    for v in items:
        try:
            sv = _validate_s_order(v)
        except ValueError as exc:
            raise ValueError(
                f"orders entries must be integers >= 1, got {v!r}"
            ) from exc
        if sv < 1:
            raise ValueError(f"orders entries must be integers >= 1, got {sv}")
        if sv not in seen:
            seen.add(sv)
            out.append(sv)
    if not out:
        raise ValueError("orders must be a non-empty sequence of integers >= 1")
    return tuple(out)


def _parse_eps(eps):
    """Validate positive finite regularization constant eps."""
    if eps is None or isinstance(eps, (bool, np.bool_, str, bytes)):
        raise ValueError(f"eps must be a positive finite float, got {eps!r}")
    raw = np.asarray(eps)
    if (
        raw.ndim != 0
        or raw.dtype == np.bool_
        or np.issubdtype(raw.dtype, np.complexfloating)
        or raw.dtype == object
        or not np.issubdtype(raw.dtype, np.number)
    ):
        raise ValueError(f"eps must be a positive finite float, got {eps!r}")
    val = float(raw)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"eps must be positive and finite, got {eps!r}")
    return val


def _format_scale_tag(val):
    """Format a sigma scalar into a deterministic identifier-safe suffix."""
    val_f = float(val)
    if abs(val_f) < 1e-12:
        return "0"
    s = f"{val_f:.6g}"
    if "e" not in s and "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace("-", "m").replace(".", "p").replace("+", "")


def _scale_tags(sigmas):
    """Return unique deterministic suffix tags matching sigmas order."""
    seen = set()
    tags = []
    for i, sig in enumerate(sigmas):
        tag = _format_scale_tag(sig)
        if tag in seen:
            tag = f"{tag}_{i}"
        seen.add(tag)
        tags.append(tag)
    return tags


def _gaussian_kernels_1d(sigma_pix, truncate=4.0):
    """Return 1D Gaussian smoothing kernel k0 and moment-normalized derivative k1.

    Using exact discrete first-moment normalization ``sum(k * k1) == 1``
    guarantees exact derivatives on linear ramps across all ``sigma_pix >= 0``
    and converges smoothly without underflow to second-order central
    differences ``[-0.5, 0.0, 0.5]`` as ``sigma_pix -> 0+``.
    """
    if sigma_pix <= 1e-6:
        k0 = np.array([1.0], dtype=np.float64)
        k1 = np.array([-0.5, 0.0, 0.5], dtype=np.float64)
        return k0, k1

    radius = max(1, int(truncate * sigma_pix + 0.5))
    k = np.arange(-radius, radius + 1, dtype=np.float64)
    w0 = np.exp(-0.5 * (k / sigma_pix) ** 2)
    k0 = w0 / float(np.sum(w0))

    w1 = np.zeros_like(k)
    nz = k != 0.0
    w1[nz] = np.exp(-0.5 * (k[nz] ** 2 - 1.0) / (sigma_pix ** 2))
    k1 = (k * w1) / float(np.sum((k ** 2) * w1))
    return k0, k1


def _gradient_field(arr, *, sigma, dx, dy, nd_mode, xy_order):
    """Compute Gaussian-smoothed physical partial derivatives (gx, gy)."""
    if arr.size == 0:
        empty = np.empty(arr.shape, dtype=np.float64)
        return empty, empty.copy()

    k0_x, k1_x = _gaussian_kernels_1d(sigma / dx)
    k0_y, k1_y = _gaussian_kernels_1d(sigma / dy)

    nx, ny = (arr.shape[0], arr.shape[1]) if xy_order else (arr.shape[1], arr.shape[0])
    rad_x = (k1_x.size - 1) // 2
    rad_y = (k1_y.size - 1) // 2
    if max(rad_x, rad_y) > 256 and (rad_x > 4 * nx or rad_y > 4 * ny):
        warnings.warn(
            f"Gaussian derivative kernel radius ({rad_x}, {rad_y}) exceeds 4x image "
            f"dimensions ({nx}, {ny}); note that sigma={sigma!r} is in physical units "
            f"matching spacing={(dy, dx) if not xy_order else (dx, dy)!r}.",
            UserWarning,
            stacklevel=3,
        )

    if xy_order:
        # axis 0 is x (dx), axis 1 is y (dy)
        tmp_y = arr if k0_y.size == 1 else _ndimage_correlate1d(arr, k0_y, axis=1, mode=nd_mode)
        gx = _ndimage_correlate1d(tmp_y, k1_x, axis=0, mode=nd_mode) / dx
        tmp_x = arr if k0_x.size == 1 else _ndimage_correlate1d(arr, k0_x, axis=0, mode=nd_mode)
        gy = _ndimage_correlate1d(tmp_x, k1_y, axis=1, mode=nd_mode) / dy
    else:
        # axis 0 is y (dy), axis 1 is x (dx)
        tmp_y = arr if k0_y.size == 1 else _ndimage_correlate1d(arr, k0_y, axis=0, mode=nd_mode)
        gx = _ndimage_correlate1d(tmp_y, k1_x, axis=1, mode=nd_mode) / dx
        tmp_x = arr if k0_x.size == 1 else _ndimage_correlate1d(arr, k0_x, axis=1, mode=nd_mode)
        gy = _ndimage_correlate1d(tmp_x, k1_y, axis=0, mode=nd_mode) / dy
    return gx, gy


def _complex_pow_ri(ux, uy, s):
    """Compute (Re, Im) of (ux + i*uy)**s via O(log s) binary exponentiation."""
    res_c = None
    res_s = None
    base_c = ux
    base_s = uy
    exp = s
    while exp > 0:
        if exp & 1:
            if res_c is None:
                res_c = base_c.copy()
                res_s = base_s.copy()
            else:
                res_c, res_s = (
                    res_c * base_c - res_s * base_s,
                    res_s * base_c + res_c * base_s,
                )
        exp >>= 1
        if exp > 0:
            base_c, base_s = (
                base_c * base_c - base_s * base_s,
                2.0 * base_c * base_s,
            )
    return res_c, res_s


def _iter_harmonic_components(m0, ux, uy, orders):
    """Yield (s, m_s_re, m_s_im) as contiguous float64 arrays using O(1) buffers."""
    max_s = max(orders)
    if max_s <= 16:
        order_set = set(orders)
        c_cur = ux
        s_cur = uy
        if 1 in order_set:
            yield 1, m0 * c_cur, m0 * s_cur
        for s in range(2, max_s + 1):
            c_nxt = c_cur * ux - s_cur * uy
            s_nxt = s_cur * ux + c_cur * uy
            c_cur, s_cur = c_nxt, s_nxt
            if s in order_set:
                yield s, m0 * c_cur, m0 * s_cur
    else:
        for s in orders:
            c_s, s_s = _complex_pow_ri(ux, uy, s)
            yield s, m0 * c_s, m0 * s_s


def imt_gradient_map(
    image,
    *,
    sigma=1.0,
    orders=(2, 3, 4),
    spacing=(1.0, 1.0),
    boundary="reflect",
    xy_order=False,
    eps=1e-12,
):
    """Compute spatially resolved gradient-harmonic 2D IMT density maps.

    Evaluates Gaussian-smoothed physical derivatives
    :math:`g_x = \\partial_x (G_\\sigma * I)` and
    :math:`g_y = \\partial_y (G_\\sigma * I)` and forms the local density maps
    :math:`m_0(\\mathbf{x}; \\sigma) = |\\nabla I|` and
    :math:`m_s(\\mathbf{x}; \\sigma) = |\\nabla I|\\, u(\\mathbf{x})^s`, where
    :math:`u = (g_x + i g_y) / (|\\nabla I| + \\epsilon)`.

    Note that ``m0`` and ``m[s]`` are densities per unit physical area;
    integrating over a domain :math:`\\Omega` multiplies pixel sums by
    ``dx * dy`` (as performed by :func:`imt_gradient_multiscale`).

    Parameters
    ----------
    image : (H, W) or (W, H) array_like
        2D scalar image. By default (``xy_order=False``), interpreted in
        standard NumPy/bioimage ``(row, col) = (y, x)`` order.
    sigma : float, optional
        Gaussian smoothing standard deviation in physical units matching
        ``spacing`` (default ``1.0``). ``sigma=0.0`` uses unsmoothed central
        differences.
    orders : int or 1D sequence of int, optional
        Harmonic orders :math:`s \\ge 1` to compute (default ``(2, 3, 4)``).
    spacing : float or 2-tuple of float, optional
        Physical pixel spacing matching ``image.shape`` order: ``(sy, sx)``
        when ``xy_order=False`` and ``(sx, sy)`` when ``xy_order=True``.
        Default ``(1.0, 1.0)``.
    boundary : {'reflect', 'nearest', 'mirror', 'wrap', 'constant', 'periodic'}, optional
        Boundary handling passed to separable 1D Gaussian derivative filtering
        (``'periodic'`` maps to ``'wrap'``). Default ``'reflect'``.
    xy_order : bool, optional
        If False (default), ``image`` is ``(row, col)`` with ``spacing=(sy, sx)``.
        If True, ``image`` is ``(x, y)`` with ``spacing=(sx, sy)``.
    eps : float, optional
        Positive stabilization constant in ``u = g / (|g| + eps)``.
        Default ``1e-12``.

    Returns
    -------
    dict
        Dictionary with keys ``'m0'`` (2D ``float64``), ``'m'`` (``dict[int, ndarray]``
        of 2D ``complex128`` maps), ``'gx'`` (2D ``float64``), ``'gy'`` (2D
        ``float64``), ``'sigma'`` (``float``), and ``'orders'`` (``tuple[int, ...]``).
    """
    arr = _validate_image_2d(image)
    sigma_f = _parse_sigma(sigma)
    orders_tup = _parse_orders(orders)
    dx, dy = _parse_spacing(spacing, xy_order)
    nd_mode = _parse_gradient_boundary(boundary)
    eps_f = _parse_eps(eps)

    gx, gy = _gradient_field(
        arr, sigma=sigma_f, dx=dx, dy=dy, nd_mode=nd_mode, xy_order=xy_order
    )
    m0 = np.hypot(gx, gy)
    denom = m0 + eps_f
    ux = gx / denom
    uy = gy / denom
    del denom
    m_raw = {
        s: re_s + 1j * im_s
        for s, re_s, im_s in _iter_harmonic_components(m0, ux, uy, orders_tup)
    }
    m = {s: m_raw[s] for s in orders_tup}
    return {
        "m0": m0,
        "m": m,
        "gx": gx,
        "gy": gy,
        "sigma": sigma_f,
        "orders": orders_tup,
    }


def imt_gradient_multiscale(
    image,
    *,
    sigmas=(1.0, 2.0, 4.0, 8.0),
    orders=(2, 3, 4),
    mask=None,
    spacing=(1.0, 1.0),
    boundary="reflect",
    xy_order=False,
    eps=1e-12,
):
    """Compute multi-scale gradient-harmonic 2D IMTs pooled over an image or ROI.

    Computes unmasked Gaussian-smoothed gradient density maps first at each
    scale in ``sigmas`` (preventing artificial border gradients along ROI
    boundaries), then pools :math:`\\psi_s(\\Omega; \\sigma) = \\sum_{\\mathbf{x} \\in \\Omega}
    m_s(\\mathbf{x}; \\sigma)\\, dx\\, dy` over ``mask`` (or the full image
    when ``mask=None``).

    Cross-order phase alignment ``align_2_4`` and cross-scale ``coherence``
    are evaluated on dimensionless normalized moments
    :math:`\\hat{\\psi}_s = \\psi_s / (\\psi_0 + \\epsilon)` to preserve contrast
    and physical-unit invariance. When ``n_pixels == 0`` (empty image or
    all-False ``mask``), ``psi_0`` and ``psi[s]`` are zero and normalized
    metrics (``psi_0_density``, ``q``, ``w102_beta``, ``align_2_4``,
    ``coherence``) are set to ``NaN``; non-empty constant regions yield
    ``psi_0_density = 0.0``, ``q[s] = 0.0``, ``w102_beta = 1.0``,
    ``align_2_4 = 0.0``, and ``coherence[s] = 0.0``.

    Parameters
    ----------
    image : (H, W) or (W, H) array_like
        2D scalar image.
    sigmas : float or 1D sequence of float, optional
        Gaussian derivative scales in physical units (default
        ``(1.0, 2.0, 4.0, 8.0)``).
    orders : int or 1D sequence of int, optional
        Harmonic orders :math:`s \\ge 1` to compute (default ``(2, 3, 4)``).
    mask : (H, W) or (W, H) bool array_like or None, optional
        Optional ROI mask over which gradient densities are pooled. When
        provided, gradients are still evaluated on the full unmasked image first.
    spacing : float or 2-tuple of float, optional
        Physical pixel spacing matching ``image.shape`` order. Default ``(1.0, 1.0)``.
    boundary : {'reflect', 'nearest', 'mirror', 'wrap', 'constant', 'periodic'}, optional
        Boundary handling for derivative convolutions (default ``'reflect'``).
    xy_order : bool, optional
        Axis order convention (default False for ``(row, col)``).
    eps : float, optional
        Positive stabilization constant (default ``1e-12``).

    Returns
    -------
    dict
        Multi-scale descriptor dictionary with keys ``'sigmas'``, ``'orders'``,
        ``'area'``, ``'n_pixels'``, ``'psi_0'``, ``'psi_0_density'``, ``'psi'``,
        ``'q'``, ``'coherence'``, ``'coherence_pairs'``, plus ``'w102_beta'``
        (when ``2 in orders``) and ``'align_2_4'`` (when ``2`` and ``4`` in
        ``orders``).
    """
    arr = _validate_image_2d(image)
    sigmas_arr = _parse_sigmas(sigmas)
    orders_tup = _parse_orders(orders)
    dx, dy = _parse_spacing(spacing, xy_order)
    nd_mode = _parse_gradient_boundary(boundary)
    eps_f = _parse_eps(eps)

    if mask is not None:
        mask_raw = np.asarray(mask)
        if mask_raw.ndim != 2 or mask_raw.shape != arr.shape:
            raise ValueError(
                f"mask must be a 2D array matching image shape {arr.shape}, got shape {mask_raw.shape}"
            )
        if (
            np.issubdtype(mask_raw.dtype, np.complexfloating)
            or mask_raw.dtype == object
            or not (np.issubdtype(mask_raw.dtype, np.bool_) or np.issubdtype(mask_raw.dtype, np.number))
        ):
            raise ValueError(f"mask has unsupported dtype {mask_raw.dtype}")
        if np.issubdtype(mask_raw.dtype, np.floating) and mask_raw.size > 0 and not np.all(np.isfinite(mask_raw)):
            raise ValueError("mask must contain only finite values")
        mask_bool = mask_raw.astype(bool, copy=False)
        n_pixels = int(np.count_nonzero(mask_bool))
    else:
        mask_bool = None
        n_pixels = int(arr.size)

    pixel_area = dx * dy
    area = float(n_pixels) * pixel_area
    k_len = int(sigmas_arr.size)
    coherence_pairs = [
        (float(sigmas_arr[k]), float(sigmas_arr[k + 1]))
        for k in range(k_len - 1)
    ]

    if n_pixels == 0:
        n_coh = max(k_len - 1, 0)
        out = {
            "sigmas": sigmas_arr,
            "orders": orders_tup,
            "area": 0.0,
            "n_pixels": 0,
            "psi_0": np.zeros(k_len, dtype=np.float64),
            "psi_0_density": np.full(k_len, np.nan, dtype=np.float64),
            "psi": {s: np.zeros(k_len, dtype=np.complex128) for s in orders_tup},
            "q": {s: np.full(k_len, np.nan, dtype=np.float64) for s in orders_tup},
        }
        if 2 in orders_tup:
            out["w102_beta"] = np.full(k_len, np.nan, dtype=np.float64)
        if 2 in orders_tup and 4 in orders_tup:
            out["align_2_4"] = np.full(k_len, np.nan, dtype=np.float64)
        out["coherence"] = {s: np.full(n_coh, np.nan, dtype=np.float64) for s in orders_tup}
        out["coherence_pairs"] = coherence_pairs
        return out

    psi_0 = np.empty(k_len, dtype=np.float64)
    psi_0_density = np.empty(k_len, dtype=np.float64)
    psi = {s: np.empty(k_len, dtype=np.complex128) for s in orders_tup}
    q = {s: np.empty(k_len, dtype=np.float64) for s in orders_tup}

    for k, sig in enumerate(sigmas_arr):
        gx, gy = _gradient_field(
            arr,
            sigma=float(sig),
            dx=dx,
            dy=dy,
            nd_mode=nd_mode,
            xy_order=xy_order,
        )
        m0 = np.hypot(gx, gy)
        denom = m0 + eps_f
        ux = gx / denom
        uy = gy / denom
        del gx, gy, denom
        if mask_bool is not None:
            m0 = m0[mask_bool]
            ux = ux[mask_bool]
            uy = uy[mask_bool]

        p0 = float(np.sum(m0)) * pixel_area
        psi_0[k] = p0
        psi_0_density[k] = (p0 / area) if area > 0.0 else 0.0

        for s, re_s, im_s in _iter_harmonic_components(m0, ux, uy, orders_tup):
            ps = complex(float(np.sum(re_s)), float(np.sum(im_s))) * pixel_area
            psi[s][k] = ps
            q[s][k] = float(abs(ps) / (p0 + eps_f))

    out = {
        "sigmas": sigmas_arr,
        "orders": orders_tup,
        "area": area,
        "n_pixels": n_pixels,
        "psi_0": psi_0,
        "psi_0_density": psi_0_density,
        "psi": psi,
        "q": q,
    }

    hat_psi = {s: psi[s] / (psi_0 + eps_f) for s in orders_tup}
    if 2 in orders_tup:
        q2 = q[2]
        out["w102_beta"] = (1.0 - q2) / (1.0 + q2)
    if 2 in orders_tup and 4 in orders_tup:
        h2 = hat_psi[2]
        h4 = hat_psi[4]
        out["align_2_4"] = np.real((h2 ** 2) * np.conj(h4)) / (
            (np.abs(h2) ** 2) * np.abs(h4) + eps_f
        )

    coherence = {}
    for s in orders_tup:
        if k_len >= 2:
            ha = hat_psi[s][:-1]
            hb = hat_psi[s][1:]
            coherence[s] = np.real(ha * np.conj(hb)) / (
                np.abs(ha) * np.abs(hb) + eps_f
            )
        else:
            coherence[s] = np.empty(0, dtype=np.float64)

    out["coherence"] = coherence
    out["coherence_pairs"] = coherence_pairs
    return out


def _build_gradient_label_columns(
    *,
    unique_labels,
    area_arr,
    n_pixels_arr,
    sigmas_arr,
    orders_tup,
    psi_0_mat,
    psi_0_density_mat,
    psi_mats,
    q_mats,
    w102_beta_mat,
    align_2_4_mat,
    coh_mats,
):
    """Build deterministic columnar dictionary for imt_gradient_label_image."""
    tags = _scale_tags(sigmas_arr)
    cols = {
        "label": np.ascontiguousarray(unique_labels),
        "area": np.ascontiguousarray(area_arr, dtype=np.float64),
        "n_pixels": np.ascontiguousarray(n_pixels_arr, dtype=np.int64),
    }
    for k, tag in enumerate(tags):
        cols[f"psi_0_s{tag}"] = np.ascontiguousarray(psi_0_mat[:, k], dtype=np.float64)
        cols[f"psi_0_density_s{tag}"] = np.ascontiguousarray(
            psi_0_density_mat[:, k], dtype=np.float64
        )
        for s in orders_tup:
            cols[f"psi_{s}_re_s{tag}"] = np.ascontiguousarray(
                psi_mats[s][:, k].real, dtype=np.float64
            )
            cols[f"psi_{s}_im_s{tag}"] = np.ascontiguousarray(
                psi_mats[s][:, k].imag, dtype=np.float64
            )
            cols[f"q_{s}_s{tag}"] = np.ascontiguousarray(q_mats[s][:, k], dtype=np.float64)
        if w102_beta_mat is not None:
            cols[f"w102_beta_s{tag}"] = np.ascontiguousarray(
                w102_beta_mat[:, k], dtype=np.float64
            )
        if align_2_4_mat is not None:
            cols[f"align_2_4_s{tag}"] = np.ascontiguousarray(
                align_2_4_mat[:, k], dtype=np.float64
            )

    for k in range(len(tags) - 1):
        tag_a, tag_b = tags[k], tags[k + 1]
        for s in orders_tup:
            cols[f"coh_{s}_s{tag_a}_s{tag_b}"] = np.ascontiguousarray(
                coh_mats[s][:, k], dtype=np.float64
            )
    return cols


def imt_gradient_label_image(
    image,
    labels,
    *,
    sigmas=(1.0, 2.0, 4.0, 8.0),
    orders=(2, 3, 4),
    spacing=(1.0, 1.0),
    boundary="reflect",
    xy_order=False,
    return_format="arrays",
    eps=1e-12,
):
    """Compute multi-scale gradient-harmonic 2D IMTs for every ROI in a label image.

    Unmasked gradient density maps are evaluated once per scale in ``sigmas``
    and pooled per non-zero label ID via single-pass ``np.bincount``.

    Parameters
    ----------
    image : (H, W) or (W, H) array_like
        2D scalar intensity image.
    labels : (H, W) or (W, H) array_like of int or bool
        2D label image matching ``image.shape`` where ``0`` / ``False`` is
        background and non-zero / ``True`` entries identify ROIs. Non-integer,
        non-boolean floating inputs trigger a warning and are cast to ``int64``.
    sigmas : float or 1D sequence of float, optional
        Gaussian derivative scales in physical units (default
        ``(1.0, 2.0, 4.0, 8.0)``).
    orders : int or 1D sequence of int, optional
        Harmonic orders :math:`s \\ge 1` to compute (default ``(2, 3, 4)``).
    spacing : float or 2-tuple of float, optional
        Physical pixel spacing matching ``image.shape`` order. Default ``(1.0, 1.0)``.
    boundary : {'reflect', 'nearest', 'mirror', 'wrap', 'constant', 'periodic'}, optional
        Boundary handling for derivative convolutions (default ``'reflect'``).
    xy_order : bool, optional
        Axis order convention (default False for ``(row, col)``).
    return_format : {'arrays', 'dict', 'table'}, optional
        Output container:

        - ``'arrays'`` (default): flat columnar ``dict[str, 1D ndarray]``.
        - ``'dict'``: ``dict[int, dict]`` matching per-ROI :func:`imt_gradient_multiscale`.
        - ``'table'``: 1D NumPy structured array with the same columns as ``'arrays'``.
    eps : float, optional
        Positive stabilization constant (default ``1e-12``).

    Returns
    -------
    dict or np.ndarray
        Per-label multi-scale gradient-harmonic descriptors in ``return_format``.
    """
    arr = _validate_image_2d(image)
    sigmas_arr = _parse_sigmas(sigmas)
    orders_tup = _parse_orders(orders)
    dx, dy = _parse_spacing(spacing, xy_order)
    nd_mode = _parse_gradient_boundary(boundary)
    return_format = _parse_return_format(return_format)
    eps_f = _parse_eps(eps)

    lbl = np.asarray(labels)
    if lbl.ndim != 2 or lbl.shape != arr.shape:
        raise ValueError(
            f"labels must be a 2D array matching image shape {arr.shape}, got shape {lbl.shape}"
        )
    if lbl.dtype == np.bool_:
        lbl = lbl.astype(np.uint8)
    elif not np.issubdtype(lbl.dtype, np.integer):
        if np.issubdtype(lbl.dtype, np.floating):
            if lbl.size > 0 and not np.all(np.isfinite(lbl)):
                raise ValueError("labels must contain only finite values")
            warnings.warn(
                f"labels has dtype {lbl.dtype}; converting to int. "
                "Pass an integer or bool array to suppress this warning.",
                stacklevel=2,
            )
            lbl = lbl.astype(np.int64)
        else:
            raise ValueError(f"labels has unsupported dtype {lbl.dtype}")

    k_len = int(sigmas_arr.size)
    n_coh = max(k_len - 1, 0)
    pixel_area = dx * dy

    def _empty_result():
        if return_format == "dict":
            return {}
        cols = _build_gradient_label_columns(
            unique_labels=np.empty(0, dtype=np.int64),
            area_arr=np.empty(0, dtype=np.float64),
            n_pixels_arr=np.empty(0, dtype=np.int64),
            sigmas_arr=sigmas_arr,
            orders_tup=orders_tup,
            psi_0_mat=np.empty((0, k_len), dtype=np.float64),
            psi_0_density_mat=np.empty((0, k_len), dtype=np.float64),
            psi_mats={s: np.empty((0, k_len), dtype=np.complex128) for s in orders_tup},
            q_mats={s: np.empty((0, k_len), dtype=np.float64) for s in orders_tup},
            w102_beta_mat=np.empty((0, k_len), dtype=np.float64) if 2 in orders_tup else None,
            align_2_4_mat=(
                np.empty((0, k_len), dtype=np.float64)
                if (2 in orders_tup and 4 in orders_tup)
                else None
            ),
            coh_mats={s: np.empty((0, n_coh), dtype=np.float64) for s in orders_tup},
        )
        return cols if return_format == "arrays" else _flat_columns_to_table(cols)

    flat_lbl = np.ascontiguousarray(lbl).ravel()
    if flat_lbl.size == 0:
        return _empty_result()

    min_all = int(flat_lbl.min())
    max_all = int(flat_lbl.max())
    if min_all == 0 and max_all == 0:
        return _empty_result()

    if min_all >= 0 and max_all <= max(flat_lbl.size, 65536):
        counts_all = np.bincount(flat_lbl, minlength=max_all + 1)
        unique_labels = (np.flatnonzero(counts_all[1:]) + 1).astype(np.int64)
        n_lab = int(unique_labels.size)
        n_pixels_arr = counts_all[unique_labels].astype(np.int64)

        def _pool_weights(w):
            return np.bincount(flat_lbl, weights=w.ravel(), minlength=max_all + 1)[unique_labels]
    else:
        nz_idx = np.flatnonzero(flat_lbl)
        nz_vals = flat_lbl[nz_idx]
        unique_raw = np.unique(nz_vals)
        label_dtype = (
            np.uint64
            if unique_raw.dtype == np.uint64 and int(unique_raw[-1]) >= (1 << 63)
            else np.int64
        )
        unique_labels = unique_raw.astype(label_dtype, copy=False)
        n_lab = int(unique_labels.size)
        nz_inv = np.searchsorted(unique_raw, nz_vals)
        n_pixels_arr = np.bincount(nz_inv, minlength=n_lab).astype(np.int64)

        def _pool_weights(w):
            return np.bincount(nz_inv, weights=w.ravel()[nz_idx], minlength=n_lab)

    area_arr = n_pixels_arr.astype(np.float64) * pixel_area
    safe_area = np.where(area_arr > 0.0, area_arr, 1.0)
    psi_0_mat = np.empty((n_lab, k_len), dtype=np.float64)
    psi_0_density_mat = np.empty((n_lab, k_len), dtype=np.float64)
    psi_mats = {s: np.empty((n_lab, k_len), dtype=np.complex128) for s in orders_tup}
    q_mats = {s: np.empty((n_lab, k_len), dtype=np.float64) for s in orders_tup}

    for k, sig in enumerate(sigmas_arr):
        gx, gy = _gradient_field(
            arr,
            sigma=float(sig),
            dx=dx,
            dy=dy,
            nd_mode=nd_mode,
            xy_order=xy_order,
        )
        m0 = np.hypot(gx, gy)
        denom = m0 + eps_f
        ux = gx / denom
        uy = gy / denom
        del gx, gy, denom

        p0 = _pool_weights(m0) * pixel_area
        psi_0_mat[:, k] = p0
        psi_0_density_mat[:, k] = np.where(area_arr > 0.0, p0 / safe_area, 0.0)

        for s, re_s, im_s in _iter_harmonic_components(m0, ux, uy, orders_tup):
            re_sum = _pool_weights(re_s) * pixel_area
            im_sum = _pool_weights(im_s) * pixel_area
            ps = re_sum + 1j * im_sum
            psi_mats[s][:, k] = ps
            q_mats[s][:, k] = np.abs(ps) / (p0 + eps_f)

    hat_psi_mats = {s: psi_mats[s] / (psi_0_mat + eps_f) for s in orders_tup}

    w102_beta_mat = None
    if 2 in orders_tup:
        q2 = q_mats[2]
        w102_beta_mat = (1.0 - q2) / (1.0 + q2)

    align_2_4_mat = None
    if 2 in orders_tup and 4 in orders_tup:
        h2 = hat_psi_mats[2]
        h4 = hat_psi_mats[4]
        align_2_4_mat = np.real((h2 ** 2) * np.conj(h4)) / (
            (np.abs(h2) ** 2) * np.abs(h4) + eps_f
        )

    coh_mats = {}
    for s in orders_tup:
        if k_len >= 2:
            ha = hat_psi_mats[s][:, :-1]
            hb = hat_psi_mats[s][:, 1:]
            coh_mats[s] = np.real(ha * np.conj(hb)) / (
                np.abs(ha) * np.abs(hb) + eps_f
            )
        else:
            coh_mats[s] = np.empty((n_lab, 0), dtype=np.float64)

    if return_format == "dict":
        coherence_pairs = [
            (float(sigmas_arr[k]), float(sigmas_arr[k + 1]))
            for k in range(k_len - 1)
        ]
        out = {}
        for i in range(n_lab):
            entry = {
                "sigmas": sigmas_arr.copy(),
                "orders": orders_tup,
                "area": float(area_arr[i]),
                "n_pixels": int(n_pixels_arr[i]),
                "psi_0": psi_0_mat[i].copy(),
                "psi_0_density": psi_0_density_mat[i].copy(),
                "psi": {s: psi_mats[s][i].copy() for s in orders_tup},
                "q": {s: q_mats[s][i].copy() for s in orders_tup},
            }
            if w102_beta_mat is not None:
                entry["w102_beta"] = w102_beta_mat[i].copy()
            if align_2_4_mat is not None:
                entry["align_2_4"] = align_2_4_mat[i].copy()
            entry["coherence"] = {s: coh_mats[s][i].copy() for s in orders_tup}
            entry["coherence_pairs"] = list(coherence_pairs)
            out[int(unique_labels[i])] = entry
        return out

    cols = _build_gradient_label_columns(
        unique_labels=unique_labels,
        area_arr=area_arr,
        n_pixels_arr=n_pixels_arr,
        sigmas_arr=sigmas_arr,
        orders_tup=orders_tup,
        psi_0_mat=psi_0_mat,
        psi_0_density_mat=psi_0_density_mat,
        psi_mats=psi_mats,
        q_mats=q_mats,
        w102_beta_mat=w102_beta_mat,
        align_2_4_mat=align_2_4_mat,
        coh_mats=coh_mats,
    )
    return cols if return_format == "arrays" else _flat_columns_to_table(cols)


__all__ = [
    "imt_gradient_label_image",
    "imt_gradient_map",
    "imt_gradient_multiscale",
]
