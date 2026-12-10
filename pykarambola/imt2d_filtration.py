"""Multi-scale 2D Minkowski filtrations (Euclidean SDF & intensity quantiles).

Built cleanly on top of :mod:`pykarambola.imt2d` with pure NumPy/SciPy
dependencies:

- :func:`imt_sdf_filtration`: Exact tight-bbox padded Euclidean Signed Distance
  Field (SDF) filtration emitting scale-normalized Steiner non-convexity
  residuals, erosion/protrusion spectra, and persistent Euler Characteristic
  Curves (ECC).
- :func:`imt_quantile_filtration`: Intensity-quantile threshold filtration for
  continuous microscopy / probability / chromatin images.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import (
    distance_transform_edt as _ndimage_edt,
    gaussian_filter as _ndimage_gaussian_filter,
    label as _ndimage_label,
)

from .imt2d import (
    _flat_columns_to_table,
    _parse_compute_2d,
    _parse_flags,
    _parse_n_jobs,
    _parse_return_format,
    _parse_spacing,
    _validate_max_s,
    imt_image,
)

_trapezoid = getattr(np, "trapezoid", None)
if _trapezoid is None:  # NumPy < 2.0
    _trapezoid = np.trapz

_DEFAULT_SDF_RADII_NORM = (-0.4, -0.2, -0.1, 0.0, 0.2, 0.4, 0.6, 0.8)


def _format_radius_tag(val):
    """Format a radius scalar into a deterministic identifier-safe suffix."""
    val_f = float(val)
    if abs(val_f) < 1e-12:
        return "0"
    s = f"{val_f:.6g}"
    if "e" not in s and "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace("-", "m").replace(".", "p").replace("+", "")


def _parse_radii(radii, normalize):
    """Validate normalize mode and radii sequence."""
    if normalize not in ("auto", None):
        raise ValueError(f"normalize must be 'auto' or None, got {normalize!r}")
    if radii is None:
        if normalize == "auto":
            return np.asarray(_DEFAULT_SDF_RADII_NORM, dtype=np.float64)
        return np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)

    if isinstance(radii, (bool, np.bool_)) or np.isscalar(radii):
        if isinstance(radii, (bool, np.bool_)) or not isinstance(radii, (int, float, np.integer, np.floating)):
            raise ValueError(f"radii must be a 1D sequence of finite floats, got {radii!r}")
        arr = np.array([float(radii)], dtype=np.float64)
    else:
        arr = np.asarray(radii, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("radii must be a non-empty 1D sequence of finite floats")
    return arr.copy()


def _mask_to_directional_sdf_xy(mask_xy, dx, dy):
    """Build exact directional half-pixel-centered Euclidean SDF from boolean mask."""
    m = np.asarray(mask_xy, dtype=bool)
    if not np.any(m):
        return np.full(m.shape, -max(dx, dy), dtype=np.float64)
    if np.all(m):
        return np.full(m.shape, max(dx, dy), dtype=np.float64)

    if abs(dx - dy) <= 1e-12 * max(dx, dy):
        h = 0.5 * (dx + dy)
        edt_in = _ndimage_edt(m, sampling=(dx, dy))
        edt_out = _ndimage_edt(~m, sampling=(dx, dy))
        return np.where(m, edt_in - 0.5 * h, -(edt_out - 0.5 * h))

    edt_in, idx_in = _ndimage_edt(m, sampling=(dx, dy), return_indices=True)
    edt_out, idx_out = _ndimage_edt(~m, sampling=(dx, dy), return_indices=True)
    nx, ny = m.shape
    gx = np.arange(nx, dtype=np.float64)[:, None]
    gy = np.arange(ny, dtype=np.float64)[None, :]

    def _half_step(edt_arr, idx_arr, active):
        ux = np.where(active, (gx - idx_arr[0]) * dx, 0.0)
        uy = np.where(active, (gy - idx_arr[1]) * dy, 0.0)
        d_safe = np.where(active & (edt_arr > 0.0), edt_arr, 1.0)
        return 0.5 * np.hypot((ux / d_safe) * dx, (uy / d_safe) * dy)

    hs_in = _half_step(edt_in, idx_in, m)
    hs_out = _half_step(edt_out, idx_out, ~m)
    return np.where(m, edt_in - hs_in, -(edt_out - hs_out))


def _probability_to_sdf_xy(prob_xy, dx, dy, smooth_sigma, pad_x, pad_y):
    """Convert a [0, 1] probability map in (nx, ny) order into a padded Euclidean SDF."""
    p_pad = np.pad(
        np.asarray(prob_xy, dtype=np.float64),
        ((pad_x, pad_x), (pad_y, pad_y)),
        mode="constant",
        constant_values=0.0,
    )
    fg = p_pad >= 0.5
    h = float(np.sqrt(dx * dy))
    if not np.any(fg):
        return -np.full_like(p_pad, float(max(pad_x * dx, pad_y * dy)) + h, dtype=np.float64)

    sdf = _mask_to_directional_sdf_xy(fg, dx, dy)

    # Refine strict 4-connected transition band when strong smooth probability gradients exist
    soft = (p_pad > 0.02) & (p_pad < 0.98)
    has_bg_nbr = np.zeros_like(fg)
    has_bg_nbr[1:, :] |= ~fg[:-1, :]
    has_bg_nbr[:-1, :] |= ~fg[1:, :]
    has_bg_nbr[:, 1:] |= ~fg[:, :-1]
    has_bg_nbr[:, :-1] |= ~fg[:, 1:]

    has_fg_nbr = np.zeros_like(fg)
    has_fg_nbr[1:, :] |= fg[:-1, :]
    has_fg_nbr[:-1, :] |= fg[1:, :]
    has_fg_nbr[:, 1:] |= fg[:, :-1]
    has_fg_nbr[:, :-1] |= fg[:, 1:]

    boundary_band = soft & ((fg & has_bg_nbr) | (~fg & has_fg_nbr))
    if np.any(boundary_band):
        gx, gy = np.gradient(p_pad, dx, dy)
        gmag = np.hypot(gx, gy)
        use = boundary_band & (gmag > 0.05 / max(dx, dy))
        if np.any(use):
            max_step = 2.0 * np.abs(sdf[use])
            raw_sub = (p_pad[use] - 0.5) / gmag[use]
            sdf[use] = np.where(
                fg[use],
                np.clip(raw_sub, 0.0, max_step),
                np.clip(raw_sub, -max_step, 0.0),
            )

    if smooth_sigma > 0.0:
        sdf_sm = _ndimage_gaussian_filter(sdf, sigma=(smooth_sigma, smooth_sigma), mode="nearest")
        band = max(2.5 * h, 3.0 * smooth_sigma * h)
        alpha = np.exp(-0.5 * (sdf / band) ** 2)
        sdf_blend = alpha * sdf_sm + (1.0 - alpha) * sdf
        if np.max(sdf_blend) > 0.0:
            sdf = sdf_blend
    return sdf


def _binary_mask_to_sdf_xy(mask_xy, dx, dy, smooth_sigma):
    """Build a directional half-pixel-centered Euclidean SDF from a padded boolean mask."""
    sdf = _mask_to_directional_sdf_xy(mask_xy, dx, dy)
    h = float(np.sqrt(dx * dy))
    if smooth_sigma > 0.0 and np.any(mask_xy):
        sdf_sm = _ndimage_gaussian_filter(sdf, sigma=(smooth_sigma, smooth_sigma), mode="nearest")
        band = max(2.5 * h, 3.0 * smooth_sigma * h)
        alpha = np.exp(-0.5 * (sdf / band) ** 2)
        sdf_blend = alpha * sdf_sm + (1.0 - alpha) * sdf
        if np.max(sdf_blend) > 0.0:
            sdf = sdf_blend
    return sdf


def _sdf_summary_schema(radii_arr, max_s, include_label=True, label_dtype=np.int64):
    """Deterministic ordered list of (col_name, dtype) pairs for summarize=True."""
    cols = []
    if include_label:
        cols.append(("label", label_dtype))
    cols.extend([
        ("area", np.float64),
        ("perimeter", np.float64),
        ("isoper", np.float64),
        ("euler_0", np.float64),
        ("w102_beta", np.float64),
        ("w020_beta", np.float64),
    ])
    for s in range(2, max_s + 1):
        cols.append((f"q_{s}", np.float64))
    # Selective bispectrum + chirality at base r = 0 (indices 2..max_s-2)
    for s in range(2, max_s - 1):
        cols.append((f"bispectrum_{s}_re", np.float64))
        cols.append((f"bispectrum_{s}_im", np.float64))
    cols.extend([
        ("bispectrum_even_odd_re", np.float64),
        ("bispectrum_even_odd_im", np.float64),
        ("chirality", np.float64),
        ("chirality_index", np.float64),
        ("inradius", np.float64),
        ("equiv_radius", np.float64),
        ("inradius_ratio", np.float64),
        ("steiner_area_auc", np.float64),
        ("steiner_perim_auc", np.float64),
        ("steiner_area_min", np.float64),
        ("steiner_perim_min", np.float64),
        ("erosion_area_auc", np.float64),
        ("delta_w102_beta_core", np.float64),
    ])
    for s in range(2, max_s + 1):
        cols.append((f"delta_q_{s}_core", np.float64))
    cols.extend([
        ("ecc_total_variation", np.float64),
        ("ecc_min", np.float64),
        ("ecc_max", np.float64),
    ])
    seen = set()
    for i, r in enumerate(radii_arr):
        tag = _format_radius_tag(r)
        if tag in seen:
            tag = f"{tag}_{i}"
        seen.add(tag)
        cols.append((f"ecc_{tag}", np.float64))
    return cols


def _sdf_curves_to_table(cols, max_s, has_label):
    """Convert stacked SDF curve dictionary into a long-format 1D structured table."""
    radii_norm = cols["radii_norm"]
    t_len = int(radii_norm.size)
    n_obj = int(cols["area"].shape[0])
    total = n_obj * t_len
    flat = {}
    if has_label:
        flat["label"] = np.repeat(cols["label"], t_len)
    flat["radius_idx"] = (
        np.tile(np.arange(t_len, dtype=np.int64), n_obj) if n_obj > 0 else np.empty(0, dtype=np.int64)
    )
    flat["radius_norm"] = (
        np.tile(radii_norm.astype(np.float64), n_obj) if n_obj > 0 else np.empty(0, dtype=np.float64)
    )
    flat["radius_phys"] = np.ascontiguousarray(cols["radii_phys"].reshape(total), dtype=np.float64)
    for k in ("area", "perimeter", "euler", "w102_beta", "isoper", "steiner_area", "steiner_perim"):
        flat[k] = np.ascontiguousarray(cols[k].reshape(total), dtype=np.float64)
    flat["inradius"] = np.repeat(cols["inradius"].astype(np.float64), t_len)
    flat["equiv_radius"] = np.repeat(cols["equiv_radius"].astype(np.float64), t_len)
    q_flat = cols["q"].reshape(total, max_s + 1)
    psi_flat = cols["psi"].reshape(total, max_s + 1)
    for s in range(max_s + 1):
        flat[f"q_{s}"] = np.ascontiguousarray(q_flat[:, s], dtype=np.float64)
    for s in range(max_s + 1):
        flat[f"psi_{s}_re"] = np.ascontiguousarray(psi_flat[:, s].real, dtype=np.float64)
        flat[f"psi_{s}_im"] = np.ascontiguousarray(psi_flat[:, s].imag, dtype=np.float64)
    return _flat_columns_to_table(flat)


def _compute_single_sdf_curves_and_summary(
    sdf_eval,
    *,
    dx,
    dy,
    radii_arr,
    normalize,
    max_s,
    method,
    connect,
    summarize,
    extend_pad_cb=None,
):
    """Evaluate SDF filtration curves and optional ML summary for one object."""
    r_in = float(np.max(sdf_eval)) if sdf_eval.size > 0 else 0.0
    if r_in < 0.0:
        r_in = 0.0

    # Base r = 0 evaluation (explicitly listing bispectrum keys because preset expansion excludes peers when mixed)
    base_compute = (
        [
            "imt",
            "euler",
            "w020_beta",
            "bispectrum",
            "bispectrum_even_odd",
            "chirality",
            "chirality_index",
        ]
        if summarize
        else ["imt", "euler"]
    )
    res0 = imt_image(
        sdf_eval,
        threshold=0.0,
        spacing=(dx, dy),
        boundary=None,
        method=method,
        connect=connect,
        max_s=max_s,
        xy_order=True,
        compute=base_compute,
        center="reference_centroid",
    )
    a0 = float(res0["area"])
    p0 = float(res0["perimeter"])
    r_eq = float(np.sqrt(a0 / np.pi)) if a0 > 0.0 else 0.0

    if normalize == "auto":
        r_phys = np.where(
            radii_arr > 0.0,
            radii_arr * r_in,
            np.where(radii_arr < 0.0, radii_arr * r_eq, 0.0),
        )
    else:
        r_phys = radii_arr.copy()

    # Ensure bounding box padding is strictly sufficient for the widest dilation
    min_r = float(np.min(r_phys)) if r_phys.size > 0 else 0.0
    if extend_pad_cb is not None and min_r < 0.0:
        border_vals = np.concatenate([
            sdf_eval[0, :], sdf_eval[-1, :], sdf_eval[:, 0], sdf_eval[:, -1]
        ])
        max_border = float(np.max(border_vals)) if border_vals.size > 0 else 0.0
        if max_border >= min_r - 0.5 * max(dx, dy):
            sdf_eval = extend_pad_cb(-min_r)
            r_in = float(np.max(sdf_eval)) if sdf_eval.size > 0 else 0.0
            if r_in < 0.0:
                r_in = 0.0
            res0 = imt_image(
                sdf_eval,
                threshold=0.0,
                spacing=(dx, dy),
                boundary=None,
                method=method,
                connect=connect,
                max_s=max_s,
                xy_order=True,
                compute=base_compute,
                center="reference_centroid",
            )
            a0 = float(res0["area"])
            p0 = float(res0["perimeter"])
            r_eq = float(np.sqrt(a0 / np.pi)) if a0 > 0.0 else 0.0
            if normalize == "auto":
                r_phys = np.where(
                    radii_arr > 0.0,
                    radii_arr * r_in,
                    np.where(radii_arr < 0.0, radii_arr * r_eq, 0.0),
                )

    # Batch sweep thresholds (+ core probe 0.5 * r_in when summarizing)
    need_mid = bool(summarize and r_in > 0.0)
    if need_mid:
        r_mid = 0.5 * r_in
        thr_all = np.concatenate([r_phys, np.array([r_mid], dtype=np.float64)])
    else:
        thr_all = r_phys

    sweep = imt_image(
        sdf_eval,
        threshold=thr_all,
        spacing=(dx, dy),
        boundary=None,
        method=method,
        connect=connect,
        max_s=max_s,
        xy_order=True,
        compute=["imt", "euler"],
        center="reference_centroid",
    )

    t_len = radii_arr.size
    areas = sweep["area"][:t_len].copy()
    perims = sweep["perimeter"][:t_len].copy()
    eulers = sweep["euler"][:t_len].copy()
    betas = sweep["w102_beta"][:t_len].copy()
    isopers = sweep["isoper"][:t_len].copy()
    psis = sweep["psi"][:t_len].copy()
    qs = sweep["q"][:t_len].copy()

    # Exact Steiner residuals: 0 for convex body when d = -r_phys > 0
    steiner_area = np.full(t_len, np.nan, dtype=np.float64)
    steiner_perim = np.full(t_len, np.nan, dtype=np.float64)
    zero_mask = r_phys == 0.0
    if np.any(zero_mask):
        steiner_area[zero_mask] = 0.0
        steiner_perim[zero_mask] = 0.0
    neg_mask = r_phys < 0.0
    if np.any(neg_mask):
        d = -r_phys[neg_mask]
        if a0 > 0.0:
            expected_a = a0 + p0 * d + np.pi * (d ** 2)
            steiner_area[neg_mask] = (areas[neg_mask] - expected_a) / a0
        if p0 > 0.0:
            expected_p = p0 + 2.0 * np.pi * d
            steiner_perim[neg_mask] = (perims[neg_mask] - expected_p) / p0

    if not summarize:
        return {
            "radii_norm": radii_arr.copy(),
            "radii_phys": r_phys,
            "area": areas,
            "perimeter": perims,
            "euler": eulers,
            "w102_beta": betas,
            "isoper": isopers,
            "psi": psis,
            "q": qs,
            "steiner_area": steiner_area,
            "steiner_perim": steiner_perim,
            "inradius": r_in,
            "equiv_radius": r_eq,
        }

    # Build compact E(2)- and scale-invariant ML summary
    out = {
        "area": a0,
        "perimeter": p0,
        "isoper": float(res0["isoper"]),
        "euler_0": float(res0["euler"]),
        "w102_beta": float(res0["w102_beta"]),
        "w020_beta": float(res0["w020_beta"]),
        "inradius": r_in,
        "equiv_radius": r_eq,
        "inradius_ratio": (r_in / r_eq) if r_eq > 0.0 else np.nan,
    }
    q0 = res0["q"]
    for s in range(2, max_s + 1):
        out[f"q_{s}"] = float(q0[s])

    bisp = res0["bispectrum"]
    for idx, s in enumerate(range(2, max_s - 1)):
        out[f"bispectrum_{s}_re"] = float(bisp[idx].real)
        out[f"bispectrum_{s}_im"] = float(bisp[idx].imag)
    eo = complex(res0["bispectrum_even_odd"])
    out["bispectrum_even_odd_re"] = float(eo.real)
    out["bispectrum_even_odd_im"] = float(eo.imag)
    out["chirality"] = float(res0["chirality"])
    out["chirality_index"] = float(res0["chirality_index"])

    # Steiner AUC & minima over negative radii (normalized against R_eq)
    if np.any(neg_mask):
        u_neg = (-r_phys[neg_mask] / r_eq) if r_eq > 0.0 else -radii_arr[neg_mask]
        ord_neg = np.argsort(u_neg)
        u_sorted = u_neg[ord_neg]
        ya = steiner_area[neg_mask][ord_neg]
        yp = steiner_perim[neg_mask][ord_neg]
        if a0 > 0.0 and np.all(np.isfinite(ya)):
            out["steiner_area_auc"] = float(_trapezoid(
                np.concatenate([[0.0], ya]), np.concatenate([[0.0], u_sorted])
            ))
            out["steiner_area_min"] = float(np.min(ya))
        else:
            out["steiner_area_auc"] = np.nan
            out["steiner_area_min"] = np.nan
        if p0 > 0.0 and np.all(np.isfinite(yp)):
            out["steiner_perim_auc"] = float(_trapezoid(
                np.concatenate([[0.0], yp]), np.concatenate([[0.0], u_sorted])
            ))
            out["steiner_perim_min"] = float(np.min(yp))
        else:
            out["steiner_perim_auc"] = np.nan
            out["steiner_perim_min"] = np.nan
    else:
        out["steiner_area_auc"] = np.nan
        out["steiner_perim_auc"] = np.nan
        out["steiner_area_min"] = np.nan
        out["steiner_perim_min"] = np.nan

    # Erosion area retention AUC in u in [0, 1] anchored at (0, 1) and (1, 0)
    pos_mask = r_phys > 0.0
    if a0 > 0.0 and r_in > 0.0 and np.any(pos_mask):
        u_pos = r_phys[pos_mask] / r_in
        y_frac = areas[pos_mask] / a0
        keep = (u_pos > 0.0) & (u_pos < 1.0)
        if np.any(keep):
            u_mid = u_pos[keep]
            y_mid = y_frac[keep]
            ord_p = np.argsort(u_mid)
            u_curve = np.concatenate([[0.0], u_mid[ord_p], [1.0]])
            y_curve = np.concatenate([[1.0], y_mid[ord_p], [0.0]])
            out["erosion_area_auc"] = float(_trapezoid(y_curve, u_curve))
        else:
            out["erosion_area_auc"] = np.nan
    else:
        out["erosion_area_auc"] = np.nan

    # Core vs boundary anisotropy shift at 0.5 * inradius
    if need_mid:
        beta_mid = float(sweep["w102_beta"][t_len])
        q_mid = sweep["q"][t_len]
        out["delta_w102_beta_core"] = beta_mid - float(res0["w102_beta"])
        for s in range(2, max_s + 1):
            out[f"delta_q_{s}_core"] = float(q_mid[s]) - float(q0[s])
    else:
        out["delta_w102_beta_core"] = np.nan
        for s in range(2, max_s + 1):
            out[f"delta_q_{s}_core"] = np.nan

    # Persistent Euler Characteristic Curve stats
    ord_all = np.argsort(radii_arr)
    ecc_sorted = eulers[ord_all]
    out["ecc_total_variation"] = (
        float(np.sum(np.abs(np.diff(ecc_sorted)))) if ecc_sorted.size >= 2 else 0.0
    )
    out["ecc_min"] = float(np.min(ecc_sorted))
    out["ecc_max"] = float(np.max(ecc_sorted))
    seen = set()
    for i, r in enumerate(radii_arr):
        tag = _format_radius_tag(r)
        if tag in seen:
            tag = f"{tag}_{i}"
        seen.add(tag)
        out[f"ecc_{tag}"] = float(eulers[i])
    return out


def imt_sdf_filtration(
    image_or_labels,
    *,
    radii=None,
    normalize="auto",
    input_type="auto",
    spacing=(1.0, 1.0),
    max_s=6,
    smooth_sigma=0.7,
    method="interpolated",
    connect="white",
    xy_order=False,
    autolabel=False,
    connectivity=1,
    summarize=True,
    return_format="arrays",
    n_jobs=1,
):
    """Compute multi-scale Euclidean SDF filtration IMTs & Steiner/ECC signatures.

    Accepts either a 2D integer/boolean label image (analyzing each foreground
    object in an isolated, dilation-padded tight bounding box) or a single 2D
    continuous probability/logit/SDF float image.

    Parameters
    ----------
    image_or_labels : (H, W) or (W, H) array_like
        2D integer/boolean label mask or continuous probability/logit/SDF image.
    radii : 1D sequence of float or None, optional
        Threshold radii to sweep. Under ``normalize='auto'``, defaults to
        ``(-0.4, -0.2, -0.1, 0.0, 0.2, 0.4, 0.6, 0.8)`` where negative values
        scale by ``equiv_radius`` (dilation) and positive values scale by
        ``inradius`` (erosion). Under ``normalize=None``, radii are interpreted
        in physical units directly.
    normalize : {'auto', None}, optional
        Scale-normalization mode (default ``'auto'``).
    input_type : {'auto', 'mask', 'probability', 'logit', 'sdf'}, optional
        Interpretation of ``image_or_labels`` (default ``'auto'``).
        Under ``'auto'``, boolean/integer arrays are treated as label masks,
        float arrays in ``[0, 1]`` as foreground probabilities, and float arrays
        extending outside ``[0, 1]`` as signed Euclidean SDFs (positive inside).
        Pass ``'logit'`` to apply logistic sigmoid before SDF construction, or
        ``'sdf'`` to force SDF interpretation even when values lie in ``[0, 1]``.
    spacing : float or 2-tuple of float, optional
        Pixel spacing matching input array order. Default ``(1.0, 1.0)``.
    max_s : int, optional
        Maximum angular order :math:`s` (default 6, minimum 2 for summaries).
    smooth_sigma : float, optional
        Light Gaussian anti-aliasing sigma (in pixels) applied when constructing
        SDFs from binary masks or ``[0, 1]`` probability maps. Default ``0.7``.
    method : {'interpolated', 'regular'}, optional
        Marching squares variant passed to :func:`imt_image` (default ``'interpolated'``).
    connect : {'white', 'black'}, optional
        Saddle disambiguation (default ``'white'``).
    xy_order : bool, optional
        If False (default), ``(row, col)`` order; if True, Cartesian ``(x, y)``.
    autolabel : bool, optional
        When input is integer/boolean and True, relabel connected components
        before filtration (using ``connectivity``).
    connectivity : {1, 2}, optional
        Neighborhood connectivity for ``autolabel=True`` (default 1).
    summarize : bool, optional
        If True (default), return compact E(2)- and scale-invariant ML features
        (base IMTs, bispectrum, inradius ratio, Steiner residuals & AUCs,
        erosion area retention AUC, core anisotropy shifts, and ECC summary).
        If False, return full per-radius filtration curves.
    return_format : {'arrays', 'dict', 'table'}, optional
        Output container for label inputs (and single continuous inputs):
        ``'arrays'`` (default, ``dict[str, ndarray]``), ``'dict'``, or
        ``'table'`` (1D structured NumPy array).
    n_jobs : int, optional
        Worker thread count for multi-label filtration (default 1; ``-1`` uses
        all CPU cores).

    Returns
    -------
    dict or np.ndarray
        Summary table/columnar dictionary or full multi-scale curves.
    """
    max_s = _validate_max_s(max_s)
    if summarize and max_s < 2:
        raise ValueError(f"max_s must be >= 2 when summarize=True, got {max_s}")
    dx, dy = _parse_spacing(spacing, xy_order)
    radii_arr = _parse_radii(radii, normalize)
    valid_input_types = ("auto", "mask", "probability", "logit", "sdf")
    if input_type not in valid_input_types:
        raise ValueError(
            f"input_type must be one of {valid_input_types}, got {input_type!r}"
        )
    _parse_flags(method, "white", connect)
    return_format = _parse_return_format(return_format)
    eff_jobs = _parse_n_jobs(n_jobs)
    if smooth_sigma is None or isinstance(smooth_sigma, (bool, np.bool_)):
        raise ValueError(f"smooth_sigma must be >= 0, got {smooth_sigma!r}")
    smooth_sigma = float(smooth_sigma)
    if not np.isfinite(smooth_sigma) or smooth_sigma < 0.0:
        raise ValueError(f"smooth_sigma must be finite and >= 0, got {smooth_sigma!r}")
    if connectivity not in (1, 2) or isinstance(connectivity, bool):
        raise ValueError(f"connectivity must be 1 or 2, got {connectivity!r}")

    arr = np.asarray(image_or_labels)
    if arr.ndim != 2:
        raise ValueError(f"image_or_labels must be 2D, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.complexfloating) or arr.dtype == object:
        raise ValueError(f"image_or_labels has unsupported dtype {arr.dtype}")

    is_bool_or_int = bool(
        np.issubdtype(arr.dtype, np.bool_) or np.issubdtype(arr.dtype, np.integer)
    )
    if input_type == "mask":
        if not is_bool_or_int:
            if not (np.all(np.isfinite(arr)) and np.all((arr == 0.0) | (arr == 1.0))):
                raise ValueError(
                    "input_type='mask' requires boolean, integer, or binary {0, 1} float values"
                )
            arr = arr != 0
        is_label_input = True
    elif input_type == "auto":
        is_label_input = is_bool_or_int
    else:
        is_label_input = False

    if not is_label_input:
        if autolabel:
            raise ValueError("autolabel=True requires an integer or boolean label image")
        arr_f = np.asarray(arr, dtype=np.float64)
        if not np.all(np.isfinite(arr_f)):
            raise ValueError("continuous input image contains non-finite values")
        arr_xy = arr_f if xy_order else arr_f.T

        if input_type == "probability":
            if arr_xy.size > 0 and (float(np.min(arr_xy)) < 0.0 or float(np.max(arr_xy)) > 1.0):
                raise ValueError("input_type='probability' requires all values in [0, 1]")
            use_prob_sdf = True
        elif input_type == "logit":
            arr_xy = np.where(
                arr_xy >= 0.0,
                1.0 / (1.0 + np.exp(-arr_xy)),
                np.exp(arr_xy) / (1.0 + np.exp(arr_xy)),
            )
            use_prob_sdf = True
        elif input_type == "sdf":
            use_prob_sdf = False
        else:
            min_v = float(np.min(arr_xy)) if arr_xy.size > 0 else 0.0
            max_v = float(np.max(arr_xy)) if arr_xy.size > 0 else 0.0
            use_prob_sdf = min_v >= 0.0 and max_v <= 1.0

        def _pad_sdf_linear_xy(d_est):
            if arr_xy.size == 0:
                return arr_xy
            border_vals = np.concatenate([
                arr_xy[0, :], arr_xy[-1, :], arr_xy[:, 0], arr_xy[:, -1]
            ])
            max_b = float(np.max(border_vals))
            if max_b < -d_est - 0.5 * max(dx, dy):
                return arr_xy
            # Build outward distance ramp from exterior border so dilation never clips
            px = max(2, int(np.ceil((d_est + max(max_b, 0.0)) / dx)) + 4)
            py = max(2, int(np.ceil((d_est + max(max_b, 0.0)) / dy)) + 4)
            padded = np.pad(arr_xy, ((px, px), (py, py)), mode="edge")
            inner_mask = np.zeros_like(padded, dtype=bool)
            inner_mask[px:px + arr_xy.shape[0], py:py + arr_xy.shape[1]] = True
            out_d = _ndimage_edt(~inner_mask, sampling=(dx, dy))
            return np.where(inner_mask, padded, padded - out_d)

        def _make_float_sdf(extra_pad_phys):
            d_est = max(0.0, float(extra_pad_phys))
            if use_prob_sdf:
                px = int(np.ceil(d_est / dx)) + int(np.ceil(4.0 * smooth_sigma)) + 4
                py = int(np.ceil(d_est / dy)) + int(np.ceil(4.0 * smooth_sigma)) + 4
                return _probability_to_sdf_xy(arr_xy, dx, dy, smooth_sigma, px, py)
            return _pad_sdf_linear_xy(d_est)

        max_neg = max(0.0, float(-np.min(radii_arr)))
        if normalize == "auto":
            d0 = max_neg * float(np.sqrt(arr_xy.size * dx * dy / np.pi))
        else:
            d0 = max_neg
        sdf0 = _make_float_sdf(d0)
        res = _compute_single_sdf_curves_and_summary(
            sdf0,
            dx=dx,
            dy=dy,
            radii_arr=radii_arr,
            normalize=normalize,
            max_s=max_s,
            method=method,
            connect=connect,
            summarize=summarize,
            extend_pad_cb=_make_float_sdf,
        )
        if return_format == "dict":
            return res
        if summarize:
            schema = _sdf_summary_schema(radii_arr, max_s, include_label=False)
            cols = {k: np.array([res[k]], dtype=dt) for k, dt in schema}
            return cols if return_format == "arrays" else _flat_columns_to_table(cols)
        stacked = {}
        for k, v in res.items():
            if k == "radii_norm":
                stacked[k] = v
            elif isinstance(v, np.ndarray):
                stacked[k] = v[None, ...]
            else:
                stacked[k] = np.array([v], dtype=np.float64)
        return stacked if return_format == "arrays" else _sdf_curves_to_table(stacked, max_s, has_label=False)

    # Integer / boolean label image path
    lbl_xy = arr if xy_order else arr.T
    if autolabel:
        struct = np.ones((3, 3), dtype=np.int8) if connectivity == 2 else np.array(
            [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8
        )
        lbl_xy, _ = _ndimage_label(lbl_xy != 0, structure=struct)

    nz_x, nz_y = np.nonzero(lbl_xy)
    nx, ny = lbl_xy.shape
    if nz_x.size == 0:
        if return_format == "dict":
            return {}
        if summarize:
            schema = _sdf_summary_schema(radii_arr, max_s, include_label=True)
            cols = {k: np.empty(0, dtype=dt) for k, dt in schema}
            return cols if return_format == "arrays" else _flat_columns_to_table(cols)
        t_len = radii_arr.size
        cols = {
            "label": np.empty(0, dtype=np.int64),
            "radii_norm": radii_arr.copy(),
            "radii_phys": np.empty((0, t_len), dtype=np.float64),
            "area": np.empty((0, t_len), dtype=np.float64),
            "perimeter": np.empty((0, t_len), dtype=np.float64),
            "euler": np.empty((0, t_len), dtype=np.float64),
            "w102_beta": np.empty((0, t_len), dtype=np.float64),
            "isoper": np.empty((0, t_len), dtype=np.float64),
            "psi": np.empty((0, t_len, max_s + 1), dtype=np.complex128),
            "q": np.empty((0, t_len, max_s + 1), dtype=np.float64),
            "steiner_area": np.empty((0, t_len), dtype=np.float64),
            "steiner_perim": np.empty((0, t_len), dtype=np.float64),
            "inradius": np.empty(0, dtype=np.float64),
            "equiv_radius": np.empty(0, dtype=np.float64),
        }
        return cols if return_format == "arrays" else _sdf_curves_to_table(cols, max_s, has_label=True)

    vals = lbl_xy[nz_x, nz_y]
    unique_labels, inv = np.unique(vals, return_inverse=True)
    label_dtype = (
        np.uint64
        if unique_labels.dtype == np.uint64 and int(unique_labels.max()) >= (1 << 63)
        else np.int64
    )
    unique_labels = unique_labels.astype(label_dtype, copy=False)
    n_lab = int(unique_labels.size)
    x_min = np.full(n_lab, nx, dtype=np.int64)
    x_max = np.full(n_lab, -1, dtype=np.int64)
    y_min = np.full(n_lab, ny, dtype=np.int64)
    y_max = np.full(n_lab, -1, dtype=np.int64)
    counts = np.bincount(inv, minlength=n_lab)
    np.minimum.at(x_min, inv, nz_x)
    np.maximum.at(x_max, inv, nz_x)
    np.minimum.at(y_min, inv, nz_y)
    np.maximum.at(y_max, inv, nz_y)

    max_neg = max(0.0, float(-np.min(radii_arr)))
    smooth_pad_base = int(np.ceil(4.0 * smooth_sigma)) + 4

    def _eval_label(k):
        lab_val = unique_labels[k]
        bx0, bx1 = int(x_min[k]), int(x_max[k]) + 1
        by0, by1 = int(y_min[k]), int(y_max[k]) + 1
        sub_mask = lbl_xy[bx0:bx1, by0:by1] == lab_val

        def _make_label_sdf(d_phys):
            pad_x = int(np.ceil(max(0.0, float(d_phys)) / dx)) + smooth_pad_base
            pad_y = int(np.ceil(max(0.0, float(d_phys)) / dy)) + smooth_pad_base
            crop_b = np.pad(sub_mask, ((pad_x, pad_x), (pad_y, pad_y)), mode="constant", constant_values=False)
            return _binary_mask_to_sdf_xy(crop_b, dx, dy, smooth_sigma)

        if normalize == "auto":
            r_eq_est = float(np.sqrt(float(counts[k]) * dx * dy / np.pi))
            d_init = max_neg * r_eq_est + max(dx, dy)
        else:
            d_init = max_neg
        sdf0 = _make_label_sdf(d_init)
        return _compute_single_sdf_curves_and_summary(
            sdf0,
            dx=dx,
            dy=dy,
            radii_arr=radii_arr,
            normalize=normalize,
            max_s=max_s,
            method=method,
            connect=connect,
            summarize=summarize,
            extend_pad_cb=_make_label_sdf,
        )

    if eff_jobs > 1 and n_lab > 1:
        with ThreadPoolExecutor(max_workers=min(eff_jobs, n_lab)) as executor:
            items = list(executor.map(_eval_label, range(n_lab)))
    else:
        items = [_eval_label(k) for k in range(n_lab)]

    if return_format == "dict":
        return {int(unique_labels[k]): items[k] for k in range(n_lab)}

    if summarize:
        schema = _sdf_summary_schema(radii_arr, max_s, include_label=True, label_dtype=label_dtype)
        cols = {"label": unique_labels}
        for col_name, dt in schema:
            if col_name == "label":
                continue
            cols[col_name] = np.array([items[k][col_name] for k in range(n_lab)], dtype=dt)
        return cols if return_format == "arrays" else _flat_columns_to_table(cols)

    # Stacked curves output for summarize=False
    cols = {
        "label": unique_labels,
        "radii_norm": radii_arr.copy(),
        "radii_phys": np.stack([it["radii_phys"] for it in items], axis=0),
        "area": np.stack([it["area"] for it in items], axis=0),
        "perimeter": np.stack([it["perimeter"] for it in items], axis=0),
        "euler": np.stack([it["euler"] for it in items], axis=0),
        "w102_beta": np.stack([it["w102_beta"] for it in items], axis=0),
        "isoper": np.stack([it["isoper"] for it in items], axis=0),
        "psi": np.stack([it["psi"] for it in items], axis=0),
        "q": np.stack([it["q"] for it in items], axis=0),
        "steiner_area": np.stack([it["steiner_area"] for it in items], axis=0),
        "steiner_perim": np.stack([it["steiner_perim"] for it in items], axis=0),
        "inradius": np.array([it["inradius"] for it in items], dtype=np.float64),
        "equiv_radius": np.array([it["equiv_radius"] for it in items], dtype=np.float64),
    }
    return cols if return_format == "arrays" else _sdf_curves_to_table(cols, max_s, has_label=True)


def imt_quantile_filtration(
    image,
    *,
    quantiles=None,
    mask=None,
    spacing=(1.0, 1.0),
    boundary="auto",
    method="interpolated",
    analyze="white",
    connect="white",
    max_s=6,
    xy_order=False,
    compute="imt",
    summarize=False,
):
    """Sweep 2D IMTs across intensity-quantile thresholds of a continuous image.

    Captures multi-level morphological structure (such as subcellular chromatin
    condensation or fluorescence intensity hills) without committing to a single
    binarization threshold.

    Parameters
    ----------
    image : (H, W) or (W, H) array_like
        2D scalar intensity image.
    quantiles : 1D sequence of float or None, optional
        Quantiles in ``[0, 1]`` defining intensity thresholds. Default is
        ``np.linspace(0.1, 0.9, 9)``.
    mask : (H, W) or (W, H) bool array_like or None, optional
        Optional foreground ROI mask inside which quantiles are computed and
        outside which pixels are clamped to background.
    spacing : float or 2-tuple of float, optional
        Physical pixel spacing matching ``image.shape`` order.
    boundary : 'auto', float, 'periodic', or None, optional
        Boundary padding passed to :func:`imt_image`. Default ``'auto'`` pads
        outside the image with a background fill value strictly separated from
        all image intensities for the chosen ``analyze`` phase.
    method, analyze, connect, max_s, xy_order, compute
        Forwarded to :func:`imt_image`.
    summarize : bool, optional
        If True, attach summary scalars across the quantile sweep (``area_auc``,
        ``perimeter_mean``, ``w102_beta_mean``, ``isoper_mean``, ``q_{s}_mean``).

    Returns
    -------
    dict
        Result dictionary from :func:`imt_image` augmented with ``'quantiles'``
        and ``'thresholds'`` (plus summary scalars when ``summarize=True``).
    """
    max_s = _validate_max_s(max_s)
    _parse_compute_2d(compute)
    _parse_spacing(spacing, xy_order)
    _, analyze_black, _ = _parse_flags(method, analyze, connect)

    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain finite values")

    if quantiles is None:
        q_arr = np.linspace(0.1, 0.9, 9, dtype=np.float64)
    else:
        q_arr = np.atleast_1d(np.asarray(quantiles, dtype=np.float64))
    if q_arr.ndim != 1 or q_arr.size == 0 or not np.all(np.isfinite(q_arr)):
        raise ValueError("quantiles must be a non-empty 1D sequence in [0, 1]")
    if np.any((q_arr < 0.0) | (q_arr > 1.0)):
        raise ValueError("all quantiles must lie in [0, 1]")

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != arr.shape:
            raise ValueError(f"mask shape {m.shape} does not match image shape {arr.shape}")
        vals = arr[m]
        if vals.size == 0:
            raise ValueError("mask selects zero foreground pixels")
    else:
        vals = arr.ravel()
        if vals.size == 0:
            raise ValueError("image is empty")

    val_min = float(np.min(vals))
    val_max = float(np.max(vals))
    span = max(val_max - val_min, max(abs(val_min), abs(val_max)) * 1e-6, 1e-12)
    fill_val = (val_max + span) if analyze_black else (val_min - span)
    work = np.where(m, arr, fill_val) if mask is not None else arr
    eff_boundary = fill_val if (isinstance(boundary, str) and boundary == "auto") else boundary

    thresholds = np.quantile(vals, q_arr).astype(np.float64)
    res = imt_image(
        work,
        threshold=thresholds,
        spacing=spacing,
        boundary=eff_boundary,
        method=method,
        analyze=analyze,
        connect=connect,
        max_s=max_s,
        xy_order=xy_order,
        compute=compute,
    )
    res["quantiles"] = q_arr.copy()
    res["thresholds"] = thresholds.copy()

    if summarize:
        def _safe_nanmean(a):
            af = np.asarray(a, dtype=np.float64)
            fin = np.isfinite(af)
            return float(np.mean(af[fin])) if np.any(fin) else np.nan

        ord_q = np.argsort(q_arr)
        q_sorted = q_arr[ord_q]
        if "area" in res:
            a_curve = res["area"][ord_q]
            res["area_auc"] = float(_trapezoid(a_curve, q_sorted)) if q_sorted.size >= 2 else float(a_curve[0])
        if "perimeter" in res:
            res["perimeter_mean"] = _safe_nanmean(res["perimeter"])
        if "w102_beta" in res:
            res["w102_beta_mean"] = _safe_nanmean(res["w102_beta"])
        if "isoper" in res:
            res["isoper_mean"] = _safe_nanmean(res["isoper"])
        if "q" in res:
            for s in range(2, max_s + 1):
                res[f"q_{s}_mean"] = _safe_nanmean(res["q"][:, s])
        if "euler" in res:
            e_sorted = res["euler"][ord_q]
            res["euler_total_variation"] = (
                float(np.sum(np.abs(np.diff(e_sorted)))) if e_sorted.size >= 2 else 0.0
            )
    return res


__all__ = [
    "imt_quantile_filtration",
    "imt_sdf_filtration",
]
