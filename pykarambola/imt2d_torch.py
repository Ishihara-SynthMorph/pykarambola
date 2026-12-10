"""Optional differentiable PyTorch backend for 2D Irreducible Minkowski Tensors.

This module uses closed-form, division-safe algebraic harmonic recurrences
and smooth soft-level-set gradients so PyTorch autograd succeeds without
``atan2(0, 0)`` or flat-region backward ``NaN`` instabilities.

PyTorch is a strictly optional dependency (``pip install pykarambola[torch]``).
Importing this module does not require ``torch``; an ``ImportError`` is only
raised when its functions are invoked without PyTorch available.
"""

import math

from .imt2d import _parse_spacing, _validate_max_s


def _require_torch():
    """Lazily import torch and torch.nn.functional."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "pykarambola.imt2d_torch requires PyTorch. "
            "Install it with `pip install pykarambola[torch]` or install `torch` directly."
        ) from exc
    return torch, F


def _validate_positive_finite(val, name):
    """Validate that val is a finite strictly positive float (not bool)."""
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        raise ValueError(f"{name} must be a finite float > 0, got {val!r}")
    try:
        val_f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float > 0, got {val!r}") from exc
    if not math.isfinite(val_f) or val_f <= 0.0:
        raise ValueError(f"{name} must be a finite float > 0, got {val!r}")
    return val_f


def _reject_complex(t, name):
    """Reject complex-valued tensors or NumPy-backed tensor stand-ins."""
    is_c = callable(getattr(t, "is_complex", None)) and t.is_complex()
    if is_c or getattr(getattr(t, "dtype", None), "kind", None) == "c":
        raise ValueError(
            f"{name} must be a real-valued tensor or array, got complex dtype {t.dtype}"
        )


def _promote_dtype_for_compute(torch, t):
    """Upcast non-float or 16-bit floats to compute precision; return (tensor, out_dtype)."""
    orig_dtype = t.dtype
    if not t.is_floating_point():
        f64 = getattr(torch, "float64", orig_dtype)
        t = t.to(dtype=f64)
        return t, t.dtype
    fp16 = getattr(torch, "float16", None)
    bf16 = getattr(torch, "bfloat16", None)
    low_dtypes = tuple(dt for dt in (fp16, bf16) if dt is not None)
    if low_dtypes and orig_dtype in low_dtypes:
        return t.to(dtype=torch.float32), orig_dtype
    return t, orig_dtype


def _compute_tiny_w(torch, t):
    """Return a dtype-safe underflow floor above sqrt(finfo.tiny)."""
    finfo_fn = getattr(torch, "finfo", None)
    if finfo_fn is not None and t.is_floating_point():
        return math.sqrt(float(finfo_fn(t.dtype).tiny)) * 16.0
    return 1e-30


def _compute_polygon_moments_torch(torch, verts, max_s, eps, tiny_w):
    """Differentiable closed 2D polygon IMTs & second moments for (..., N, 2) tensors."""
    eps_eff = max(float(eps), float(tiny_w))
    anchor = verts[..., 0:1, :].detach()
    v = verts - anchor
    v_next = torch.roll(v, -1, dims=-2)
    x0 = v[..., 0]
    y0 = v[..., 1]
    x1 = v_next[..., 0]
    y1 = v_next[..., 1]

    cross = x0 * y1 - x1 * y0
    signed_area = 0.5 * cross.sum(dim=-1)
    # Orient outward normals without breaking gradients wrt vertex coordinates
    ones = torch.ones_like(signed_area)
    orient = torch.where(signed_area.detach() >= 0.0, ones, -ones)
    area = signed_area * orient

    dx = x1 - x0
    dy = y1 - y0
    edge_len = torch.sqrt(dx * dx + dy * dy + eps_eff * eps_eff)
    perimeter = edge_len.sum(dim=-1)
    perim_safe = perimeter + eps_eff

    # Outward unit normal of CCW polygon is (+dy, -dx) / L
    nx = orient.unsqueeze(-1) * (dy / edge_len)
    ny = orient.unsqueeze(-1) * (-dx / edge_len)

    # Algebraic complex harmonic powers: c_s + i s_s = (nx + i ny)^s
    psi_re_list = [perimeter]
    psi_im_list = [torch.zeros_like(perimeter)]
    if max_s >= 1:
        c_cur = torch.ones_like(edge_len)
        s_cur = torch.zeros_like(edge_len)
        for _ in range(1, max_s + 1):
            c_nxt = c_cur * nx - s_cur * ny
            s_nxt = s_cur * nx + c_cur * ny
            c_cur, s_cur = c_nxt, s_nxt
            psi_re_list.append((edge_len * c_cur).sum(dim=-1))
            psi_im_list.append((edge_len * s_cur).sum(dim=-1))

    psi_re = torch.stack(psi_re_list, dim=-1)
    psi_im = torch.stack(psi_im_list, dim=-1)
    psi_mag = torch.sqrt(psi_re * psi_re + psi_im * psi_im + eps_eff * eps_eff) - eps_eff
    q = psi_mag / perim_safe.unsqueeze(-1)

    if max_s >= 2:
        psi2_mag = psi_mag[..., 2]
        w102_beta = torch.clamp(perimeter - psi2_mag, min=0.0) / (perimeter + psi2_mag + eps_eff)
    else:
        w102_beta = torch.zeros_like(perimeter) * float("nan")

    isoper = (4.0 * math.pi * area) / (perim_safe * perim_safe)

    # Exact Green's theorem centroid & central W020 in shifted coordinates
    two_a_safe = 6.0 * signed_area + orient * tiny_w
    cx_rel = (cross * (x0 + x1)).sum(dim=-1) / two_a_safe
    cy_rel = (cross * (y0 + y1)).sum(dim=-1) / two_a_safe
    centroid = torch.stack([cx_rel, cy_rel], dim=-1) + anchor[..., 0, :]

    ux0 = x0 - cx_rel.unsqueeze(-1)
    uy0 = y0 - cy_rel.unsqueeze(-1)
    ux1 = x1 - cx_rel.unsqueeze(-1)
    uy1 = y1 - cy_rel.unsqueeze(-1)
    ucross = (ux0 * uy1 - ux1 * uy0) * orient.unsqueeze(-1)

    m_xx = (ucross * (ux0 * ux0 + ux0 * ux1 + ux1 * ux1)).sum(dim=-1) / 12.0
    m_yy = (ucross * (uy0 * uy0 + uy0 * uy1 + uy1 * uy1)).sum(dim=-1) / 12.0
    m_xy = (ucross * (2.0 * ux0 * uy0 + ux0 * uy1 + ux1 * uy0 + 2.0 * ux1 * uy1)).sum(dim=-1) / 24.0

    row0 = torch.stack([m_xx, m_xy], dim=-1)
    row1 = torch.stack([m_xy, m_yy], dim=-1)
    w020 = torch.stack([row0, row1], dim=-2)

    half_tr = 0.5 * (m_xx + m_yy)
    half_tr_pos = torch.clamp(half_tr, min=0.0)
    half_diff = 0.5 * (m_xx - m_yy)
    eps_w = eps_eff * half_tr_pos + tiny_w
    rad = torch.sqrt(half_diff * half_diff + m_xy * m_xy + eps_w * eps_w)
    lam_min = torch.clamp(half_tr_pos - rad, min=0.0)
    lam_max = half_tr_pos + rad + eps_w
    w020_beta = lam_min / lam_max

    return {
        "area": area,
        "perimeter": perimeter,
        "isoper": isoper,
        "w102_beta": w102_beta,
        "psi_re": psi_re,
        "psi_im": psi_im,
        "q": q,
        "centroid": centroid,
        "w020": w020,
        "w020_beta": w020_beta,
    }


def imt_polygon_torch(vertices, *, max_s=6, eps=1e-12):
    """Differentiable PyTorch 2D Irreducible Minkowski Tensors for closed polygons.

    Parameters
    ----------
    vertices : array_like or torch.Tensor of shape (..., N, 2)
        Closed 2D polygon vertices (either CCW or CW orientation).
    max_s : int, optional
        Maximum angular order :math:`s` (default 6).
    eps : float, optional
        Small positive smoothing constant preventing division/sqrt singularities
        in autograd. Default ``1e-12``.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary containing differentiable ``'area'``, ``'perimeter'``,
        ``'isoper'``, ``'w102_beta'``, ``'psi_re'``, ``'psi_im'``, ``'q'``,
        ``'centroid'``, ``'w020'``, and ``'w020_beta'``.
    """
    max_s = _validate_max_s(max_s)
    eps_f = _validate_positive_finite(eps, "eps")
    torch, _ = _require_torch()
    verts = torch.as_tensor(vertices)
    _reject_complex(verts, "vertices")
    if verts.ndim < 2 or verts.shape[-1] != 2 or verts.shape[-2] < 3:
        raise ValueError(f"vertices must have shape (..., N, 2) with N >= 3, got {tuple(verts.shape)}")
    verts_comp, out_dtype = _promote_dtype_for_compute(torch, verts)
    tiny_w = _compute_tiny_w(torch, verts_comp)
    out = _compute_polygon_moments_torch(torch, verts_comp, max_s, eps_f, tiny_w)
    if out_dtype != verts_comp.dtype:
        out = {k: v.to(dtype=out_dtype) for k, v in out.items()}
    return out


def imt_image_torch(
    field,
    *,
    threshold=0.5,
    spacing=(1.0, 1.0),
    max_s=6,
    temperature=0.1,
    eps=1e-8,
    xy_order=False,
):
    """Differentiable soft level-set 2D IMTs for 2D/batched scalar fields in PyTorch.

    Converts ``field`` to smooth occupancy ``u = sigmoid((field - threshold) / temperature)``
    with 1-pixel replicate border padding (so constant fields have zero spurious
    perimeter) or uses ``field`` directly with 1-pixel zero padding when
    ``temperature=None``, and integrates coarea boundary length and outward unit
    normals over all ``2 x 2`` grid cells without ``atan2`` singularities.

    Parameters
    ----------
    field : torch.Tensor or array_like
        Scalar field of shape ``(H, W)``, ``(B, H, W)``, or ``(B, C, H, W)``
        (or transposed spatial axes when ``xy_order=True``).
    threshold : float, optional
        Soft isocontour level (default ``0.5``). Unused when ``temperature=None``.
    spacing : float or 2-tuple of float, optional
        Pixel spacing matching spatial shape order. Default ``(1.0, 1.0)``.
    max_s : int, optional
        Maximum angular order :math:`s` (default 6).
    temperature : float or None, optional
        Sigmoid temperature for soft thresholding. Pass ``None`` to treat
        ``field`` directly as a differentiable ``[0, 1]`` soft occupancy map.
    eps : float, optional
        Coarea gradient smoothing constant. Default ``1e-8``.
    xy_order : bool, optional
        If False (default), last two axes are ``(row, col) = (y, x)``.
        If True, last two axes are ``(x, y)``.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary containing differentiable ``'area'``, ``'perimeter'``,
        ``'isoper'``, ``'w102_beta'``, ``'psi_re'``, ``'psi_im'``, ``'q'``,
        ``'centroid'``, ``'w020'``, and ``'w020_beta'`` matching batch shape.
    """
    max_s = _validate_max_s(max_s)
    dx, dy = _parse_spacing(spacing, xy_order)
    eps_f = _validate_positive_finite(eps, "eps")
    if temperature is not None:
        temp_f = _validate_positive_finite(temperature, "temperature")
        if isinstance(threshold, bool) or type(threshold).__name__ == "bool_":
            raise ValueError(f"threshold must be a finite float, got {threshold!r}")
        try:
            thr_f = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"threshold must be a finite float, got {threshold!r}") from exc
        if not math.isfinite(thr_f):
            raise ValueError(f"threshold must be a finite float, got {threshold!r}")
    else:
        temp_f = None
        thr_f = 0.0

    torch, F = _require_torch()
    f = torch.as_tensor(field)
    _reject_complex(f, "field")
    if f.ndim < 2 or f.ndim > 4:
        raise ValueError(f"field must be 2D, 3D (B, H, W), or 4D (B, C, H, W), got {tuple(f.shape)}")
    f_comp, out_dtype = _promote_dtype_for_compute(torch, f)
    tiny_w = _compute_tiny_w(torch, f_comp)
    eps_eff = max(eps_f, tiny_w)

    # Internal spatial axes order: (..., nx, ny) corresponding to (dx, dy)
    f_xy = f_comp if xy_order else f_comp.transpose(-2, -1)
    if temp_f is None:
        u = f_xy
        u_pad = F.pad(u, (1, 1, 1, 1), mode="constant", value=0.0)
    else:
        u = torch.sigmoid((f_xy - thr_f) / temp_f)
        if u.ndim == 2:
            u_pad = F.pad(u.unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0]
        else:
            u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")

    u00 = u_pad[..., :-1, :-1]
    u10 = u_pad[..., 1:, :-1]
    u01 = u_pad[..., :-1, 1:]
    u11 = u_pad[..., 1:, 1:]

    cell_area = dx * dy
    da = 0.25 * (u00 + u10 + u01 + u11) * cell_area
    area = da.sum(dim=(-2, -1))
    area_safe = area + eps_eff

    # Finite-difference gradients in 2x2 cell along x (-2) and y (-1)
    gx = 0.5 * ((u10 + u11) - (u00 + u01)) / dx
    gy = 0.5 * ((u01 + u11) - (u00 + u10)) / dy
    denom = torch.sqrt(gx * gx + gy * gy + eps_eff * eps_eff)
    # Zero exact flat background while keeping C^1 smooth derivatives
    dl = (denom - eps_eff) * cell_area
    perimeter = dl.sum(dim=(-2, -1))
    perim_safe = perimeter + eps_eff

    # Outward unit normal = -grad(u) / |grad(u)|
    nx = -gx / denom
    ny = -gy / denom

    psi_re_list = [perimeter]
    psi_im_list = [torch.zeros_like(perimeter)]
    if max_s >= 1:
        c_cur = torch.ones_like(nx)
        s_cur = torch.zeros_like(nx)
        for _ in range(1, max_s + 1):
            c_nxt = c_cur * nx - s_cur * ny
            s_nxt = s_cur * nx + c_cur * ny
            c_cur, s_cur = c_nxt, s_nxt
            psi_re_list.append((dl * c_cur).sum(dim=(-2, -1)))
            psi_im_list.append((dl * s_cur).sum(dim=(-2, -1)))

    psi_re = torch.stack(psi_re_list, dim=-1)
    psi_im = torch.stack(psi_im_list, dim=-1)
    psi_mag = torch.sqrt(psi_re * psi_re + psi_im * psi_im + eps_eff * eps_eff) - eps_eff
    q = psi_mag / perim_safe.unsqueeze(-1)

    if max_s >= 2:
        psi2_mag = psi_mag[..., 2]
        w102_beta = torch.clamp(perimeter - psi2_mag, min=0.0) / (perimeter + psi2_mag + eps_eff)
    else:
        w102_beta = torch.zeros_like(perimeter) * float("nan")

    p_sq = perimeter * perimeter
    four_pi_a = 4.0 * math.pi * torch.clamp(area, min=0.0)
    iso_scale = (p_sq + four_pi_a).detach() + tiny_w
    p_n = p_sq / iso_scale
    a_n = four_pi_a / iso_scale
    isoper = (a_n * p_n) / (p_n * p_n + eps_eff * a_n * a_n + tiny_w)

    # Spatial coordinates of cell centers in physical (x, y) order
    ncell_x, ncell_y = u00.shape[-2], u00.shape[-1]
    coords_x = (torch.arange(ncell_x, device=f_comp.device, dtype=f_comp.dtype) - 0.5) * dx
    coords_y = (torch.arange(ncell_y, device=f_comp.device, dtype=f_comp.dtype) - 0.5) * dy
    px = coords_x.unsqueeze(-1)
    py = coords_y.unsqueeze(-2)

    cx = (da * px).sum(dim=(-2, -1)) / area_safe
    cy = (da * py).sum(dim=(-2, -1)) / area_safe
    centroid = torch.stack([cx, cy], dim=-1)

    rx = px - cx.unsqueeze(-1).unsqueeze(-1)
    ry = py - cy.unsqueeze(-1).unsqueeze(-1)
    m_xx = (da * rx * rx).sum(dim=(-2, -1))
    m_yy = (da * ry * ry).sum(dim=(-2, -1))
    m_xy = (da * rx * ry).sum(dim=(-2, -1))

    row0 = torch.stack([m_xx, m_xy], dim=-1)
    row1 = torch.stack([m_xy, m_yy], dim=-1)
    w020 = torch.stack([row0, row1], dim=-2)

    half_tr = 0.5 * (m_xx + m_yy)
    half_tr_pos = torch.clamp(half_tr, min=0.0)
    half_diff = 0.5 * (m_xx - m_yy)
    eps_w = eps_eff * half_tr_pos + tiny_w
    rad = torch.sqrt(half_diff * half_diff + m_xy * m_xy + eps_w * eps_w)
    lam_min = torch.clamp(half_tr_pos - rad, min=0.0)
    lam_max = half_tr_pos + rad + eps_w
    w020_beta = lam_min / lam_max

    out = {
        "area": area,
        "perimeter": perimeter,
        "isoper": isoper,
        "w102_beta": w102_beta,
        "psi_re": psi_re,
        "psi_im": psi_im,
        "q": q,
        "centroid": centroid,
        "w020": w020,
        "w020_beta": w020_beta,
    }
    if out_dtype != f_comp.dtype:
        out = {k: v.to(dtype=out_dtype) for k, v in out.items()}
    return out


def imt_shape_loss_torch(pred, target, *, max_s=6, weights=None, **kwargs):
    """Differentiable E(2)-invariant morphology regularization loss in PyTorch.

    Computes weighted mean-squared error between ``imt_image_torch(pred)``
    and ``imt_image_torch(target)`` (or a precomputed dictionary of target IMT
    descriptors) across scale/rotation-invariant shape scalars
    (``w102_beta``, ``w020_beta``, ``isoper``, and ``q[2..max_s]``).

    Parameters
    ----------
    pred : torch.Tensor or array_like
        Predicted scalar field.
    target : torch.Tensor, array_like, or dict
        Target scalar field of matching shape, or a precomputed ``dict`` of
        target IMT quantities (keys subset of ``'w102_beta'``, ``'w020_beta'``,
        ``'isoper'``, ``'q'``).
    max_s : int, optional
        Maximum harmonic order included in ``q`` comparison (default 6).
    weights : dict[str, float] or None, optional
        Optional weights over keys in ``{'w102_beta', 'w020_beta', 'isoper', 'q'}``.
    **kwargs
        Forwarded to :func:`imt_image_torch`.

    Returns
    -------
    torch.Tensor
        Scalar loss value suitable for ``loss.backward()``.
    """
    max_s = _validate_max_s(max_s)
    torch, _ = _require_torch()
    res_p = imt_image_torch(pred, max_s=max_s, **kwargs)
    is_dict_target = isinstance(target, dict)
    res_t = target if is_dict_target else imt_image_torch(target, max_s=max_s, **kwargs)
    if not is_dict_target and res_p["area"].shape != res_t["area"].shape:
        raise ValueError(
            f"pred batch shape {tuple(res_p['area'].shape)} does not match "
            f"target batch shape {tuple(res_t['area'].shape)}"
        )

    w_default = {"w102_beta": 1.0, "w020_beta": 1.0, "isoper": 1.0, "q": 1.0}
    w_eff = dict(w_default)
    if weights is not None:
        for k, v in weights.items():
            if k not in w_default:
                raise ValueError(f"Unknown shape loss weight key {k!r}; valid keys: {sorted(w_default)}")
            if isinstance(v, bool) or type(v).__name__ == "bool_":
                raise ValueError(f"Weight for {k!r} must be a non-negative finite float, got {v!r}")
            try:
                vf = float(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Weight for {k!r} must be a non-negative finite float, got {v!r}") from exc
            if not math.isfinite(vf) or vf < 0.0:
                raise ValueError(f"Weight for {k!r} must be a non-negative finite float, got {v!r}")
            w_eff[k] = vf

    dtype = res_p["area"].dtype
    device = res_p["area"].device

    def _to_matching_tensor(val):
        if hasattr(val, "to") and hasattr(val, "shape") and hasattr(val, "dtype"):
            return val.to(dtype=dtype, device=device)
        return torch.as_tensor(val, dtype=dtype, device=device)

    total = torch.as_tensor(0.0, dtype=dtype, device=device)
    for k in ("w102_beta", "w020_beta", "isoper"):
        if k == "w102_beta" and max_s < 2:
            continue
        wk = w_eff[k]
        if wk != 0.0 and (not is_dict_target or k in res_t):
            t_val = _to_matching_tensor(res_t[k])
            diff = res_p[k] - t_val
            total = total + wk * (diff * diff).mean()

    if w_eff["q"] != 0.0 and max_s >= 2 and (not is_dict_target or "q" in res_t):
        qt = _to_matching_tensor(res_t["q"])
        if qt.ndim == 0:
            qt_slice = qt
        elif qt.shape[-1] >= max_s + 1:
            qt_slice = qt[..., 2:max_s + 1]
        elif qt.shape[-1] == max_s - 1:
            qt_slice = qt
        else:
            raise ValueError(
                f"target['q'] last dimension must be >= {max_s + 1}, equal to {max_s - 1}, "
                f"or scalar 0D; got shape {tuple(qt.shape)}"
            )
        dq = res_p["q"][..., 2:max_s + 1] - qt_slice
        total = total + w_eff["q"] * (dq * dq).mean()

    return total


__all__ = [
    "imt_image_torch",
    "imt_polygon_torch",
    "imt_shape_loss_torch",
]
