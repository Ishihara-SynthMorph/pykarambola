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


def _compute_polygon_moments_torch(torch, verts, max_s, eps):
    """Differentiable closed 2D polygon IMTs & second moments for (..., N, 2) tensors."""
    verts_next = torch.roll(verts, -1, dims=-2)
    x0 = verts[..., 0]
    y0 = verts[..., 1]
    x1 = verts_next[..., 0]
    y1 = verts_next[..., 1]

    cross = x0 * y1 - x1 * y0
    signed_area = 0.5 * cross.sum(dim=-1)
    # Orient outward normals without breaking gradients wrt vertex coordinates
    ones = torch.ones_like(signed_area)
    orient = torch.where(signed_area.detach() >= 0.0, ones, -ones)
    area = signed_area * orient

    dx = x1 - x0
    dy = y1 - y0
    edge_len = torch.sqrt(dx * dx + dy * dy + eps * eps)
    perimeter = edge_len.sum(dim=-1)
    perim_safe = perimeter + eps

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
    psi_mag = torch.sqrt(psi_re * psi_re + psi_im * psi_im + eps * eps)
    q = psi_mag / perim_safe.unsqueeze(-1)

    if max_s >= 2:
        psi2_mag = psi_mag[..., 2]
        w102_beta = (perim_safe - psi2_mag) / (perim_safe + psi2_mag + eps)
    else:
        w102_beta = torch.zeros_like(perimeter) * float("nan")

    isoper = (4.0 * math.pi * area) / (perim_safe * perim_safe)

    # Exact Green's theorem centroid & central W020
    two_a_safe = 6.0 * signed_area + orient * eps
    cx = (cross * (x0 + x1)).sum(dim=-1) / two_a_safe
    cy = (cross * (y0 + y1)).sum(dim=-1) / two_a_safe
    centroid = torch.stack([cx, cy], dim=-1)

    ux0 = x0 - cx.unsqueeze(-1)
    uy0 = y0 - cy.unsqueeze(-1)
    ux1 = x1 - cx.unsqueeze(-1)
    uy1 = y1 - cy.unsqueeze(-1)
    ucross = (ux0 * uy1 - ux1 * uy0) * orient.unsqueeze(-1)

    m_xx = (ucross * (ux0 * ux0 + ux0 * ux1 + ux1 * ux1)).sum(dim=-1) / 12.0
    m_yy = (ucross * (uy0 * uy0 + uy0 * uy1 + uy1 * uy1)).sum(dim=-1) / 12.0
    m_xy = (ucross * (2.0 * ux0 * uy0 + ux0 * uy1 + ux1 * uy0 + 2.0 * ux1 * uy1)).sum(dim=-1) / 24.0

    row0 = torch.stack([m_xx, m_xy], dim=-1)
    row1 = torch.stack([m_xy, m_yy], dim=-1)
    w020 = torch.stack([row0, row1], dim=-2)

    half_tr = 0.5 * (m_xx + m_yy)
    half_diff = 0.5 * (m_xx - m_yy)
    rad = torch.sqrt(half_diff * half_diff + m_xy * m_xy + eps * eps)
    lam_min = torch.clamp(half_tr - rad, min=0.0)
    lam_max = half_tr + rad + eps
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
    torch, _ = _require_torch()
    verts = torch.as_tensor(vertices)
    if verts.ndim < 2 or verts.shape[-1] != 2 or verts.shape[-2] < 3:
        raise ValueError(f"vertices must have shape (..., N, 2) with N >= 3, got {tuple(verts.shape)}")
    if not verts.is_floating_point():
        verts = verts.to(dtype=torch.float64)
    return _compute_polygon_moments_torch(torch, verts, max_s, float(eps))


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
    (or uses ``field`` directly when ``temperature=None``), pads 1 pixel with zeros,
    and integrates coarea boundary length and outward unit normals over all
    ``2 x 2`` grid cells without ``atan2`` singularities.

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
    eps_f = float(eps)
    if eps_f <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}")
    if temperature is not None:
        if isinstance(temperature, bool) or float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0 or None, got {temperature!r}")

    torch, F = _require_torch()
    f = torch.as_tensor(field)
    if f.ndim < 2 or f.ndim > 4:
        raise ValueError(f"field must be 2D, 3D (B, H, W), or 4D (B, C, H, W), got {tuple(f.shape)}")
    if not f.is_floating_point():
        f = f.to(dtype=torch.float64)

    # Internal spatial axes order: (..., nx, ny) corresponding to (dx, dy)
    f_xy = f if xy_order else f.transpose(-2, -1)
    if temperature is None:
        u = f_xy
    else:
        u = torch.sigmoid((f_xy - float(threshold)) / float(temperature))

    u_pad = F.pad(u, (1, 1, 1, 1), mode="constant", value=0.0)
    u00 = u_pad[..., :-1, :-1]
    u10 = u_pad[..., 1:, :-1]
    u01 = u_pad[..., :-1, 1:]
    u11 = u_pad[..., 1:, 1:]

    cell_area = dx * dy
    da = 0.25 * (u00 + u10 + u01 + u11) * cell_area
    area = da.sum(dim=(-2, -1))
    area_safe = area + eps_f

    # Finite-difference gradients in 2x2 cell along x (-2) and y (-1)
    gx = 0.5 * ((u10 + u11) - (u00 + u01)) / dx
    gy = 0.5 * ((u01 + u11) - (u00 + u10)) / dy
    denom = torch.sqrt(gx * gx + gy * gy + eps_f * eps_f)
    # Zero exact flat background while keeping C^1 smooth derivatives
    dl = (denom - eps_f) * cell_area
    perimeter = dl.sum(dim=(-2, -1))
    perim_safe = perimeter + eps_f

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
    psi_mag = torch.sqrt(psi_re * psi_re + psi_im * psi_im + eps_f * eps_f)
    q = psi_mag / perim_safe.unsqueeze(-1)

    if max_s >= 2:
        psi2_mag = psi_mag[..., 2]
        w102_beta = (perim_safe - psi2_mag) / (perim_safe + psi2_mag + eps_f)
    else:
        w102_beta = torch.zeros_like(perimeter) * float("nan")

    isoper = (4.0 * math.pi * area) / (perim_safe * perim_safe)

    # Spatial coordinates of cell centers in physical (x, y) order
    ncell_x, ncell_y = u00.shape[-2], u00.shape[-1]
    coords_x = (torch.arange(ncell_x, device=f.device, dtype=f.dtype) - 0.5) * dx
    coords_y = (torch.arange(ncell_y, device=f.device, dtype=f.dtype) - 0.5) * dy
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
    half_diff = 0.5 * (m_xx - m_yy)
    rad = torch.sqrt(half_diff * half_diff + m_xy * m_xy + eps_f * eps_f)
    lam_min = torch.clamp(half_tr - rad, min=0.0)
    lam_max = half_tr + rad + eps_f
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
    torch, _ = _require_torch()
    res_p = imt_image_torch(pred, max_s=max_s, **kwargs)
    is_dict_target = isinstance(target, dict)
    res_t = target if is_dict_target else imt_image_torch(target, max_s=max_s, **kwargs)

    w_default = {"w102_beta": 1.0, "w020_beta": 1.0, "isoper": 1.0, "q": 1.0}
    w_eff = dict(w_default)
    if weights is not None:
        for k, v in weights.items():
            if k not in w_default:
                raise ValueError(f"Unknown shape loss weight key {k!r}; valid keys: {sorted(w_default)}")
            w_eff[k] = float(v)

    dtype = res_p["area"].dtype
    device = res_p["area"].device
    total = torch.as_tensor(0.0, dtype=dtype, device=device)
    for k in ("w102_beta", "w020_beta", "isoper"):
        wk = w_eff[k]
        if wk != 0.0 and (not is_dict_target or k in res_t):
            t_val = torch.as_tensor(res_t[k], dtype=dtype, device=device)
            diff = res_p[k] - t_val
            total = total + wk * (diff * diff).mean()

    if w_eff["q"] != 0.0 and max_s >= 2 and (not is_dict_target or "q" in res_t):
        qt = torch.as_tensor(res_t["q"], dtype=dtype, device=device)
        qt_slice = qt[..., 2:max_s + 1] if qt.shape[-1] == res_p["q"].shape[-1] else qt
        dq = res_p["q"][..., 2:max_s + 1] - qt_slice
        total = total + w_eff["q"] * (dq * dq).mean()

    return total


__all__ = [
    "imt_image_torch",
    "imt_polygon_torch",
    "imt_shape_loss_torch",
]
