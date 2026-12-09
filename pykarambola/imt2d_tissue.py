"""Tissue-level 2D morphometry: orientational order fields, ROI/Laguerre Voronoi,
steerable tissue GNN graphs, and cross-compartment invariants.

Built purely on NumPy/SciPy and :mod:`pykarambola.imt2d`.
"""

import numpy as np
from scipy.ndimage import gaussian_filter as _ndimage_gaussian_filter
from scipy.spatial import ConvexHull, Delaunay, QhullError, Voronoi

from .imt2d import (
    _flat_columns_to_table,
    _output_schema_for_wanted,
    _parse_compute_2d,
    _parse_flags,
    _parse_return_format,
    _parse_spacing,
    _validate_max_s,
    _validate_s_order,
    imt_label_image,
    minkowski_map,
)


def orientational_order_field(
    image,
    threshold=0.5,
    *,
    s=2,
    sigma=5.0,
    spacing=(1.0, 1.0),
    boundary=0.0,
    method="interpolated",
    analyze="white",
    connect="white",
    xy_order=False,
    min_weight=1e-12,
):
    """Compute a spatially coarse-grained :math:`s`-fold orientational order field.

    Convolves both ``minkowski_map(..., s=s)`` (:math:`\\psi_s`) and
    ``minkowski_map(..., s=0)`` (:math:`\\psi_0`) with a Gaussian spatial kernel of
    width ``sigma``, returning:

    .. math::
        Q_s(x, y; \\sigma) = \\frac{|(G_\\sigma * \\psi_s)(x, y)|}{(G_\\sigma * \\psi_0)(x, y)}

    together with the coarse-grained complex order field, local boundary normal
    angle, and tangent director angle (modulo :math:`2\\pi / s`).

    Parameters
    ----------
    image : (H, W) or (W, H) array_like
        2D scalar image.
    threshold : float or 1D sequence of float, optional
        Isocontour threshold(s) forwarded to :func:`minkowski_map`.
    s : int, optional
        Orientational order ``s >= 1`` (default ``2`` for nematic order;
        use ``6`` for hexatic order, etc.).
    sigma : float or 2-tuple of float, optional
        Gaussian smoothing standard deviation (in pixels, matching image shape
        order). Default ``5.0``.
    spacing, boundary, method, analyze, connect, xy_order
        Forwarded to :func:`minkowski_map`. When ``boundary='periodic'``,
        spatial smoothing uses periodic ``mode='wrap'``.
    min_weight : float, optional
        Minimum local smoothed perimeter weight :math:`G_\\sigma * \\psi_0`
        below which ``order`` and angles are set to ``NaN``. Default ``1e-12``.

    Returns
    -------
    dict
        Dictionary with keys ``'order'``, ``'order_complex'``,
        ``'director_angle'``, ``'normal_angle'``, and ``'weight'``.
    """
    s = _validate_s_order(s)
    if s < 1:
        raise ValueError(f"s must be an integer >= 1 for orientational_order_field, got {s}")
    _parse_spacing(spacing, xy_order)
    _parse_flags(method, analyze, connect)

    if isinstance(sigma, (bool, np.bool_)):
        raise ValueError(f"sigma must be non-negative, got {sigma!r}")
    sig_arr = np.asarray(sigma, dtype=np.float64)
    if sig_arr.ndim == 0:
        sig_tuple = (float(sig_arr), float(sig_arr))
    elif sig_arr.ndim == 1 and sig_arr.size == 2:
        sig_tuple = (float(sig_arr[0]), float(sig_arr[1]))
    else:
        raise ValueError(f"sigma must be a scalar or 2-tuple, got {sigma!r}")
    if not (np.all(np.isfinite(sig_tuple)) and min(sig_tuple) >= 0.0):
        raise ValueError(f"sigma values must be finite and >= 0, got {sigma!r}")

    if isinstance(min_weight, (bool, np.bool_)) or not np.isfinite(float(min_weight)) or float(min_weight) < 0.0:
        raise ValueError(f"min_weight must be finite and >= 0, got {min_weight!r}")
    min_w = float(min_weight)

    psi_s = minkowski_map(
        image,
        threshold=threshold,
        s=s,
        spacing=spacing,
        boundary=boundary,
        method=method,
        analyze=analyze,
        connect=connect,
        xy_order=xy_order,
    )
    psi_0 = minkowski_map(
        image,
        threshold=threshold,
        s=0,
        spacing=spacing,
        boundary=boundary,
        method=method,
        analyze=analyze,
        connect=connect,
        xy_order=xy_order,
    ).real

    filter_mode = "wrap" if boundary == "periodic" else "constant"

    def _smooth_2d(arr2d):
        if sig_tuple[0] == 0.0 and sig_tuple[1] == 0.0:
            return arr2d.astype(np.float64, copy=True)
        return _ndimage_gaussian_filter(arr2d, sigma=sig_tuple, mode=filter_mode)

    def _eval_one(m_s, m_0):
        w = _smooth_2d(m_0)
        re_s = _smooth_2d(m_s.real)
        im_s = _smooth_2d(m_s.imag)
        valid = w > min_w
        denom = np.where(valid, w, 1.0)
        num = re_s + 1j * im_s
        order_c = np.where(valid, num / denom, np.nan + 1j * np.nan)
        order_mag = np.where(valid, np.clip(np.abs(order_c), 0.0, 1.0), np.nan)
        norm_ang = np.where(valid, np.angle(order_c) / float(s), np.nan)
        # Tangent rotates boundary normal by +pi/2 -> multiply psi_s by (i^s)
        dir_factor = (1j) ** s
        dir_ang = np.where(valid, np.angle(order_c * dir_factor) / float(s), np.nan)
        return {
            "order": order_mag,
            "order_complex": order_c,
            "director_angle": dir_ang,
            "normal_angle": norm_ang,
            "weight": w,
        }

    if psi_s.ndim == 2:
        return _eval_one(psi_s, psi_0)

    t_len = psi_s.shape[0]
    items = [_eval_one(psi_s[t], psi_0[t]) for t in range(t_len)]
    if t_len == 0:
        sh = psi_s.shape
        return {
            "order": np.empty(sh, dtype=np.float64),
            "order_complex": np.empty(sh, dtype=np.complex128),
            "director_angle": np.empty(sh, dtype=np.float64),
            "normal_angle": np.empty(sh, dtype=np.float64),
            "weight": np.empty(sh, dtype=np.float64),
        }
    return {k: np.stack([it[k] for it in items], axis=0) for k in items[0]}


def _signed_area_2d(poly):
    """Signed area of a 2D polygon (positive if CCW)."""
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _dedup_clean_poly(poly, tol_rel=1e-12):
    """Deduplicate consecutive nearly-identical vertices and verify positive area."""
    if poly is None or len(poly) < 3:
        return np.empty((0, 2), dtype=np.float64)
    arr = np.asarray(poly, dtype=np.float64)
    scale = float(np.max(np.hypot(arr[:, 0] - arr[:, 0].mean(), arr[:, 1] - arr[:, 1].mean())))
    if scale <= 0.0:
        return np.empty((0, 2), dtype=np.float64)
    diffs = np.roll(arr, -1, axis=0) - arr
    keep = np.hypot(diffs[:, 0], diffs[:, 1]) > tol_rel * scale
    if np.count_nonzero(keep) < 3:
        return np.empty((0, 2), dtype=np.float64)
    arr = arr[keep]
    sa = _signed_area_2d(arr)
    if abs(sa) <= 1e-14 * (scale ** 2):
        return np.empty((0, 2), dtype=np.float64)
    if sa < 0.0:
        arr = arr[::-1].copy()
    return arr


def _clip_poly_halfplane(poly, nx, ny, rhs, tol=1e-12):
    """Sutherland-Hodgman clip of polygon against nx * x + ny * y <= rhs."""
    m = len(poly)
    if m < 3:
        return np.empty((0, 2), dtype=np.float64)
    d = poly[:, 0] * nx + poly[:, 1] * ny - rhs
    max_d = float(np.max(d))
    min_d = float(np.min(d))
    if max_d <= tol:
        return poly
    if min_d > tol:
        return np.empty((0, 2), dtype=np.float64)

    out = []
    for k in range(m):
        a = poly[k]
        b = poly[(k + 1) % m]
        da = float(d[k])
        db = float(d[(k + 1) % m])
        in_a = da <= tol
        in_b = db <= tol
        if in_a and in_b:
            out.append(b)
        elif in_a and not in_b:
            denom = da - db
            t = 0.0 if abs(denom) < 1e-30 else min(max(da / denom, 0.0), 1.0)
            out.append(a + t * (b - a))
        elif not in_a and in_b:
            denom = da - db
            t = 0.0 if abs(denom) < 1e-30 else min(max(da / denom, 0.0), 1.0)
            out.append(a + t * (b - a))
            out.append(b)

    if len(out) < 3:
        return np.empty((0, 2), dtype=np.float64)
    return _dedup_clean_poly(np.asarray(out, dtype=np.float64), tol_rel=1e-12)


def _validate_convex_roi(roi):
    """Validate and orient a convex 2D ROI clipping polygon strictly CCW."""
    cp = np.asarray(roi, dtype=np.float64)
    if cp.ndim != 2 or cp.shape[1] != 2 or cp.shape[0] < 3 or not np.all(np.isfinite(cp)):
        raise ValueError("roi must be a finite (K, 2) polygon with K >= 3 vertices")
    cp = _dedup_clean_poly(cp, tol_rel=1e-12)
    if len(cp) < 3:
        raise ValueError("roi polygon is degenerate (zero area)")
    scale = float(np.max(np.hypot(cp[:, 0] - cp[:, 0].mean(), cp[:, 1] - cp[:, 1].mean())))
    # Check convexity: all consecutive CCW cross products >= 0
    k_len = len(cp)
    for idx in range(k_len):
        p0 = cp[idx]
        p1 = cp[(idx + 1) % k_len]
        p2 = cp[(idx + 2) % k_len]
        e1 = p1 - p0
        e2 = p2 - p1
        cross = float(e1[0] * e2[1] - e1[1] * e2[0])
        if cross < -1e-9 * (scale ** 2):
            raise ValueError("roi must be a convex 2D polygon")
    return cp


def clip_polygon_convex(poly, clip_poly):
    """Clip a 2D polygon against a convex 2D clipping polygon (Sutherland-Hodgman).

    Parameters
    ----------
    poly : (M, 2) array_like
        Subject polygon vertices.
    clip_poly : (K, 2) array_like
        Convex clipping polygon vertices (either orientation accepted).

    Returns
    -------
    np.ndarray of shape (M', 2)
        Clipped CCW polygon vertices, or empty ``(0, 2)`` array if disjoint.
    """
    clip_ccw = _validate_convex_roi(clip_poly)
    subj = np.asarray(poly, dtype=np.float64)
    if subj.ndim != 2 or subj.shape[1] != 2:
        raise ValueError(f"poly must have shape (M, 2), got {subj.shape}")
    if not np.all(np.isfinite(subj)):
        raise ValueError("poly must contain finite coordinates")
    cur = _dedup_clean_poly(subj, tol_rel=1e-12)
    if len(cur) < 3:
        return np.empty((0, 2), dtype=np.float64)

    scale = float(np.max(np.hypot(clip_ccw[:, 0] - clip_ccw[:, 0].mean(), clip_ccw[:, 1] - clip_ccw[:, 1].mean())))
    tol = 1e-12 * max(scale, 1.0)
    k_len = len(clip_ccw)
    for idx in range(k_len):
        p0 = clip_ccw[idx]
        p1 = clip_ccw[(idx + 1) % k_len]
        ex = float(p1[0] - p0[0])
        ey = float(p1[1] - p0[1])
        elen = float(np.hypot(ex, ey))
        if elen == 0.0:
            continue
        nx = ey / elen
        ny = -ex / elen
        rhs = nx * float(p0[0]) + ny * float(p0[1])
        cur = _clip_poly_halfplane(cur, nx, ny, rhs, tol=tol)
        if len(cur) < 3:
            return np.empty((0, 2), dtype=np.float64)
    return cur


def _parse_box_2d(box):
    """Parse periodic box parameter matching imt_pointpattern conventions."""
    if box is None:
        return None
    if isinstance(box, bool):
        raise ValueError(f"box must be a positive finite number or 2-tuple, got {box!r}")
    box_raw = np.asarray(box)
    if box_raw.dtype == np.bool_:
        raise ValueError(f"box must be a positive finite number or 2-tuple, got {box!r}")
    box_arr = np.asarray(box_raw, dtype=np.float64)
    if box_arr.ndim == 0:
        lx = ly = float(box_arr)
    elif box_arr.ndim == 1 and box_arr.size == 1:
        lx = ly = float(box_arr[0])
    elif box_arr.ndim == 1 and box_arr.size == 2:
        lx, ly = float(box_arr[0]), float(box_arr[1])
    else:
        raise ValueError(f"box must be a scalar or 1D array of length 1 or 2, got shape {box_arr.shape}")
    if not (np.isfinite(lx) and np.isfinite(ly) and lx > 0.0 and ly > 0.0):
        raise ValueError(f"box lengths must be positive finite numbers, got {(lx, ly)}")
    return (lx, ly)


def _clip_laguerre_cell_exact(seed_xy, w_i, init_poly_world, cand_pts, cand_w, cand_orig, scale_ref):
    """Compute exact Laguerre/Voronoi cell of one seed inside a convex domain.

    Works in seed-centered coordinates ``u = x - seed_xy`` to avoid quadratic
    coordinate cancellation, via iterative Sutherland-Hodgman half-plane clipping
    driven by the smallest signed power-plane offsets and vectorized violation
    checks. Also extracts exact shared edge neighbor IDs, shared edge lengths,
    and displacement vectors.
    """
    poly_u = np.asarray(init_poly_world, dtype=np.float64) - seed_xy[None, :]
    if len(poly_u) < 3:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    if cand_pts.shape[0] == 0:
        return _dedup_clean_poly(init_poly_world), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    disp = cand_pts - seed_xy[None, :]  # (M, 2)
    dist2 = disp[:, 0] ** 2 + disp[:, 1] ** 2
    norm_d = np.sqrt(dist2)
    valid_c = norm_d > 1e-14 * max(scale_ref, 1.0)
    if not np.any(valid_c):
        return _dedup_clean_poly(init_poly_world), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    disp = disp[valid_c]
    dist2 = dist2[valid_c]
    norm_d = norm_d[valid_c]
    dw = cand_w[valid_c] - float(w_i)
    orig = cand_orig[valid_c]

    # Power bisector: 2 * d . u <= ||d||^2 - (w_j - w_i)
    # Unit normal n = d / ||d||, signed offset c = (||d||^2 - dw) / (2 * ||d||)
    n_cand = disp / norm_d[:, None]
    c_cand = (dist2 - dw) / (2.0 * norm_d)

    order = np.argsort(c_cand)
    n_cand = n_cand[order]
    c_cand = c_cand[order]
    disp = disp[order]
    orig = orig[order]

    tol = 1e-12 * max(scale_ref, 1.0)
    used = np.zeros(n_cand.shape[0], dtype=bool)
    clipped_idxs = []

    k0 = min(16, n_cand.shape[0])
    for idx in range(k0):
        used[idx] = True
        clipped_idxs.append(idx)
        poly_u = _clip_poly_halfplane(poly_u, float(n_cand[idx, 0]), float(n_cand[idx, 1]), float(c_cand[idx]), tol=tol)
        if len(poly_u) < 3:
            return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    # Iteratively check remaining half-planes against current polygon vertices
    while True:
        viol = n_cand @ poly_u.T - c_cand[:, None]
        max_v = np.max(viol, axis=1)
        max_v[used] = -np.inf
        worst = int(np.argmax(max_v))
        if max_v[worst] <= tol:
            break
        # Clip top violators in ascending violation/offset batch
        viol_idxs = np.nonzero(max_v > tol)[0]
        for idx in viol_idxs[:8]:
            used[idx] = True
            clipped_idxs.append(int(idx))
            poly_u = _clip_poly_halfplane(poly_u, float(n_cand[idx, 0]), float(n_cand[idx, 1]), float(c_cand[idx]), tol=tol)
            if len(poly_u) < 3:
                return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    poly_world = _dedup_clean_poly(poly_u + seed_xy[None, :], tol_rel=1e-12)
    if len(poly_world) < 3:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    poly_u = poly_world - seed_xy[None, :]
    m_v = len(poly_u)
    poly_scale = float(np.max(np.hypot(poly_u[:, 0] - poly_u[:, 0].mean(), poly_u[:, 1] - poly_u[:, 1].mean())))
    edge_tol = 1e-7 * max(poly_scale, scale_ref, 1.0)

    # Identify shared Voronoi/Laguerre neighbor for each non-ROI interior edge
    c_arr = np.asarray(clipped_idxs, dtype=np.int64)
    nbr_ids = []
    nbr_lens = []
    nbr_vecs = []
    if c_arr.size > 0:
        res_v = np.abs(n_cand[c_arr] @ poly_u.T - c_cand[c_arr, None])  # (K_c, m_v)
        # Normal dot check prevents matching perpendicular edges at short corners
        nc_sub = n_cand[c_arr]
        for e in range(m_v):
            p0 = poly_u[e]
            p1 = poly_u[(e + 1) % m_v]
            dx_e = float(p1[0] - p0[0])
            dy_e = float(p1[1] - p0[1])
            elen = float(np.hypot(dx_e, dy_e))
            if elen <= 1e-12 * max(poly_scale, 1.0):
                continue
            out_nx = dy_e / elen
            out_ny = -dx_e / elen
            line_err = np.maximum(res_v[:, e], res_v[:, (e + 1) % m_v])
            align = nc_sub[:, 0] * out_nx + nc_sub[:, 1] * out_ny
            valid_line = (line_err <= edge_tol) & (align > 0.99)
            if np.any(valid_line):
                cand_match = np.nonzero(valid_line)[0]
                best = cand_match[int(np.argmin(line_err[cand_match]))]
                ci = int(c_arr[best])
                nbr_ids.append(int(orig[ci]))
                nbr_lens.append(elen)
                nbr_vecs.append(disp[ci].copy())

    vecs_arr = np.asarray(nbr_vecs, dtype=np.float64) if nbr_vecs else np.empty((0, 2), dtype=np.float64)
    return (
        poly_world,
        np.asarray(nbr_ids, dtype=np.int64),
        np.asarray(nbr_lens, dtype=np.float64),
        vecs_arr,
    )


def _laguerre_open_lower_hull(pts, w):
    """Open (unbounded-permitted) 2D Laguerre diagram via 3D lifted lower hull."""
    n = pts.shape[0]
    cells = [None] * n
    bounded = np.zeros(n, dtype=bool)
    neighbors = [np.empty(0, dtype=np.int64) for _ in range(n)]
    shared_lengths = [np.empty(0, dtype=np.float64) for _ in range(n)]
    edge_vectors = [np.empty((0, 2), dtype=np.float64) for _ in range(n)]

    if n < 3 or np.linalg.matrix_rank(pts - pts[0]) < 2:
        return cells, bounded, neighbors, shared_lengths, edge_vectors

    center = pts.mean(axis=0)
    rel = pts - center
    lifted = np.column_stack([rel[:, 0], rel[:, 1], rel[:, 0] ** 2 + rel[:, 1] ** 2 - w])
    try:
        hull = ConvexHull(lifted, qhull_options="Qt")
    except QhullError:
        return cells, bounded, neighbors, shared_lengths, edge_vectors

    eqs = hull.equations
    simplices = hull.simplices
    lower_mask = eqs[:, 2] < -1e-12
    lower_sims = simplices[lower_mask]
    lower_eqs = eqs[lower_mask]
    if lower_sims.shape[0] == 0:
        return cells, bounded, neighbors, shared_lengths, edge_vectors

    # Dual vertex of each lower-hull facet in world coords: vx = -A/(2C) + cx
    vx = -lower_eqs[:, 0] / (2.0 * lower_eqs[:, 2]) + center[0]
    vy = -lower_eqs[:, 1] / (2.0 * lower_eqs[:, 2]) + center[1]
    dual_verts = np.column_stack([vx, vy])

    # Build oriented triangles (a, b, c) with positive 2D orientation
    incident = [[] for _ in range(n)]
    for t_idx, (a, b, c) in enumerate(lower_sims):
        pa, pb, pc = rel[a], rel[b], rel[c]
        cross = float((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]))
        tri = (a, b, c) if cross >= 0.0 else (a, c, b)
        for pos in range(3):
            v0 = tri[pos]
            v1 = tri[(pos + 1) % 3]
            v2 = tri[(pos + 2) % 3]
            incident[v0].append((v1, v2, t_idx))

    # Determine which seeds sit in the interior of the active lower-hull 2D region
    active_verts = np.unique(lower_sims.ravel())
    if active_verts.size >= 3 and np.linalg.matrix_rank(rel[active_verts]) >= 2:
        try:
            del_act = Delaunay(rel[active_verts])
            interior_pts = del_act.find_simplex(rel) >= 0
        except QhullError:
            interior_pts = np.zeros(n, dtype=bool)
    else:
        interior_pts = np.zeros(n, dtype=bool)

    for i in range(n):
        inc = incident[i]
        if not inc:
            # Buried (swallowed) inside lower hull -> area 0; on hull outside -> unbounded
            if interior_pts[i]:
                cells[i] = np.empty((0, 2), dtype=np.float64)
                bounded[i] = True
            continue

        edge_map = {}
        ok = True
        for v_from, v_to, t_idx in inc:
            if v_from in edge_map:
                ok = False
                break
            edge_map[v_from] = (v_to, t_idx)
        if not ok or len(edge_map) < 3:
            continue

        start = inc[0][0]
        cur = start
        poly_list = []
        edge_neighbors = []
        visited = 0
        closed = False
        while cur in edge_map and visited <= len(edge_map):
            nxt, t_idx = edge_map[cur]
            poly_list.append(dual_verts[t_idx])
            edge_neighbors.append(cur)
            visited += 1
            cur = nxt
            if cur == start:
                closed = True
                break
        if not closed or visited != len(edge_map):
            # Boundary fan -> unbounded cell
            continue

        poly_raw = np.asarray(poly_list, dtype=np.float64)
        # Dual edge between tri(k-1) and tri(k) corresponds to edge cur=edge_neighbors[k]
        # Compute shared edge lengths before deduplication maps duplicate Cocircular vertices
        m = len(poly_raw)
        scale_i = float(np.max(np.hypot(poly_raw[:, 0] - poly_raw[:, 0].mean(), poly_raw[:, 1] - poly_raw[:, 1].mean())))
        if scale_i <= 0.0:
            cells[i] = np.empty((0, 2), dtype=np.float64)
            bounded[i] = True
            continue
        nbrs_i = []
        lens_i = []
        vecs_i = []
        for k in range(m):
            p_prev = poly_raw[(k - 1) % m]
            p_curr = poly_raw[k]
            elen = float(np.hypot(p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]))
            if elen > 1e-12 * scale_i:
                j = int(edge_neighbors[k])
                nbrs_i.append(j)
                lens_i.append(elen)
                vecs_i.append((pts[j] - pts[i]).copy())

        poly_clean = _dedup_clean_poly(poly_raw, tol_rel=1e-12)
        if len(poly_clean) < 3:
            cells[i] = np.empty((0, 2), dtype=np.float64)
            bounded[i] = True
        else:
            cells[i] = poly_clean
            bounded[i] = True
            neighbors[i] = np.asarray(nbrs_i, dtype=np.int64)
            shared_lengths[i] = np.asarray(lens_i, dtype=np.float64)
            edge_vectors[i] = np.asarray(vecs_i, dtype=np.float64) if vecs_i else np.empty((0, 2), dtype=np.float64)

    return cells, bounded, neighbors, shared_lengths, edge_vectors


def voronoi_laguerre_cells(seeds, *, box=None, roi=None, weights=None):
    """Compute exact 2D Voronoi or Laguerre (power) polygons with neighbor graph.

    Supports open domains, periodic boxes ``[0, Lx) x [0, Ly)``, convex ROI
    polygon clipping (eliminating border ``NaN`` cells in finite tissue
    samples), and arbitrary scalar power weights :math:`w_i` (e.g.
    :math:`w_i = R_i^2` or :math:`A_i / \\pi`).

    Parameters
    ----------
    seeds : (N, 2) array_like
        2D seed coordinates ``(x, y)``.
    box : float, (2,) tuple, or None, optional
        Periodic box size ``Lx`` or ``(Lx, Ly)``. Default ``None`` (non-periodic).
    roi : (K, 2) array_like or None, optional
        Optional convex 2D polygon clipping the tessellation cells.
    weights : (N,) array_like or None, optional
        Optional Laguerre power weights :math:`w_i` (cell minimizing
        :math:`\\|\\mathbf{x} - \\mathbf{s}_i\\|^2 - w_i`). ``None`` gives
        the standard unweighted Voronoi tessellation.

    Returns
    -------
    dict
        Dictionary with:

        - ``'cells'``: list of length ``N`` of CCW ``(M_i, 2)`` arrays,
          ``(0, 2)`` empty arrays for swallowed zero-area Laguerre cells, or
          ``None`` for unbounded cells (open domain without ``roi``).
        - ``'bounded'``: ``(N,)`` bool array (False only for unbounded cells).
        - ``'neighbors'``: list of length ``N`` of 1D int64 neighbor seed IDs.
        - ``'shared_lengths'``: list of length ``N`` of 1D float64 shared edge lengths.
        - ``'edge_vectors'``: list of length ``N`` of ``(K_i, 2)`` displacement vectors
          :math:`\\mathbf{s}_j - \\mathbf{s}_i` (minimum-image under periodic ``box``).
        - ``'box'``: ``(lx, ly)`` or ``None``.
    """
    pts = np.asarray(seeds, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"seeds must have shape (N, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("seeds must contain only finite coordinates")
    n = pts.shape[0]

    box_t = _parse_box_2d(box)
    roi_ccw = _validate_convex_roi(roi) if roi is not None else None

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or w.shape[0] != n or not np.all(np.isfinite(w)):
            raise ValueError(f"weights must be a finite 1D array of length {n}, got shape {w.shape}")
    else:
        w = None

    if n == 0:
        return {
            "cells": [],
            "bounded": np.empty(0, dtype=bool),
            "neighbors": [],
            "shared_lengths": [],
            "edge_vectors": [],
            "box": box_t,
        }

    # Case 1: Open domain without ROI (weights=None -> Qhull Voronoi, else lifted lower hull)
    if box_t is None and roi_ccw is None:
        if w is not None:
            cells, bounded, neighbors, shared_lengths, edge_vectors = _laguerre_open_lower_hull(pts, w)
            return {
                "cells": cells,
                "bounded": bounded,
                "neighbors": neighbors,
                "shared_lengths": shared_lengths,
                "edge_vectors": edge_vectors,
                "box": None,
            }

        cells = [None] * n
        bounded = np.zeros(n, dtype=bool)
        neighbors = [np.empty(0, dtype=np.int64) for _ in range(n)]
        shared_lengths = [np.empty(0, dtype=np.float64) for _ in range(n)]
        edge_vectors = [np.empty((0, 2), dtype=np.float64) for _ in range(n)]

        if n < 4 or np.linalg.matrix_rank(pts - pts[0]) < 2:
            return {
                "cells": cells,
                "bounded": bounded,
                "neighbors": neighbors,
                "shared_lengths": shared_lengths,
                "edge_vectors": edge_vectors,
                "box": None,
            }
        vor = Voronoi(pts)
        verts_all = vor.vertices
        for i in range(n):
            reg = vor.regions[vor.point_region[i]]
            if not reg or -1 in reg:
                continue
            poly = verts_all[reg]
            if poly.shape[0] < 3:
                continue
            poly_c = poly.mean(axis=0)
            rel = poly - poly_c
            poly = poly[np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))]
            poly = _dedup_clean_poly(poly)
            if len(poly) >= 3:
                cells[i] = poly
                bounded[i] = True

        nbr_lists = [[] for _ in range(n)]
        len_lists = [[] for _ in range(n)]
        vec_lists = [[] for _ in range(n)]
        for (p_i, p_j), (v0, v1) in zip(vor.ridge_points, vor.ridge_vertices):
            if v0 == -1 or v1 == -1:
                continue
            elen = float(np.hypot(*(verts_all[v1] - verts_all[v0])))
            if elen <= 1e-14:
                continue
            if bounded[p_i]:
                nbr_lists[p_i].append(int(p_j))
                len_lists[p_i].append(elen)
                vec_lists[p_i].append((pts[p_j] - pts[p_i]).copy())
            if bounded[p_j]:
                nbr_lists[p_j].append(int(p_i))
                len_lists[p_j].append(elen)
                vec_lists[p_j].append((pts[p_i] - pts[p_j]).copy())
        for i in range(n):
            if nbr_lists[i]:
                neighbors[i] = np.asarray(nbr_lists[i], dtype=np.int64)
                shared_lengths[i] = np.asarray(len_lists[i], dtype=np.float64)
                edge_vectors[i] = np.asarray(vec_lists[i], dtype=np.float64)

        return {
            "cells": cells,
            "bounded": bounded,
            "neighbors": neighbors,
            "shared_lengths": shared_lengths,
            "edge_vectors": edge_vectors,
            "box": None,
        }

    # Case 2 & 3: ROI-clipped and/or Periodic box
    w_eff = np.zeros(n, dtype=np.float64) if w is None else w
    if box_t is not None:
        lx, ly = box_t
        in_box = (
            (pts[:, 0] >= 0.0) & (pts[:, 0] < lx)
            & (pts[:, 1] >= 0.0) & (pts[:, 1] < ly)
        )
        if not np.all(in_box):
            bad_idx = int(np.nonzero(~in_box)[0][0])
            raise ValueError(
                f"seed {bad_idx} at {tuple(pts[bad_idx])} lies outside periodic box [0, {lx}) x [0, {ly})"
            )
        shifts = np.array(
            [
                (0.0, 0.0),
                (-lx, -ly), (-lx, 0.0), (-lx, ly),
                (0.0, -ly),             (0.0, ly),
                (lx, -ly),  (lx, 0.0),  (lx, ly),
            ],
            dtype=np.float64,
        )
        tiled_pts = (pts[None, :, :] + shifts[:, None, :]).reshape(-1, 2)
        tiled_w = np.tile(w_eff, 9)
        tiled_orig = np.tile(np.arange(n, dtype=np.int64), 9)
        scale_ref = float(max(lx, ly))
    else:
        tiled_pts = pts
        tiled_w = w_eff
        tiled_orig = np.arange(n, dtype=np.int64)
        scale_ref = float(
            max(np.ptp(roi_ccw[:, 0]), np.ptp(roi_ccw[:, 1]), 1.0)
        )

    cells = [None] * n
    bounded = np.ones(n, dtype=bool)
    neighbors = [np.empty(0, dtype=np.int64) for _ in range(n)]
    shared_lengths = [np.empty(0, dtype=np.float64) for _ in range(n)]
    edge_vectors = [np.empty((0, 2), dtype=np.float64) for _ in range(n)]

    all_idx = np.arange(tiled_pts.shape[0], dtype=np.int64)
    for i in range(n):
        keep_cand = all_idx != i  # index i in tiled_pts is seed i at shift (0, 0)
        if box_t is not None:
            lx, ly = box_t
            sx, sy = float(pts[i, 0]), float(pts[i, 1])
            # Exact periodic guarantee: equal-weight ghost shifts bound cell inside +/- L/2
            init_poly = np.array([
                [sx - 0.5 * lx, sy - 0.5 * ly],
                [sx + 0.5 * lx, sy - 0.5 * ly],
                [sx + 0.5 * lx, sy + 0.5 * ly],
                [sx - 0.5 * lx, sy + 0.5 * ly],
            ], dtype=np.float64)
        else:
            init_poly = roi_ccw

        poly_i, nbrs_i, lens_i, vecs_i = _clip_laguerre_cell_exact(
            pts[i],
            w_eff[i],
            init_poly,
            tiled_pts[keep_cand],
            tiled_w[keep_cand],
            tiled_orig[keep_cand],
            scale_ref,
        )

        # Apply optional ROI clip on top of periodic cell and re-filter active neighbor edges
        if box_t is not None and roi_ccw is not None and len(poly_i) >= 3:
            poly_i = clip_polygon_convex(poly_i, roi_ccw)
            if len(poly_i) >= 3 and nbrs_i.size > 0:
                # Re-verify edges touching original neighbor bisectors after ROI cut
                poly_u = poly_i - pts[i][None, :]
                m_v = len(poly_u)
                poly_scale = float(np.max(np.hypot(poly_u[:, 0] - poly_u[:, 0].mean(), poly_u[:, 1] - poly_u[:, 1].mean())))
                edge_tol = 1e-7 * max(poly_scale, scale_ref, 1.0)
                keep_e = []
                # Use previously matched vectors to match surviving edges
                norm_v = np.hypot(vecs_i[:, 0], vecs_i[:, 1])
                valid_v = norm_v > 0.0
                if np.any(valid_v):
                    v_sub = vecs_i[valid_v]
                    id_sub = nbrs_i[valid_v]
                    dw_sub = w_eff[id_sub] - w_eff[i]
                    nv = v_sub / norm_v[valid_v, None]
                    cv = (norm_v[valid_v] ** 2 - dw_sub) / (2.0 * norm_v[valid_v])
                    res_v = np.abs(nv @ poly_u.T - cv[:, None])
                    new_ids, new_lens, new_vecs = [], [], []
                    for e in range(m_v):
                        p0, p1 = poly_u[e], poly_u[(e + 1) % m_v]
                        dx_e, dy_e = float(p1[0] - p0[0]), float(p1[1] - p0[1])
                        elen = float(np.hypot(dx_e, dy_e))
                        if elen <= 1e-12 * max(poly_scale, 1.0):
                            continue
                        out_nx, out_ny = dy_e / elen, -dx_e / elen
                        line_err = np.maximum(res_v[:, e], res_v[:, (e + 1) % m_v])
                        align = nv[:, 0] * out_nx + nv[:, 1] * out_ny
                        vm = (line_err <= edge_tol) & (align > 0.99)
                        if np.any(vm):
                            cm = np.nonzero(vm)[0]
                            best = cm[int(np.argmin(line_err[cm]))]
                            new_ids.append(int(id_sub[best]))
                            new_lens.append(elen)
                            new_vecs.append(v_sub[best].copy())
                    nbrs_i = np.asarray(new_ids, dtype=np.int64)
                    lens_i = np.asarray(new_lens, dtype=np.float64)
                    vecs_i = np.asarray(new_vecs, dtype=np.float64) if new_vecs else np.empty((0, 2), dtype=np.float64)
            elif len(poly_i) < 3:
                nbrs_i = np.empty(0, dtype=np.int64)
                lens_i = np.empty(0, dtype=np.float64)
                vecs_i = np.empty((0, 2), dtype=np.float64)

        cells[i] = poly_i
        neighbors[i] = nbrs_i
        shared_lengths[i] = lens_i
        edge_vectors[i] = vecs_i

    return {
        "cells": cells,
        "bounded": bounded,
        "neighbors": neighbors,
        "shared_lengths": shared_lengths,
        "edge_vectors": edge_vectors,
        "box": box_t,
    }


def _parse_neighbor_orders(neighbor_orders):
    """Validate optional neighbor order sequence such as (2, 6)."""
    if neighbor_orders is None:
        return ()
    if isinstance(neighbor_orders, (bool, np.bool_)):
        raise ValueError(f"neighbor_orders must be positive integers, got {neighbor_orders!r}")
    if np.isscalar(neighbor_orders):
        arr = [neighbor_orders]
    else:
        arr = list(neighbor_orders)
    out = []
    seen = set()
    for v in arr:
        sv = _validate_s_order(v)
        if sv < 1:
            raise ValueError(f"neighbor order must be >= 1, got {sv}")
        if sv not in seen:
            seen.add(sv)
            out.append(sv)
    return tuple(out)


def _compute_neighbor_order_metrics(tess, psi_arr, orders, max_s):
    """Compute bond-orientational and cell-shape neighbor order metrics."""
    n = len(tess["cells"])
    neighbors = tess["neighbors"]
    edge_vectors = tess["edge_vectors"]
    bounded = tess["bounded"]
    out = {}
    for p in orders:
        psi_bond = np.full(n, np.nan + 1j * np.nan, dtype=np.complex128)
        q_bond = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            if not bounded[i]:
                continue
            vecs = edge_vectors[i]
            if vecs.shape[0] == 0:
                continue
            angles = np.arctan2(vecs[:, 1], vecs[:, 0])
            val = complex(np.mean(np.exp(1j * float(p) * angles)))
            psi_bond[i] = val
            q_bond[i] = abs(val)
        out[f"psi_bond_{p}"] = psi_bond
        out[f"q_bond_{p}"] = q_bond

        psi_nbr = np.full(n, np.nan + 1j * np.nan, dtype=np.complex128)
        q_nbr = np.full(n, np.nan, dtype=np.float64)
        if p <= max_s:
            for i in range(n):
                if not bounded[i]:
                    continue
                idxs = np.unique(np.concatenate([[i], neighbors[i]]))
                num = 0.0 + 0.0j
                den = 0.0
                for j in idxs:
                    p0_j = float(psi_arr[j, 0].real)
                    ps_j = psi_arr[j, p]
                    if np.isfinite(p0_j) and p0_j > 0.0 and np.isfinite(ps_j.real) and np.isfinite(ps_j.imag):
                        num += ps_j
                        den += p0_j
                if den > 0.0:
                    val = complex(num / den)
                    psi_nbr[i] = val
                    q_nbr[i] = abs(val)
        out[f"psi_neighbor_{p}"] = psi_nbr
        out[f"q_neighbor_{p}"] = q_nbr
    return out


def tissue_order_parameters(
    seeds,
    *,
    box=None,
    roi=None,
    weights=None,
    orders=(2, 6),
    max_s=6,
    compute="imt",
):
    """Compute per-cell IMTs and local/global tissue orientational order parameters.

    Wraps :func:`imt_pointpattern` with ``roi``, ``weights``, and
    ``neighbor_orders``, and appends tissue-wide mean/global order scalars.
    """
    from .imt2d import imt_pointpattern

    ord_t = _parse_neighbor_orders(orders)
    max_s = _validate_max_s(max_s)
    if ord_t and max_s < max(ord_t):
        max_s = max(ord_t)

    res = imt_pointpattern(
        seeds,
        box=box,
        roi=roi,
        weights=weights,
        max_s=max_s,
        compute=compute,
        neighbor_orders=ord_t,
    )
    valid_cell = np.isfinite(res["isoper"])
    res["mean_isoper"] = float(np.mean(res["isoper"][valid_cell])) if np.any(valid_cell) else np.nan
    valid_beta = np.isfinite(res["w102_beta"])
    res["mean_w102_beta"] = float(np.mean(res["w102_beta"][valid_beta])) if np.any(valid_beta) else np.nan
    for p in ord_t:
        pb = res[f"psi_bond_{p}"]
        qb = res[f"q_bond_{p}"]
        vb = np.isfinite(qb)
        res[f"mean_q_bond_{p}"] = float(np.mean(qb[vb])) if np.any(vb) else np.nan
        res[f"global_psi_bond_{p}"] = float(np.abs(np.mean(pb[vb]))) if np.any(vb) else np.nan

        pn = res[f"psi_neighbor_{p}"]
        qn = res[f"q_neighbor_{p}"]
        vn = np.isfinite(qn)
        res[f"mean_q_neighbor_{p}"] = float(np.mean(qn[vn])) if np.any(vn) else np.nan
        res[f"global_psi_neighbor_{p}"] = float(np.abs(np.mean(pn[vn]))) if np.any(vn) else np.nan
    return res


def tissue_gnn_features(
    seeds,
    *,
    box=None,
    roi=None,
    weights=None,
    max_s=6,
    orders=(2, 6),
    compute="imt",
):
    """Build an :math:`SO(2)`-equivariant tissue graph from Voronoi/Laguerre cells.

    Returns edge connectivity, minimum-image displacement vectors, shared ridge
    lengths, :math:`E(2)`-invariant node scalars, and steerable :math:`SO(2)`
    complex irreps :math:`\\hat{\\psi}_s = \\psi_s / \\psi_0` for :math:`s = 1\\dots\\text{max\\_s}`.

    Under any global 2D rotation by :math:`\\theta`:

    - ``node_scalars``, ``edge_dist``, and ``edge_shared_length`` are invariant.
    - ``edge_vec`` transforms by the 2x2 rotation matrix :math:`R(\\theta)`.
    - ``node_irreps[:, s - 1, :]`` transforms by :math:`R(s\\theta)`.

    Parameters
    ----------
    seeds : (N, 2) array_like
        2D cell centroid / seed coordinates ``(x, y)``.
    box, roi, weights
        Forwarded to :func:`voronoi_laguerre_cells`.
    max_s : int, optional
        Maximum irrep order (default 6).
    orders : sequence of int, optional
        Bond / neighborhood order parameters included in ``node_scalars``.
    compute : str or sequence of str, optional
        Base IMT computation passed to :func:`imt_pointpattern` (default ``'imt'``).

    Returns
    -------
    dict
        Dictionary with keys ``'edge_index'`` ``(2, E)``, ``'edge_vec'``
        ``(E, 2)``, ``'edge_dist'`` ``(E,)``, ``'edge_shared_length'`` ``(E,)``,
        ``'node_scalars'`` ``(N, F)``, ``'node_scalar_names'``,
        ``'node_irreps'`` ``(N, max_s, 2)``, ``'irrep_orders'``, and
        ``'cell_features'``.
    """
    from .imt2d import imt_pointpattern

    max_s = _validate_max_s(max_s)
    if max_s < 1:
        raise ValueError(f"max_s must be >= 1 for tissue_gnn_features, got {max_s}")
    ord_t = _parse_neighbor_orders(orders)
    eff_max_s = max(max_s, max(ord_t)) if ord_t else max_s

    tess = voronoi_laguerre_cells(seeds, box=box, roi=roi, weights=weights)
    n = len(tess["cells"])
    feats = imt_pointpattern(
        seeds,
        box=box,
        roi=roi,
        weights=weights,
        max_s=eff_max_s,
        compute=compute,
        neighbor_orders=ord_t,
    )

    scalar_cols = [
        ("area", feats["area"]),
        ("perimeter", feats["perimeter"]),
        ("isoper", feats["isoper"]),
        ("w102_beta", feats["w102_beta"]),
    ]
    for s in range(2, max_s + 1):
        scalar_cols.append((f"q_{s}", feats["q"][:, s]))
    for p in ord_t:
        scalar_cols.append((f"q_bond_{p}", feats[f"q_bond_{p}"]))
        scalar_cols.append((f"q_neighbor_{p}", feats[f"q_neighbor_{p}"]))

    scalar_names = [name for name, _ in scalar_cols]
    node_scalars = (
        np.column_stack([arr for _, arr in scalar_cols]).astype(np.float64)
        if n > 0 else np.empty((0, len(scalar_cols)), dtype=np.float64)
    )

    # Normalized SO(2)-steerable irreps hat_psi_s = psi_s / psi_0 for s = 1..max_s
    node_irreps = np.full((n, max_s, 2), np.nan, dtype=np.float64)
    if n > 0:
        psi0 = feats["psi"][:, 0].real
        valid0 = np.isfinite(psi0) & (psi0 > 0.0)
        denom = np.where(valid0, psi0, 1.0)[:, None]
        hat = feats["psi"][:, 1:max_s + 1] / denom
        hat[~valid0, :] = np.nan + 1j * np.nan
        node_irreps[:, :, 0] = hat.real
        node_irreps[:, :, 1] = hat.imag

    # Build deterministic directed edge list from shared Voronoi/Laguerre ridges
    src_list = []
    dst_list = []
    vec_list = []
    len_list = []
    for i in range(n):
        nbrs_i = tess["neighbors"][i]
        vecs_i = tess["edge_vectors"][i]
        lens_i = tess["shared_lengths"][i]
        for k in range(nbrs_i.size):
            j = int(nbrs_i[k])
            if n > 1 and j == i and box is None:
                continue
            src_list.append(i)
            dst_list.append(j)
            vec_list.append(vecs_i[k])
            len_list.append(float(lens_i[k]))

    if src_list:
        edge_index = np.vstack([
            np.asarray(src_list, dtype=np.int64),
            np.asarray(dst_list, dtype=np.int64),
        ])
        edge_vec = np.asarray(vec_list, dtype=np.float64)
        edge_dist = np.hypot(edge_vec[:, 0], edge_vec[:, 1])
        edge_shared_length = np.asarray(len_list, dtype=np.float64)
    else:
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_vec = np.empty((0, 2), dtype=np.float64)
        edge_dist = np.empty(0, dtype=np.float64)
        edge_shared_length = np.empty(0, dtype=np.float64)

    return {
        "edge_index": edge_index,
        "edge_vec": edge_vec,
        "edge_dist": edge_dist,
        "edge_shared_length": edge_shared_length,
        "node_scalars": node_scalars,
        "node_scalar_names": scalar_names,
        "node_irreps": node_irreps,
        "irrep_orders": np.arange(1, max_s + 1, dtype=np.int64),
        "cell_features": feats,
    }


def _cross_compartment_schema():
    """Ordered column schema for cross_compartment_invariants."""
    return [
        ("label", np.int64),
        ("area_inner", np.float64),
        ("area_outer", np.float64),
        ("area_ratio", np.float64),
        ("perimeter_inner", np.float64),
        ("perimeter_outer", np.float64),
        ("perimeter_ratio", np.float64),
        ("isoper_ratio", np.float64),
        ("beta_diff", np.float64),
        ("centroid_displacement_phys", np.float64),
        ("centroid_displacement", np.float64),
        ("align_w102", np.float64),
        ("align_w020", np.float64),
        ("displacement_axis_align", np.float64),
        ("phase_coupling_2_re", np.float64),
        ("phase_coupling_2_im", np.float64),
        ("containment_fraction", np.float64),
    ]


def cross_compartment_invariants(
    inner_labels,
    outer_labels,
    *,
    spacing=(1.0, 1.0),
    xy_order=False,
    pad=True,
    smooth=None,
    smooth_sigma=0.7,
    max_s=6,
    return_format="arrays",
):
    """Compute paired :math:`E(2)`-invariant cross-compartment morphometry.

    Matches non-zero label IDs present in both ``inner_labels`` (e.g. nuclei)
    and ``outer_labels`` (e.g. whole cells) and computes compartment size
    ratios, dimensionless centroid displacement, principal-axis alignments
    (:math:`\\cos(2(\\alpha^{\\text{in}} - \\alpha^{\\text{out}}))`), displacement-axis
    polarity alignment, complex double-angle phase coupling, and overlap
    containment fraction.

    Parameters
    ----------
    inner_labels : (H, W) or (W, H) array_like of int or bool
        Inner compartment label mask (e.g. nuclei).
    outer_labels : (H, W) or (W, H) array_like of int or bool
        Outer compartment label mask (e.g. cell bodies) with matching shape.
    spacing : float or 2-tuple of float, optional
        Pixel spacing matching array shape order. Default ``(1.0, 1.0)``.
    xy_order : bool, optional
        If False (default), ``(row, col)``; if True, Cartesian ``(x, y)``.
    pad : bool, optional
        1-pixel zero-padding for border objects. Default True.
    smooth : None, 'gaussian', 'sdf', or float, optional
        Optional anti-aliasing mode forwarded to :func:`imt_label_image`.
    smooth_sigma : float, optional
        Smoothing sigma (pixels) when ``smooth`` is active. Default ``0.7``.
    max_s : int, optional
        Maximum angular order (must be >= 2; default 6).
    return_format : {'arrays', 'dict', 'table'}, optional
        Output format: ``'arrays'`` (default), ``'dict'`` (keyed by label ID),
        or ``'table'`` (1D structured NumPy array).

    Returns
    -------
    dict or np.ndarray
        Paired cross-compartment invariants for matched labels.
    """
    max_s = _validate_max_s(max_s)
    if max_s < 2:
        raise ValueError(f"max_s must be >= 2 for cross_compartment_invariants, got {max_s}")
    return_format = _parse_return_format(return_format)

    a_in = np.asarray(inner_labels)
    a_out = np.asarray(outer_labels)
    if a_in.ndim != 2 or a_out.ndim != 2 or a_in.shape != a_out.shape:
        raise ValueError(
            f"inner_labels and outer_labels must have matching 2D shapes, "
            f"got {a_in.shape} and {a_out.shape}"
        )

    if a_in.dtype == np.bool_:
        a_in = a_in.astype(np.int64)
    if a_out.dtype == np.bool_:
        a_out = a_out.astype(np.int64)

    need_compute = ["imt", "w010", "w020"]
    in_cols = imt_label_image(
        a_in,
        spacing=spacing,
        pad=pad,
        max_s=max_s,
        xy_order=xy_order,
        compute=need_compute,
        center="reference_centroid",
        smooth=smooth,
        smooth_sigma=smooth_sigma,
        return_format="arrays",
    )
    out_cols = imt_label_image(
        a_out,
        spacing=spacing,
        pad=pad,
        max_s=max_s,
        xy_order=xy_order,
        compute=need_compute,
        center="reference_centroid",
        smooth=smooth,
        smooth_sigma=smooth_sigma,
        return_format="arrays",
    )

    lab_in = in_cols["label"]
    lab_out = out_cols["label"]
    common, idx_in, idx_out = np.intersect1d(lab_in, lab_out, return_indices=True)
    m = int(common.size)

    schema = _cross_compartment_schema()
    if m == 0:
        if return_format == "dict":
            return {}
        cols = {name: np.empty(0, dtype=dt) for name, dt in schema}
        return cols if return_format == "arrays" else _flat_columns_to_table(cols)

    area_in = in_cols["area"][idx_in]
    area_out = out_cols["area"][idx_out]
    perim_in = in_cols["perimeter"][idx_in]
    perim_out = out_cols["perimeter"][idx_out]
    beta_in = in_cols["w102_beta"][idx_in]
    beta_out = out_cols["w102_beta"][idx_out]
    iso_in = in_cols["isoper"][idx_in]
    iso_out = out_cols["isoper"][idx_out]

    area_ratio = np.where(area_out > 0.0, area_in / np.where(area_out > 0.0, area_out, 1.0), np.nan)
    perim_ratio = np.where(perim_out > 0.0, perim_in / np.where(perim_out > 0.0, perim_out, 1.0), np.nan)
    iso_ratio = np.where(iso_out > 0.0, iso_in / np.where(iso_out > 0.0, iso_out, 1.0), np.nan)
    beta_diff = beta_in - beta_out

    # Centroids c = w010 / area under center='reference_centroid'
    c_in_x = np.where(area_in > 0.0, in_cols["w010_x"][idx_in] / np.where(area_in > 0.0, area_in, 1.0), np.nan)
    c_in_y = np.where(area_in > 0.0, in_cols["w010_y"][idx_in] / np.where(area_in > 0.0, area_in, 1.0), np.nan)
    c_out_x = np.where(area_out > 0.0, out_cols["w010_x"][idx_out] / np.where(area_out > 0.0, area_out, 1.0), np.nan)
    c_out_y = np.where(area_out > 0.0, out_cols["w010_y"][idx_out] / np.where(area_out > 0.0, area_out, 1.0), np.nan)
    dx_c = c_in_x - c_out_x
    dy_c = c_in_y - c_out_y
    disp_phys = np.hypot(dx_c, dy_c)
    disp_norm = np.where(area_out > 0.0, disp_phys / np.sqrt(np.where(area_out > 0.0, area_out, 1.0)), np.nan)

    # Complex double-angle boundary moments psi_2 / psi_0
    p0_in = in_cols["psi_0_re"][idx_in]
    p0_out = out_cols["psi_0_re"][idx_out]
    z2_in = (in_cols["psi_2_re"][idx_in] + 1j * in_cols["psi_2_im"][idx_in]) / np.where(p0_in > 0.0, p0_in, np.nan)
    z2_out = (out_cols["psi_2_re"][idx_out] + 1j * out_cols["psi_2_im"][idx_out]) / np.where(p0_out > 0.0, p0_out, np.nan)
    coupling = z2_in * np.conj(z2_out)

    mag_in = np.abs(z2_in)
    mag_out = np.abs(z2_out)
    valid_u = np.isfinite(mag_in) & np.isfinite(mag_out) & (mag_in > 1e-12) & (mag_out > 1e-12)
    denom_u = np.where(valid_u, mag_in * mag_out, 1.0)
    align_w102 = np.where(valid_u, coupling.real / denom_u, np.nan)

    # Principal W020 eigenvector alignment cos(2 * (theta_in - theta_out)) = 2 * (v_in . v_out)^2 - 1
    e0_in, e1_in = in_cols["w020_eigval_0"][idx_in], in_cols["w020_eigval_1"][idx_in]
    e0_out, e1_out = out_cols["w020_eigval_0"][idx_out], out_cols["w020_eigval_1"][idx_out]
    vx_in, vy_in = in_cols["w020_eigvec_1_x"][idx_in], in_cols["w020_eigvec_1_y"][idx_in]
    vx_out, vy_out = out_cols["w020_eigvec_1_x"][idx_out], out_cols["w020_eigvec_1_y"][idx_out]
    aniso_in = np.abs(e1_in - e0_in) > 1e-12 * (np.abs(e1_in) + np.abs(e0_in) + 1e-30)
    aniso_out = np.abs(e1_out - e0_out) > 1e-12 * (np.abs(e1_out) + np.abs(e0_out) + 1e-30)
    valid_w020 = aniso_in & aniso_out & np.isfinite(vx_in) & np.isfinite(vx_out)
    dot_v = vx_in * vx_out + vy_in * vy_out
    align_w020 = np.where(valid_w020, 2.0 * (dot_v ** 2) - 1.0, np.nan)

    # Alignment between centroid displacement and outer major axis
    valid_disp = np.isfinite(disp_phys) & (disp_phys > 1e-12) & aniso_out & np.isfinite(vx_out)
    safe_d = np.where(valid_disp, disp_phys, 1.0)
    dot_d = (dx_c / safe_d) * vx_out + (dy_c / safe_d) * vy_out
    disp_axis_align = np.where(valid_disp, 2.0 * (dot_d ** 2) - 1.0, np.nan)

    # Pixel-level overlap / containment fraction of inner pixels inside paired outer label
    flat_in = a_in.ravel()
    flat_out = a_out.ravel()
    nz = flat_in != 0
    in_nz = flat_in[nz]
    out_nz = flat_out[nz]
    pos_in = np.searchsorted(common, in_nz)
    matched_in = (pos_in < m) & (common[np.minimum(pos_in, m - 1)] == in_nz)
    pos_m = pos_in[matched_in]
    same_both = matched_in.copy()
    same_both[matched_in] = in_nz[matched_in] == out_nz[matched_in]
    tot_in_px = np.bincount(pos_m, minlength=m)
    overlap_px = np.bincount(pos_in[same_both], minlength=m)
    contain_frac = np.where(tot_in_px > 0, overlap_px / np.where(tot_in_px > 0, tot_in_px, 1), np.nan)

    cols = {
        "label": common.astype(np.int64),
        "area_inner": area_in.astype(np.float64),
        "area_outer": area_out.astype(np.float64),
        "area_ratio": area_ratio.astype(np.float64),
        "perimeter_inner": perim_in.astype(np.float64),
        "perimeter_outer": perim_out.astype(np.float64),
        "perimeter_ratio": perim_ratio.astype(np.float64),
        "isoper_ratio": iso_ratio.astype(np.float64),
        "beta_diff": beta_diff.astype(np.float64),
        "centroid_displacement_phys": disp_phys.astype(np.float64),
        "centroid_displacement": disp_norm.astype(np.float64),
        "align_w102": align_w102.astype(np.float64),
        "align_w020": align_w020.astype(np.float64),
        "displacement_axis_align": disp_axis_align.astype(np.float64),
        "phase_coupling_2_re": coupling.real.astype(np.float64),
        "phase_coupling_2_im": coupling.imag.astype(np.float64),
        "containment_fraction": contain_frac.astype(np.float64),
    }
    if return_format == "arrays":
        return cols
    if return_format == "table":
        return _flat_columns_to_table(cols)

    out_dict = {}
    keys = [k for k in cols if k != "label"]
    for i, lab in enumerate(common):
        out_dict[int(lab)] = {k: float(cols[k][i]) for k in keys}
    return out_dict


__all__ = [
    "clip_polygon_convex",
    "cross_compartment_invariants",
    "orientational_order_field",
    "tissue_gnn_features",
    "tissue_order_parameters",
    "voronoi_laguerre_cells",
]
