"""2.5D (Z, Y, X) slice-stack and (T, Y, X) time-series helpers for 2D IMTs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .imt2d import (
    _flat_columns_to_table,
    _output_schema_for_wanted,
    _parse_compute_2d,
    _parse_n_jobs,
    _parse_return_format,
    _parse_spacing,
    _stack_2d_results,
    _stacked_to_flat_columns,
    _validate_max_s,
    imt_image,
    imt_label_image,
)


def _parse_stack_spacing(spacing, xy_order):
    """Parse scalar, 2-tuple, or 3-tuple spacing for a 3D (Z, Y, X) stack."""
    if isinstance(spacing, (bool, np.bool_)):
        raise ValueError(f"spacing must be positive finite numbers, got {spacing!r}")
    if np.isscalar(spacing):
        sz = float(spacing)
        sp2 = (sz, sz)
    else:
        arr = np.asarray(spacing, dtype=np.float64)
        if arr.ndim != 1 or arr.size not in (2, 3):
            raise ValueError(
                f"spacing for a 3D stack must be scalar, 2-tuple, or 3-tuple, got shape {arr.shape}"
            )
        if arr.size == 2:
            sz = 1.0
            sp2 = (float(arr[0]), float(arr[1]))
        else:
            sz = float(arr[0])
            sp2 = (float(arr[1]), float(arr[2]))
    if not (np.isfinite(sz) and sz > 0.0):
        raise ValueError(f"z-spacing must be positive finite, got {sz!r}")
    _parse_spacing(sp2, xy_order)
    return sz, sp2


def _parse_times(nt, dt, times):
    """Return validated 1D strictly increasing timestamp array of length nt."""
    if times is None:
        if isinstance(dt, (bool, np.bool_)):
            raise ValueError(f"dt must be a positive finite number, got {dt!r}")
        dt_f = float(dt)
        if not (np.isfinite(dt_f) and dt_f > 0.0):
            raise ValueError(f"dt must be positive finite, got {dt!r}")
        return np.arange(nt, dtype=np.float64) * dt_f

    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.shape[0] != nt:
        raise ValueError(f"times must have 1D length {nt}, got shape {t_arr.shape}")
    if nt > 0 and not np.all(np.isfinite(t_arr)):
        raise ValueError("times must contain finite values")
    if nt >= 2 and not np.all(np.diff(t_arr) > 0.0):
        raise ValueError("times must be strictly increasing")
    return t_arr.copy()


def _finite_runs(mask):
    """Yield (start, end) slices for maximal True runs in a 1D boolean mask."""
    n = int(mask.size)
    if n == 0:
        return
    padded = np.empty(n + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = mask
    padded[-1] = False
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    for s, e in zip(starts, ends):
        yield int(s), int(e)


def _contiguous_valid_runs(valid_mask, frames=None):
    """Yield (start, end) runs where mask is True and frame indices are consecutive."""
    for s, e in _finite_runs(valid_mask):
        if frames is None:
            yield s, e
        else:
            cur_s = s
            for idx in range(s + 1, e):
                if int(frames[idx]) - int(frames[idx - 1]) != 1:
                    yield cur_s, idx
                    cur_s = idx
            yield cur_s, e


def _unwrap_pi_periodic(alpha_raw, valid_mask, frames=None):
    """Unwrap pi-periodic nematic orientation in contiguous valid runs."""
    out = np.full(alpha_raw.shape, np.nan, dtype=np.float64)
    for s, e in _contiguous_valid_runs(valid_mask, frames=frames):
        out[s:e] = 0.5 * np.unwrap(2.0 * alpha_raw[s:e])
    return out


def _gradient_contiguous(vals, times_arr, frames=None):
    """Differentiate a 1D trajectory wrt times_arr across contiguous finite runs."""
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(vals)
    for s, e in _contiguous_valid_runs(finite, frames=frames):
        if e - s >= 2:
            out[s:e] = np.gradient(vals[s:e], times_arr[s:e])
    return out


def imt_stack_2d(
    stack,
    *,
    threshold=0.5,
    is_labels=False,
    spacing=(1.0, 1.0, 1.0),
    boundary=0.0,
    method="interpolated",
    analyze="white",
    connect="white",
    max_s=12,
    xy_order=False,
    compute="imt",
    center="reference_centroid",
    smooth=None,
    smooth_sigma=0.7,
    autolabel=False,
    connectivity=1,
    return_format="arrays",
    n_jobs=1,
):
    """Compute per-slice 2D IMTs across an anisotropic ``(Z, Y, X)`` 3D stack.

    Useful for anisotropic 3D microscopy stacks where coarse z-spacing makes
    3D surface meshing unreliable.

    Parameters
    ----------
    stack : (Z, H, W) or (Z, W, H) array_like
        3D image or label volume indexed by z-slice along axis 0.
    threshold : float, optional
        Scalar threshold forwarded to :func:`imt_image` when ``is_labels=False``.
    is_labels : bool, optional
        If False (default), evaluate each slice with :func:`imt_image`. If True,
        evaluate each slice with :func:`imt_label_image`.
    spacing : float, (2,) tuple, or (3,) tuple, optional
        Voxel spacing ``(sz, sy, sx)`` (or ``(sz, sx, sy)`` if ``xy_order=True``).
        A 2-tuple uses ``sz = 1.0``.
    boundary, method, analyze, connect, max_s, xy_order, compute, center
        Forwarded to :func:`imt_image` / :func:`imt_label_image`.
    smooth, smooth_sigma, autolabel, connectivity
        Forwarded to :func:`imt_label_image` when ``is_labels=True``.
    return_format : {'arrays', 'dict', 'table'}, optional
        Output format: ``'arrays'`` (default, flat 1D columnar dictionary),
        ``'table'`` (1D structured NumPy array), or ``'dict'``.
    n_jobs : int, optional
        Worker threads across slices (default 1; ``-1`` uses all cores).

    Returns
    -------
    dict or np.ndarray
        Per-slice or per-(slice, label) 2D IMT profiles indexed with ``'z_index'``
        and ``'z'``.
    """
    max_s = _validate_max_s(max_s)
    wanted, _ = _parse_compute_2d(compute)
    return_format = _parse_return_format(return_format)
    eff_jobs = _parse_n_jobs(n_jobs)
    sz, sp2 = _parse_stack_spacing(spacing, xy_order)

    arr = np.asarray(stack)
    if arr.ndim != 3:
        raise ValueError(f"stack must be 3D (Z, H, W), got shape {arr.shape}")
    nz = int(arr.shape[0])

    if not is_labels:
        if isinstance(threshold, (bool, np.bool_)) or not np.isscalar(threshold):
            raise ValueError("threshold must be a scalar float for imt_stack_2d")
        thr = float(threshold)
        if not np.isfinite(thr):
            raise ValueError(f"threshold must be finite, got {threshold!r}")

        def _eval_slice_img(z):
            return imt_image(
                arr[z],
                threshold=thr,
                spacing=sp2,
                boundary=boundary,
                method=method,
                analyze=analyze,
                connect=connect,
                max_s=max_s,
                xy_order=xy_order,
                compute=compute,
                center=center,
            )

        if eff_jobs > 1 and nz > 1:
            with ThreadPoolExecutor(max_workers=min(eff_jobs, nz)) as ex:
                items = list(ex.map(_eval_slice_img, range(nz)))
        else:
            items = [_eval_slice_img(z) for z in range(nz)]

        z_idx = np.arange(nz, dtype=np.int64)
        z_phys = z_idx.astype(np.float64) * sz
        stacked = _stack_2d_results(items, nz, max_s, wanted, count_dtype=np.int64)
        if return_format == "dict":
            return {"z_index": z_idx, "z": z_phys, **stacked}
        flat = _stacked_to_flat_columns(z_idx, stacked, max_s)
        cols = {"z_index": z_idx, "z": z_phys}
        for k, v in flat.items():
            if k != "label":
                cols[k] = v
        return cols if return_format == "arrays" else _flat_columns_to_table(cols)

    # is_labels=True path
    def _eval_slice_lbl(z):
        res_z = imt_label_image(
            arr[z],
            spacing=sp2,
            boundary=boundary,
            method=method,
            connect=connect,
            max_s=max_s,
            xy_order=xy_order,
            autolabel=autolabel,
            connectivity=connectivity,
            compute=compute,
            center=center,
            smooth=smooth,
            smooth_sigma=smooth_sigma,
            return_format="dict" if return_format == "dict" else "arrays",
            n_jobs=1,
        )
        return res_z

    if eff_jobs > 1 and nz > 1:
        with ThreadPoolExecutor(max_workers=min(eff_jobs, nz)) as ex:
            slice_res = list(ex.map(_eval_slice_lbl, range(nz)))
    else:
        slice_res = [_eval_slice_lbl(z) for z in range(nz)]

    if return_format == "dict":
        return {z: slice_res[z] for z in range(nz)}

    if nz == 0:
        empty_stacked = _stack_2d_results([], 0, max_s, wanted, count_dtype=np.int64)
        flat0 = _stacked_to_flat_columns(np.empty(0, dtype=np.int64), empty_stacked, max_s)
        cols = {
            "z_index": np.empty(0, dtype=np.int64),
            "z": np.empty(0, dtype=np.float64),
            **flat0,
        }
        return cols if return_format == "arrays" else _flat_columns_to_table(cols)

    non_empty_chunks = []
    z_idx_chunks = []
    z_chunks = []
    for z, c_z in enumerate(slice_res):
        n_z = int(c_z["label"].size)
        if n_z > 0:
            non_empty_chunks.append(c_z)
            z_idx_chunks.append(np.full(n_z, z, dtype=np.int64))
            z_chunks.append(np.full(n_z, float(z) * sz, dtype=np.float64))

    if not non_empty_chunks:
        ref_cols = slice_res[0]
        cols = {
            "z_index": np.empty(0, dtype=np.int64),
            "z": np.empty(0, dtype=np.float64),
            **{k: v.copy() for k, v in ref_cols.items()},
        }
        return cols if return_format == "arrays" else _flat_columns_to_table(cols)

    cols = {
        "z_index": np.concatenate(z_idx_chunks),
        "z": np.concatenate(z_chunks),
    }
    for k in slice_res[0]:
        cols[k] = np.concatenate([ch[k] for ch in non_empty_chunks])
    return cols if return_format == "arrays" else _flat_columns_to_table(cols)


def imt_timeseries(
    movie,
    *,
    threshold=0.5,
    is_labels=False,
    dt=1.0,
    times=None,
    spacing=(1.0, 1.0),
    boundary=0.0,
    method="interpolated",
    analyze="white",
    connect="white",
    max_s=12,
    xy_order=False,
    compute="imt",
    center="reference_centroid",
    smooth=None,
    smooth_sigma=0.7,
    autolabel=False,
    connectivity=1,
    min_q2=1e-6,
    return_format="arrays",
    n_jobs=1,
):
    """Compute time-resolved 2D IMTs, unwrapped orientation, and temporal rates.

    Processes a ``(T, H, W)`` live-cell movie (continuous fluorescence / binary
    mask or tracked multi-label ID movie), computing ``pi``-periodic unwrapped
    nematic orientation :math:`\\alpha_2(t) = \\frac{1}{2}\\arg(-\\psi_2(t))` and
    time derivatives ``d_alpha_2_dt``, ``d_q_dt``, ``d_area_dt``,
    ``d_perimeter_dt``, and ``d_w102_beta_dt`` via :func:`numpy.gradient`.

    Parameters
    ----------
    movie : (T, H, W) or (T, W, H) array_like
        3D time-lapse stack indexed by frame along axis 0.
    threshold : float, optional
        Scalar contour threshold when ``is_labels=False``. Default ``0.5``.
    is_labels : bool, optional
        If False (default), evaluate framewise with :func:`imt_image`. If True,
        track each unique non-zero integer label across frames.
    dt : float, optional
        Uniform frame interval when ``times`` is omitted (default ``1.0``).
    times : (T,) array_like or None, optional
        Optional strictly increasing frame timestamps (overrides ``dt``).
    spacing, boundary, method, analyze, connect, max_s, xy_order, compute, center
        Forwarded to :func:`imt_image` / :func:`imt_label_image`.
    smooth, smooth_sigma, autolabel, connectivity
        Forwarded to :func:`imt_label_image` when ``is_labels=True``.
    min_q2 : float, optional
        Minimum :math:`q_2` anisotropy threshold for defining ``alpha_2(t)``;
        nearly circular frames below ``min_q2`` receive ``NaN`` (default ``1e-6``).
    return_format : {'arrays', 'dict', 'table'}, optional
        Output container: ``'arrays'`` (default), ``'table'``, or ``'dict'``.
    n_jobs : int, optional
        Worker threads across frames (default 1; ``-1`` uses all cores).

    Returns
    -------
    dict or np.ndarray
        Time-series IMT trajectories and temporal derivatives.
    """
    max_s = _validate_max_s(max_s)
    wanted_req, _ = _parse_compute_2d(compute)
    return_format = _parse_return_format(return_format)
    eff_jobs = _parse_n_jobs(n_jobs)
    _parse_spacing(spacing, xy_order)

    if isinstance(min_q2, (bool, np.bool_)) or not np.isfinite(float(min_q2)) or float(min_q2) < 0.0:
        raise ValueError(f"min_q2 must be finite and >= 0, got {min_q2!r}")
    min_q2_f = float(min_q2)

    arr = np.asarray(movie)
    if arr.ndim != 3:
        raise ValueError(f"movie must be 3D (T, H, W), got shape {arr.shape}")
    nt = int(arr.shape[0])
    t_arr = _parse_times(nt, dt, times)

    # Ensure core IMT keys are evaluated so orientation & shape derivatives work cleanly
    eval_compute = list(wanted_req | {"area", "perimeter", "w102_beta", "isoper", "psi", "q"})
    allowed_keys = {entry[0] for entry in _output_schema_for_wanted(wanted_req, max_s)}

    def _compute_kinematics(t_vals, area_v, perim_v, beta_v, psi2_v, q_mat, frames=None):
        k_len = t_vals.size
        if max_s >= 2 and k_len > 0:
            q2_v = q_mat[:, 2]
            valid_a = (
                np.isfinite(psi2_v.real)
                & np.isfinite(psi2_v.imag)
                & np.isfinite(q2_v)
                & (q2_v > 0.0)
                & (q2_v >= min_q2_f)
            )
            alpha_raw = np.where(valid_a, 0.5 * np.angle(-psi2_v), np.nan)
            alpha_unw = _unwrap_pi_periodic(alpha_raw, valid_a, frames=frames)
            d_alpha_dt = _gradient_contiguous(alpha_unw, t_vals, frames=frames)
        else:
            alpha_raw = np.full(k_len, np.nan, dtype=np.float64)
            alpha_unw = np.full(k_len, np.nan, dtype=np.float64)
            d_alpha_dt = np.full(k_len, np.nan, dtype=np.float64)

        d_area_dt = _gradient_contiguous(area_v, t_vals, frames=frames)
        d_perim_dt = _gradient_contiguous(perim_v, t_vals, frames=frames)
        d_beta_dt = _gradient_contiguous(beta_v, t_vals, frames=frames)
        d_q_dt = np.full((k_len, max_s + 1), np.nan, dtype=np.float64)
        for s in range(max_s + 1):
            d_q_dt[:, s] = _gradient_contiguous(q_mat[:, s], t_vals, frames=frames)

        return {
            "alpha_2": alpha_raw,
            "alpha_2_unwrapped": alpha_unw,
            "d_alpha_2_dt": d_alpha_dt,
            "d_area_dt": d_area_dt,
            "d_perimeter_dt": d_perim_dt,
            "d_w102_beta_dt": d_beta_dt,
            "d_q_dt": d_q_dt,
        }

    if not is_labels:
        if isinstance(threshold, (bool, np.bool_)) or not np.isscalar(threshold):
            raise ValueError("threshold must be a scalar float for imt_timeseries")
        thr = float(threshold)
        if not np.isfinite(thr):
            raise ValueError(f"threshold must be finite, got {threshold!r}")

        def _eval_frame_img(t_i):
            return imt_image(
                arr[t_i],
                threshold=thr,
                spacing=spacing,
                boundary=boundary,
                method=method,
                analyze=analyze,
                connect=connect,
                max_s=max_s,
                xy_order=xy_order,
                compute=eval_compute,
                center=center,
            )

        if eff_jobs > 1 and nt > 1:
            with ThreadPoolExecutor(max_workers=min(eff_jobs, nt)) as ex:
                items = list(ex.map(_eval_frame_img, range(nt)))
        else:
            items = [_eval_frame_img(t_i) for t_i in range(nt)]

        wanted_eval, _ = _parse_compute_2d(eval_compute)
        stacked = _stack_2d_results(items, nt, max_s, wanted_eval, count_dtype=np.int64)
        # Prune keys outside user's requested compute schema (preserving derived eigensystems)
        psi2_v = stacked["psi"][:, 2] if (nt > 0 and max_s >= 2) else np.empty(nt, dtype=np.complex128)
        kin = _compute_kinematics(
            t_arr,
            stacked["area"],
            stacked["perimeter"],
            stacked["w102_beta"],
            psi2_v,
            stacked["q"],
        )
        frames = np.arange(nt, dtype=np.int64)

        filtered_stacked = {k: v for k, v in stacked.items() if k in allowed_keys}
        if return_format == "dict":
            return {"frame": frames, "time": t_arr, **filtered_stacked, **kin}

        flat = _stacked_to_flat_columns(frames, filtered_stacked, max_s)
        cols = {"frame": frames, "time": t_arr}
        for k, v in flat.items():
            if k != "label":
                cols[k] = v
        for k in (
            "alpha_2",
            "alpha_2_unwrapped",
            "d_alpha_2_dt",
            "d_area_dt",
            "d_perimeter_dt",
            "d_w102_beta_dt",
        ):
            cols[k] = np.ascontiguousarray(kin[k], dtype=np.float64)
        for s in range(max_s + 1):
            cols[f"d_q_{s}_dt"] = np.ascontiguousarray(kin["d_q_dt"][:, s], dtype=np.float64)
        return cols if return_format == "arrays" else _flat_columns_to_table(cols)

    # is_labels=True tracked label movie
    wanted_eval, _ = _parse_compute_2d(eval_compute)

    if return_format == "dict":
        def _eval_frame_lbl_dict(t_i):
            return imt_label_image(
                arr[t_i],
                spacing=spacing,
                boundary=boundary,
                method=method,
                connect=connect,
                max_s=max_s,
                xy_order=xy_order,
                autolabel=autolabel,
                connectivity=connectivity,
                compute=eval_compute,
                center=center,
                smooth=smooth,
                smooth_sigma=smooth_sigma,
                return_format="dict",
                n_jobs=1,
            )

        if eff_jobs > 1 and nt > 1:
            with ThreadPoolExecutor(max_workers=min(eff_jobs, nt)) as ex:
                frame_dicts = list(ex.map(_eval_frame_lbl_dict, range(nt)))
        else:
            frame_dicts = [_eval_frame_lbl_dict(t_i) for t_i in range(nt)]

        if nt == 0:
            return {}

        grouped = {}
        for t_i, d_t in enumerate(frame_dicts):
            t_val = float(t_arr[t_i])
            for lab_k, item in d_t.items():
                bucket = grouped.setdefault(int(lab_k), ([], [], []))
                bucket[0].append(t_i)
                bucket[1].append(t_val)
                bucket[2].append(item)

        if not grouped:
            return {}

        out_dict = {}
        for lab in sorted(grouped):
            f_list, t_list, item_list = grouped[lab]
            frames_lab = np.asarray(f_list, dtype=np.int64)
            times_lab = np.asarray(t_list, dtype=np.float64)
            stacked_lab = _stack_2d_results(
                item_list, len(item_list), max_s, wanted_eval, count_dtype=np.int64
            )
            psi2_lab = (
                stacked_lab["psi"][:, 2]
                if (frames_lab.size > 0 and max_s >= 2)
                else np.empty(frames_lab.size, dtype=np.complex128)
            )
            kin = _compute_kinematics(
                times_lab,
                stacked_lab["area"],
                stacked_lab["perimeter"],
                stacked_lab["w102_beta"],
                psi2_lab,
                stacked_lab["q"],
                frames=frames_lab,
            )
            filtered_lab = {k: v for k, v in stacked_lab.items() if k in allowed_keys}
            out_dict[lab] = {"frame": frames_lab, "time": times_lab, **filtered_lab, **kin}
        return out_dict

    def _eval_frame_lbl(t_i):
        return imt_label_image(
            arr[t_i],
            spacing=spacing,
            boundary=boundary,
            method=method,
            connect=connect,
            max_s=max_s,
            xy_order=xy_order,
            autolabel=autolabel,
            connectivity=connectivity,
            compute=eval_compute,
            center=center,
            smooth=smooth,
            smooth_sigma=smooth_sigma,
            return_format="arrays",
            n_jobs=1,
        )

    if eff_jobs > 1 and nt > 1:
        with ThreadPoolExecutor(max_workers=min(eff_jobs, nt)) as ex:
            frame_res = list(ex.map(_eval_frame_lbl, range(nt)))
    else:
        frame_res = [_eval_frame_lbl(t_i) for t_i in range(nt)]

    # Build reference flat schema respecting user's wanted_req + kinematics
    empty_req = _stacked_to_flat_columns(
        np.empty(0, dtype=np.int64),
        _stack_2d_results([], 0, max_s, wanted_req, count_dtype=np.int64),
        max_s,
    )
    req_col_names = [k for k in empty_req if k != "label"]

    non_empty = [t_i for t_i, r in enumerate(frame_res) if r["label"].size > 0]
    if nt == 0 or not non_empty:
        cols = {
            "label": np.empty(0, dtype=np.int64),
            "frame": np.empty(0, dtype=np.int64),
            "time": np.empty(0, dtype=np.float64),
            **{k: empty_req[k] for k in req_col_names},
            "alpha_2": np.empty(0, dtype=np.float64),
            "alpha_2_unwrapped": np.empty(0, dtype=np.float64),
            "d_alpha_2_dt": np.empty(0, dtype=np.float64),
            "d_area_dt": np.empty(0, dtype=np.float64),
            "d_perimeter_dt": np.empty(0, dtype=np.float64),
            "d_w102_beta_dt": np.empty(0, dtype=np.float64),
        }
        for s in range(max_s + 1):
            cols[f"d_q_{s}_dt"] = np.empty(0, dtype=np.float64)
        return cols if return_format == "arrays" else _flat_columns_to_table(cols)

    frame_chunks = []
    time_chunks = []
    val_chunks = []
    for t_i in non_empty:
        r_t = frame_res[t_i]
        m_t = int(r_t["label"].size)
        frame_chunks.append(np.full(m_t, t_i, dtype=np.int64))
        time_chunks.append(np.full(m_t, t_arr[t_i], dtype=np.float64))
        val_chunks.append(r_t)

    cat_frame = np.concatenate(frame_chunks)
    cat_time = np.concatenate(time_chunks)
    cat_cols = {k: np.concatenate([ch[k] for ch in val_chunks]) for k in frame_res[0]}
    cat_label = cat_cols["label"]

    # Sort stably by (label, frame)
    order = np.lexsort((cat_frame, cat_label))
    sorted_label = cat_label[order]
    sorted_frame = cat_frame[order]
    sorted_time = cat_time[order]
    sorted_cols = {k: v[order] for k, v in cat_cols.items() if k != "label"}

    n_rows = int(sorted_label.size)
    alpha_raw = np.full(n_rows, np.nan, dtype=np.float64)
    alpha_unw = np.full(n_rows, np.nan, dtype=np.float64)
    d_alpha_dt = np.full(n_rows, np.nan, dtype=np.float64)
    d_area_dt = np.full(n_rows, np.nan, dtype=np.float64)
    d_perim_dt = np.full(n_rows, np.nan, dtype=np.float64)
    d_beta_dt = np.full(n_rows, np.nan, dtype=np.float64)
    d_q_dt = np.full((n_rows, max_s + 1), np.nan, dtype=np.float64)

    _, group_starts, group_counts = np.unique(sorted_label, return_index=True, return_counts=True)
    for start, count in zip(group_starts, group_counts):
        sl = slice(int(start), int(start + count))
        t_sub = sorted_time[sl]
        if max_s >= 2:
            psi2_sub = sorted_cols["psi_2_re"][sl] + 1j * sorted_cols["psi_2_im"][sl]
        else:
            psi2_sub = np.empty(int(count), dtype=np.complex128)
        q_sub = np.column_stack([sorted_cols[f"q_{s}"][sl] for s in range(max_s + 1)])
        kin = _compute_kinematics(
            t_sub,
            sorted_cols["area"][sl],
            sorted_cols["perimeter"][sl],
            sorted_cols["w102_beta"][sl],
            psi2_sub,
            q_sub,
            frames=sorted_frame[sl],
        )
        alpha_raw[sl] = kin["alpha_2"]
        alpha_unw[sl] = kin["alpha_2_unwrapped"]
        d_alpha_dt[sl] = kin["d_alpha_2_dt"]
        d_area_dt[sl] = kin["d_area_dt"]
        d_perim_dt[sl] = kin["d_perimeter_dt"]
        d_beta_dt[sl] = kin["d_w102_beta_dt"]
        d_q_dt[sl] = kin["d_q_dt"]

    label_dtype = (
        np.uint64
        if sorted_label.dtype == np.uint64 and int(sorted_label.max()) >= (1 << 63)
        else np.int64
    )
    cols = {
        "label": np.ascontiguousarray(sorted_label, dtype=label_dtype),
        "frame": np.ascontiguousarray(sorted_frame, dtype=np.int64),
        "time": np.ascontiguousarray(sorted_time, dtype=np.float64),
        **{k: np.ascontiguousarray(sorted_cols[k]) for k in req_col_names},
        "alpha_2": alpha_raw,
        "alpha_2_unwrapped": alpha_unw,
        "d_alpha_2_dt": d_alpha_dt,
        "d_area_dt": d_area_dt,
        "d_perimeter_dt": d_perim_dt,
        "d_w102_beta_dt": d_beta_dt,
    }
    for s in range(max_s + 1):
        cols[f"d_q_{s}_dt"] = np.ascontiguousarray(d_q_dt[:, s], dtype=np.float64)
    return cols if return_format == "arrays" else _flat_columns_to_table(cols)


__all__ = [
    "imt_stack_2d",
    "imt_timeseries",
]
