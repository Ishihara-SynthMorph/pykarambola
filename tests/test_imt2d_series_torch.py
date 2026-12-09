"""Tests for Wave 3B: 2.5D slice stacks, live-cell time-series kinematics,
and the strictly optional differentiable PyTorch backend.
"""

import builtins
import sys

import numpy as np
import pytest

import pykarambola as pk
from pykarambola import imt2d_torch
from pykarambola.imt2d import imt_stack_2d, imt_timeseries


def _ellipse_mask(shape, center_rc, rx, ry, angle=0.0):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    dx = xx - center_rc[1]
    dy = yy - center_rc[0]
    c = np.cos(angle)
    s = np.sin(angle)
    xr = c * dx + s * dy
    yr = -s * dx + c * dy
    return (xr / rx) ** 2 + (yr / ry) ** 2 <= 1.0


def _soft_ellipse(shape, center_rc, rx, ry, angle=0.0, width=1.2):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    dx = xx - center_rc[1]
    dy = yy - center_rc[0]
    c = np.cos(angle)
    s = np.sin(angle)
    xr = c * dx + s * dy
    yr = -s * dx + c * dy
    norm_r = np.hypot(xr / rx, yr / ry)
    signed = (1.0 - norm_r) * np.sqrt(rx * ry)
    return 1.0 / (1.0 + np.exp(-signed / width))


class _FakeTensor:
    """Minimal NumPy-backed PyTorch Tensor stand-in for testing imt2d_torch logic."""

    def __init__(self, data, dtype=None):
        arr = data._arr if isinstance(data, _FakeTensor) else np.asarray(data)
        if dtype is not None:
            arr = arr.astype(dtype)
        self._arr = np.asarray(arr)

    @property
    def ndim(self):
        return self._arr.ndim

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    @property
    def device(self):
        return "cpu"

    def is_floating_point(self):
        return np.issubdtype(self._arr.dtype, np.floating)

    def to(self, dtype=None, device=None):
        return _FakeTensor(self._arr.astype(dtype) if dtype is not None else self._arr)

    def detach(self):
        return _FakeTensor(self._arr.copy())

    def transpose(self, dim0, dim1):
        return _FakeTensor(np.swapaxes(self._arr, dim0, dim1))

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self._arr, axis=dim))

    def sum(self, dim=None):
        return _FakeTensor(np.sum(self._arr, axis=dim))

    def mean(self, dim=None):
        return _FakeTensor(np.mean(self._arr, axis=dim))

    def numpy(self):
        return self._arr

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item])

    def _raw(self, other):
        return other._arr if isinstance(other, _FakeTensor) else other

    def __add__(self, other):
        return _FakeTensor(self._arr + self._raw(other))

    def __radd__(self, other):
        return _FakeTensor(self._raw(other) + self._arr)

    def __sub__(self, other):
        return _FakeTensor(self._arr - self._raw(other))

    def __rsub__(self, other):
        return _FakeTensor(self._raw(other) - self._arr)

    def __mul__(self, other):
        return _FakeTensor(self._arr * self._raw(other))

    def __rmul__(self, other):
        return _FakeTensor(self._raw(other) * self._arr)

    def __truediv__(self, other):
        return _FakeTensor(self._arr / self._raw(other))

    def __rtruediv__(self, other):
        return _FakeTensor(self._raw(other) / self._arr)

    def __neg__(self):
        return _FakeTensor(-self._arr)

    def __ge__(self, other):
        return _FakeTensor(self._arr >= self._raw(other))


class _FakeTorchMod:
    float64 = np.float64

    @staticmethod
    def as_tensor(x, dtype=None, device=None):
        return _FakeTensor(x, dtype=dtype)

    @staticmethod
    def roll(x, shifts, dims):
        return _FakeTensor(np.roll(x._arr, shifts, axis=dims))

    @staticmethod
    def ones_like(x):
        return _FakeTensor(np.ones_like(x._arr))

    @staticmethod
    def zeros_like(x):
        return _FakeTensor(np.zeros_like(x._arr))

    @staticmethod
    def where(cond, a, b):
        c = cond._arr if isinstance(cond, _FakeTensor) else cond
        aa = a._arr if isinstance(a, _FakeTensor) else a
        bb = b._arr if isinstance(b, _FakeTensor) else b
        return _FakeTensor(np.where(c, aa, bb))

    @staticmethod
    def sqrt(x):
        return _FakeTensor(np.sqrt(x._arr))

    @staticmethod
    def stack(seq, dim=0):
        return _FakeTensor(np.stack([t._arr for t in seq], axis=dim))

    @staticmethod
    def clamp(x, min=None, max=None):
        return _FakeTensor(np.clip(x._arr, a_min=min, a_max=max))

    @staticmethod
    def sigmoid(x):
        return _FakeTensor(1.0 / (1.0 + np.exp(-x._arr)))

    @staticmethod
    def arange(n, device=None, dtype=None):
        return _FakeTensor(np.arange(n, dtype=dtype or np.float64))


class _FakeF:
    @staticmethod
    def pad(x, pad, mode="constant", value=0.0):
        # Match torch 2D spatial pad order (left, right, top, bottom) on last 2 dims
        l, r, t, b = pad
        pad_width = [(0, 0)] * (x.ndim - 2) + [(t, b), (l, r)]
        return _FakeTensor(np.pad(x._arr, pad_width, mode=mode, constant_values=value))


class TestImtStack2D:
    def test_ellipsoid_z_stack_cross_sections_and_spacing(self):
        nz, ny, nx = 21, 72, 80
        sz, sy, sx = 2.0, 1.0, 1.0
        zc = (nz - 1) / 2.0
        a, b, c = 20.0, 10.0, 9.0
        zz = (np.arange(nz) - zc)[:, None, None]
        yy = (np.arange(ny) - 36.0)[None, :, None]
        xx = (np.arange(nx) - 40.0)[None, None, :]
        # Soft signed radial distance so cross-sections match continuum analytically
        val = 1.0 - np.hypot(np.hypot(xx / a, yy / b), zz / c)
        stack = 0.5 + 4.0 * val

        res_arr = imt_stack_2d(
            stack, threshold=0.5, spacing=(sz, sy, sx), max_s=6, return_format="arrays"
        )
        res_tab = imt_stack_2d(
            stack, threshold=0.5, spacing=(sz, sy, sx), max_s=6, return_format="table"
        )
        res_dict = imt_stack_2d(
            stack, threshold=0.5, spacing=(sz, sy, sx), max_s=6, return_format="dict", n_jobs=2
        )

        assert res_arr["z_index"].tolist() == list(range(nz))
        assert np.allclose(res_arr["z"], np.arange(nz) * sz)
        assert set(res_tab.dtype.names) == set(res_arr.keys())
        assert np.allclose(res_tab["area"], res_arr["area"])
        assert np.allclose(res_dict["area"], res_arr["area"])

        # Interior slices z in 3..18: cross-section area = pi * a * b * (1 - (z_rel/c)^2)
        for z in range(3, 18):
            z_rel = z - zc
            exp_area = np.pi * a * b * (1.0 - (z_rel / c) ** 2)
            assert res_arr["area"][z] == pytest.approx(exp_area, rel=0.025)
            assert 0.35 < res_arr["w102_beta"][z] < 0.70
        # End caps outside c=9 vanish cleanly
        assert res_arr["area"][0] == 0.0
        assert res_arr["area"][-1] == 0.0

    def test_labeled_z_stack_sparse_disappearing_and_empty_schema(self):
        stack = np.zeros((5, 32, 32), dtype=np.int32)
        stack[1, 6:16, 6:18] = 3
        stack[2, 6:16, 6:18] = 3
        stack[2, 18:28, 18:28] = 7
        # slices 0, 3, 4 are all background

        arr = imt_stack_2d(stack, is_labels=True, spacing=(2.5, 1.0, 1.0), return_format="arrays")
        par = imt_stack_2d(stack, is_labels=True, spacing=(2.5, 1.0, 1.0), return_format="arrays", n_jobs=2)
        tab = imt_stack_2d(stack, is_labels=True, spacing=(2.5, 1.0, 1.0), return_format="table")
        dic = imt_stack_2d(stack, is_labels=True, spacing=(2.5, 1.0, 1.0), return_format="dict")

        assert arr["z_index"].tolist() == [1, 2, 2]
        assert np.allclose(arr["z"], [2.5, 5.0, 5.0])
        assert arr["label"].tolist() == [3, 3, 7]
        for k in arr:
            assert np.allclose(par[k], arr[k], equal_nan=True)
            assert np.allclose(tab[k], arr[k], equal_nan=True)
        assert dic[0] == {} and dic[3] == {} and dic[4] == {}
        assert list(dic[2].keys()) == [3, 7]

        # Empty Z=0 stack and all-zero stack preserve identical schemas
        empty0 = np.zeros((0, 16, 16), dtype=np.int32)
        empty_bg = np.zeros((3, 16, 16), dtype=np.int32)
        for z_empty in (empty0, empty_bg):
            ea = imt_stack_2d(z_empty, is_labels=True, return_format="arrays")
            et = imt_stack_2d(z_empty, is_labels=True, return_format="table")
            assert ea.keys() == arr.keys()
            assert all(v.shape == (0,) for v in ea.values())
            assert et.dtype == tab.dtype and et.shape == (0,)


class TestImtTimeseries:
    def test_rotating_ellipse_pi_unwrap_and_pulsating_ellipse_derivatives(self):
        # 1) Rotating ellipse across > 1.2 * pi (crosses +/- pi/2 branch cut cleanly)
        nt = 25
        dt = 0.2
        omega = 0.85  # rad / unit time
        times = np.arange(nt) * dt
        movie_rot = np.stack(
            [_soft_ellipse((72, 72), (36.0, 36.0), rx=20.0, ry=9.0, angle=omega * t) for t in times],
            axis=0,
        )
        res_rot = imt_timeseries(movie_rot, threshold=0.5, dt=dt, max_s=6, return_format="arrays")
        assert np.allclose(res_rot["time"], times)

        # Unwrapped alpha_2 must be strictly monotonic without pi-jumps!
        alpha_unw = res_rot["alpha_2_unwrapped"]
        assert np.all(np.diff(alpha_unw) > 0.0)
        assert np.allclose(res_rot["d_alpha_2_dt"][2:-2], omega, atol=0.05)
        # Constant shape rotated rigidly -> d_q_2_dt and d_w102_beta_dt stay near 0
        assert np.all(np.abs(res_rot["d_q_2_dt"][2:-2]) < 0.02)
        assert np.all(np.abs(res_rot["d_w102_beta_dt"][2:-2]) < 0.02)

        # 2) Pulsating ellipse with non-uniform timestamps
        t_nonunif = np.array([0.0, 0.15, 0.35, 0.65, 1.0, 1.4, 1.9, 2.5], dtype=np.float64)
        movie_pulse = np.stack(
            [
                _soft_ellipse((76, 76), (38.0, 38.0), rx=14.0 + 4.0 * np.sin(t), ry=11.0 - 2.0 * np.sin(t))
                for t in t_nonunif
            ],
            axis=0,
        )
        res_p = imt_timeseries(movie_pulse, threshold=0.5, times=t_nonunif, max_s=6, return_format="dict")
        assert np.allclose(res_p["d_area_dt"], np.gradient(res_p["area"], t_nonunif))
        assert np.allclose(res_p["d_w102_beta_dt"], np.gradient(res_p["w102_beta"], t_nonunif))
        assert np.allclose(res_p["d_q_dt"][:, 2], np.gradient(res_p["q"][:, 2], t_nonunif))
        assert res_p["d_area_dt"][0] > 0.0

    def test_isotropic_disk_nan_orientation_and_tracked_labels(self):
        # Circular disk q_2 < min_q2 -> alpha_2 and d_alpha_2_dt cleanly NaN
        disk_movie = np.stack(
            [_ellipse_mask((48, 48), (24.0, 24.0), rx=14.0, ry=14.0).astype(np.float64)] * 5,
            axis=0,
        )
        res_iso = imt_timeseries(disk_movie, min_q2=0.1, dt=0.5, return_format="arrays")
        assert np.all(np.isnan(res_iso["alpha_2"]))
        assert np.all(np.isnan(res_iso["d_alpha_2_dt"]))

        # Tracked multi-label movie: obj 1 rotates +omega, obj 2 disappears at frame 3
        nt = 7
        dt = 0.25
        lbl_movie = np.zeros((nt, 96, 96), dtype=np.int32)
        for t_i in range(nt):
            theta = 0.35 * t_i
            m1 = _ellipse_mask((96, 96), (26.0, 48.0), rx=16.0, ry=6.5, angle=theta)
            lbl_movie[t_i, m1] = 1
            if t_i != 3 and t_i < 6:
                m2 = _ellipse_mask((96, 96), (68.0, 48.0), rx=14.0, ry=6.0, angle=-0.3 * t_i)
                lbl_movie[t_i, m2] = 2

        t_arr = imt_timeseries(lbl_movie, is_labels=True, dt=dt, smooth="gaussian", return_format="arrays")
        t_tab = imt_timeseries(lbl_movie, is_labels=True, dt=dt, smooth="gaussian", return_format="table")
        t_dic = imt_timeseries(lbl_movie, is_labels=True, dt=dt, smooth="gaussian", return_format="dict")

        assert set(t_tab.dtype.names) == set(t_arr.keys())
        assert sorted(t_dic.keys()) == [1, 2]
        assert np.all(t_dic[1]["d_alpha_2_dt"] > 0.0)
        assert np.all(t_dic[2]["d_alpha_2_dt"] < 0.0)
        m1_mask = t_arr["label"] == 1
        assert np.allclose(t_arr["alpha_2_unwrapped"][m1_mask], t_dic[1]["alpha_2_unwrapped"])

        # Empty T=0 movie matches schema
        empty_t = np.zeros((0, 32, 32), dtype=np.int32)
        ea = imt_timeseries(empty_t, is_labels=True, return_format="arrays")
        et = imt_timeseries(empty_t, is_labels=True, return_format="table")
        assert ea.keys() == t_arr.keys()
        assert all(v.shape == (0,) for v in ea.values())
        assert et.dtype == t_tab.dtype and et.shape == (0,)


class TestImt2dTorch:
    def test_lazy_import_safety_and_missing_torch_error(self, monkeypatch):
        # Importing pykarambola and pykarambola.imt2d_torch must not pull in torch
        had_torch = "torch" in sys.modules
        assert hasattr(imt2d_torch, "imt_image_torch")
        if not had_torch:
            assert "torch" not in sys.modules

        real_import = builtins.__import__

        def _deny_torch(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "torch" or name.startswith("torch."):
                raise ImportError("No module named 'torch'")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _deny_torch)
        with pytest.raises(ImportError, match="PyTorch"):
            imt2d_torch.imt_polygon_torch([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        with pytest.raises(ImportError, match="PyTorch"):
            imt2d_torch.imt_image_torch(np.zeros((8, 8)))
        with pytest.raises(ImportError, match="PyTorch"):
            imt2d_torch.imt_shape_loss_torch(np.zeros((8, 8)), np.zeros((8, 8)))

    def test_polygon_image_and_loss_math_via_tensor_shim(self, monkeypatch):
        monkeypatch.setattr(imt2d_torch, "_require_torch", lambda: (_FakeTorchMod, _FakeF))

        # 1) Polygon exact match (CCW, CW, integer array, and batched (2, N, 2))
        pts_ccw = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 1.5], [1.0, 2.2]], dtype=np.float64)
        pts_cw = pts_ccw[::-1].copy()
        ref = pk.imt_polygon(pts_ccw, max_s=6, compute="all")
        out_ccw = imt2d_torch.imt_polygon_torch(pts_ccw, max_s=6)
        out_cw = imt2d_torch.imt_polygon_torch(pts_cw, max_s=6)

        assert float(out_ccw["area"].numpy()) == pytest.approx(ref["area"], rel=1e-10)
        assert float(out_ccw["perimeter"].numpy()) == pytest.approx(ref["perimeter"], rel=1e-10)
        assert float(out_ccw["isoper"].numpy()) == pytest.approx(ref["isoper"], rel=1e-10)
        assert float(out_ccw["w102_beta"].numpy()) == pytest.approx(ref["w102_beta"], rel=1e-10)
        assert float(out_ccw["w020_beta"].numpy()) == pytest.approx(ref["w020_beta"], rel=1e-10)
        assert np.allclose(out_ccw["q"].numpy(), ref["q"], atol=1e-10)
        assert np.allclose(out_ccw["psi_re"].numpy(), ref["psi"].real, atol=1e-10)
        assert np.allclose(out_ccw["psi_im"].numpy(), ref["psi"].imag, atol=1e-10)
        assert np.allclose(out_ccw["w020"].numpy(), ref["w020"], atol=1e-10)

        assert float(out_cw["area"].numpy()) == pytest.approx(ref["area"], rel=1e-10)
        assert np.allclose(out_cw["q"].numpy(), ref["q"], atol=1e-10)

        # Integer vertex promotion + batching
        int_sq = np.array([[[0, 0], [3, 0], [3, 1], [0, 1]], [[0, 0], [2, 0], [2, 2], [0, 2]]])
        out_batched = imt2d_torch.imt_polygon_torch(int_sq, max_s=4)
        assert np.allclose(out_batched["area"].numpy(), [3.0, 4.0], atol=1e-10)
        assert np.allclose(out_batched["w102_beta"].numpy(), [1.0 / 3.0, 1.0], atol=1e-10)

        # 2) Image soft coarea IMTs: smooth disk vs elongated ellipse + 3D/4D batches
        disk = _soft_ellipse((64, 64), (32.0, 32.0), rx=16.0, ry=16.0, width=1.2)
        ell = _soft_ellipse((64, 64), (32.0, 32.0), rx=20.0, ry=8.0, width=1.2)

        res_d = imt2d_torch.imt_image_torch(disk, temperature=None, max_s=6)
        res_e = imt2d_torch.imt_image_torch(ell, temperature=None, max_s=6)
        assert float(res_d["area"].numpy()) == pytest.approx(np.pi * 16.0 ** 2, rel=0.05)
        assert float(res_d["perimeter"].numpy()) == pytest.approx(2.0 * np.pi * 16.0, rel=0.05)
        assert float(res_d["isoper"].numpy()) > 0.96
        assert float(res_d["w102_beta"].numpy()) > 0.97
        assert float(res_e["w102_beta"].numpy()) < 0.65
        assert float(res_e["w020_beta"].numpy()) < 0.30

        # Batch (B, C, H, W) + sigmoid temperature path + xy_order=True
        batch4 = np.stack([disk, ell], axis=0)[:, None, :, :]
        logits4 = np.log(np.clip(batch4, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(batch4, 1e-4, 1.0 - 1e-4)))
        res4 = imt2d_torch.imt_image_torch(logits4, threshold=0.0, temperature=1.0, max_s=4)
        assert res4["area"].shape == (2, 1)
        assert res4["psi_re"].shape == (2, 1, 5)
        assert np.allclose(res4["area"].numpy()[:, 0], [res_d["area"].numpy(), res_e["area"].numpy()], rtol=1e-3)

        # 3) Shape loss checks (0 for identical, > 0 for distinct, dict target supported)
        loss_zero = imt2d_torch.imt_shape_loss_torch(disk, disk, temperature=None)
        loss_pos = imt2d_torch.imt_shape_loss_torch(ell, disk, temperature=None)
        loss_dict = imt2d_torch.imt_shape_loss_torch(
            ell, {"isoper": 1.0, "w102_beta": 1.0}, weights={"w020_beta": 0.0, "q": 0.0}, temperature=None
        )
        assert float(loss_zero.numpy()) == pytest.approx(0.0, abs=1e-12)
        assert float(loss_pos.numpy()) > 0.1
        assert float(loss_dict.numpy()) > 0.05

    def test_real_torch_autograd_and_gradcheck(self):
        torch = pytest.importorskip("torch")

        # Asymmetric quadrilateral ensures q_3 > 0 (avoids exact parallelogram psi_3=0 cusp)
        pts_asym = np.array([[0.1, 0.2], [3.2, -0.1], [3.8, 1.7], [0.4, 2.4]], dtype=np.float64)
        ref = pk.imt_polygon(pts_asym, max_s=6, compute="all")
        verts = torch.tensor(pts_asym, dtype=torch.float64, requires_grad=True)
        poly_out = imt2d_torch.imt_polygon_torch(verts, max_s=6)
        for k in ("area", "perimeter", "isoper", "w102_beta", "w020_beta"):
            assert float(poly_out[k].detach().numpy()) == pytest.approx(ref[k], rel=1e-10, abs=1e-10)
        assert np.allclose(poly_out["q"].detach().numpy(), ref["q"], atol=1e-10)
        assert torch.autograd.gradcheck(
            lambda v: (
                imt2d_torch.imt_polygon_torch(v, max_s=4)["w102_beta"]
                + imt2d_torch.imt_polygon_torch(v, max_s=4)["w020_beta"]
                + imt2d_torch.imt_polygon_torch(v, max_s=4)["q"][..., 3]
            ),
            (verts,),
            eps=1e-6,
            atol=1e-5,
        )

        # Image gradcheck on 10x10 grid with flat exact zero border pixels
        yy, xx = np.ogrid[:10, :10]
        base = np.exp(-((yy - 4.7) ** 2 / 6.0 + (xx - 4.3) ** 2 / 3.0))
        base[0, :] = 0.0
        base[-1, :] = 0.0
        base[:, 0] = 0.0
        base[:, -1] = 0.0

        for temp, img_eps in ((0.25, 1e-6), (None, 1e-4)):
            field = torch.tensor(base, dtype=torch.float64, requires_grad=True)
            assert torch.autograd.gradcheck(
                lambda f: (
                    imt2d_torch.imt_image_torch(
                        f, threshold=0.4, max_s=4, temperature=temp, eps=img_eps
                    )["w102_beta"]
                    + imt2d_torch.imt_image_torch(
                        f, threshold=0.4, max_s=4, temperature=temp, eps=img_eps
                    )["w020_beta"]
                    + imt2d_torch.imt_image_torch(
                        f, threshold=0.4, max_s=4, temperature=temp, eps=img_eps
                    )["isoper"]
                ),
                (field,),
                eps=1e-7,
                atol=1e-4,
                rtol=1e-3,
            )

        # Shape loss backward flow (both tensor target and precomputed dict target)
        target = torch.tensor(
            _soft_ellipse((16, 16), (8.0, 8.0), rx=5.0, ry=3.0, width=1.0),
            dtype=torch.float64,
        )
        pred = (0.2 * torch.ones((16, 16), dtype=torch.float64)).requires_grad_(True)
        loss = imt2d_torch.imt_shape_loss_torch(pred, target, max_s=4, temperature=0.25)
        loss.backward()
        assert torch.all(torch.isfinite(pred.grad))
        assert float(pred.grad.abs().sum()) > 0.0

        pred_dict = (0.3 * target + 0.1).clone().detach().requires_grad_(True)
        loss_dict = imt2d_torch.imt_shape_loss_torch(
            pred_dict, {"w102_beta": 0.9, "isoper": 0.95}, max_s=4, temperature=0.25
        )
        loss_dict.backward()
        assert torch.all(torch.isfinite(pred_dict.grad))
        assert float(pred_dict.grad.abs().sum()) > 0.0
