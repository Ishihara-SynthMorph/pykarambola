"""
Tests for the high-level minkowski_tensors() API.
Uses a box mesh (a=2, b=3, c=4) built as numpy arrays (no file I/O).
"""

import math
import numpy as np
import pytest

from pykarambola.api import (
    minkowski_tensors, minkowski_tensors_from_label_image,
    minkowski_tensors_from_scalar_field,
    combine_label_meshes, _label_mesh_components,
)


def _box_mesh(a, b, c):
    """Build a triangulated axis-aligned box centered at the origin.

    Returns (verts, faces) numpy arrays. The box spans
    [-a/2, a/2] x [-b/2, b/2] x [-c/2, c/2].
    Each face of the box is split into 2 triangles (12 triangles total).
    Normals point outward.
    """
    ha, hb, hc = a / 2.0, b / 2.0, c / 2.0
    verts = np.array([
        [-ha, -hb, -hc],  # 0
        [ ha, -hb, -hc],  # 1
        [ ha,  hb, -hc],  # 2
        [-ha,  hb, -hc],  # 3
        [-ha, -hb,  hc],  # 4
        [ ha, -hb,  hc],  # 5
        [ ha,  hb,  hc],  # 6
        [-ha,  hb,  hc],  # 7
    ], dtype=np.float64)

    # Each face: 2 triangles, winding for outward normals
    faces = np.array([
        # -z face (normal -z): 0,3,2 and 0,2,1
        [0, 3, 2], [0, 2, 1],
        # +z face (normal +z): 4,5,6 and 4,6,7
        [4, 5, 6], [4, 6, 7],
        # -y face (normal -y): 0,1,5 and 0,5,4
        [0, 1, 5], [0, 5, 4],
        # +y face (normal +y): 2,3,7 and 2,7,6
        [2, 3, 7], [2, 7, 6],
        # -x face (normal -x): 0,4,7 and 0,7,3
        [0, 4, 7], [0, 7, 3],
        # +x face (normal +x): 1,2,6 and 1,6,5
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int64)

    return verts, faces


class TestStandardBox:
    """Test standard functionals on centered box a=2, b=3, c=4."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.a, self.b, self.c = 2.0, 3.0, 4.0
        self.verts, self.faces = _box_mesh(self.a, self.b, self.c)
        self.result = minkowski_tensors(self.verts, self.faces)

    def test_w000_volume(self):
        expected = self.a * self.b * self.c  # 24
        assert self.result['w000'] == pytest.approx(expected, rel=1e-4)

    def test_w100_area(self):
        expected = 2.0 / 3.0 * (self.a * self.b + self.a * self.c + self.b * self.c)
        assert self.result['w100'] == pytest.approx(expected, rel=1e-4)

    def test_w200_mean_curvature(self):
        expected = math.pi / 3.0 * (self.a + self.b + self.c)
        assert self.result['w200'] == pytest.approx(expected, rel=1e-4)

    def test_w300_euler(self):
        expected = 4.0 * math.pi / 3.0
        assert self.result['w300'] == pytest.approx(expected, rel=1e-4)

    def test_vectors_zero(self):
        for name in ['w010', 'w110', 'w210', 'w310']:
            np.testing.assert_allclose(self.result[name], [0, 0, 0], atol=1e-3,
                                       err_msg=f"{name} should be zero for centered box")

    def test_w020_eigenvalues(self):
        a, b, c = self.a, self.b, self.c
        expected = sorted([a**3 * b * c / 12, b**3 * a * c / 12, c**3 * a * b / 12])
        actual = self.result['w020_eigvals']
        np.testing.assert_allclose(actual, expected, rtol=1e-4)

    def test_w120_eigenvalues(self):
        a, b, c = self.a, self.b, self.c
        expected = sorted([
            1.0/6 * (1.0/3 * a**3 * (b + c) + a**2 * b * c),
            1.0/6 * (1.0/3 * b**3 * (a + c) + b**2 * a * c),
            1.0/6 * (1.0/3 * c**3 * (a + b) + c**2 * a * b),
        ])
        actual = self.result['w120_eigvals']
        np.testing.assert_allclose(actual, expected, rtol=1e-4)

    def test_w220_eigenvalues(self):
        a, b, c = self.a, self.b, self.c
        pi = math.pi
        expected = sorted([
            pi / 36 * (a**3 + 3 * a**2 * (b + c)),
            pi / 36 * (b**3 + 3 * b**2 * (a + c)),
            pi / 36 * (c**3 + 3 * c**2 * (a + b)),
        ])
        actual = self.result['w220_eigvals']
        np.testing.assert_allclose(actual, expected, rtol=1e-4)

    def test_w320_eigenvalues(self):
        a, b, c = self.a, self.b, self.c
        pi = math.pi
        expected = sorted([pi / 3 * a**2, pi / 3 * b**2, pi / 3 * c**2])
        actual = self.result['w320_eigvals']
        np.testing.assert_allclose(actual, expected, rtol=1e-4)

    def test_w102_eigenvalues(self):
        a, b, c = self.a, self.b, self.c
        expected = sorted([2.0/3 * a * b, 2.0/3 * a * c, 2.0/3 * b * c])
        actual = self.result['w102_eigvals']
        np.testing.assert_allclose(actual, expected, rtol=1e-4)

    def test_w202_eigenvalues(self):
        a, b, c = self.a, self.b, self.c
        pi = math.pi
        expected = sorted([pi / 6 * (a + b), pi / 6 * (a + c), pi / 6 * (b + c)])
        actual = self.result['w202_eigvals']
        np.testing.assert_allclose(actual, expected, rtol=1e-4)

    def test_eigvals_ascending_magnitude(self):
        """#59: eigenvalues are returned in ascending |λ| order."""
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            evs = np.abs(self.result[f'{name}_eigvals'])
            assert list(evs) == sorted(evs), \
                f"{name}_eigvals not in ascending magnitude order"

    def test_eigvecs_shape(self):
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            assert self.result[f'{name}_eigvecs'].shape == (3, 3)

    def test_standard_keys(self):
        expected_keys = {
            'w000', 'w100', 'w200', 'w300',
            'w010', 'w110', 'w210', 'w310',
            'w020', 'w120', 'w220', 'w320', 'w102', 'w202',
        }
        # Plus eigvals/eigvecs for each rank-2
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            expected_keys.add(f'{name}_eigvals')
            expected_keys.add(f'{name}_eigvecs')
        assert set(self.result.keys()) == expected_keys


class TestCenterOptions:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.a, self.b, self.c = 2.0, 3.0, 4.0
        self.verts, self.faces = _box_mesh(self.a, self.b, self.c)

    def test_reference_centroid_runs(self):
        result = minkowski_tensors(self.verts, self.faces, center='reference_centroid')
        assert 'w000' in result

    def test_centroid_mesh_no_labels_centers_vectors(self):
        """centroid_mesh shifts a box to its center of mass; vectors should be near zero."""
        shift = np.array([5.0, 3.0, 2.0])
        shifted_verts = self.verts + shift
        result = minkowski_tensors(shifted_verts, self.faces, center='centroid_mesh')
        for name in ['w010', 'w110', 'w210', 'w310']:
            np.testing.assert_allclose(result[name], [0, 0, 0], atol=1e-3,
                                       err_msg=f"{name} should be near zero after centroid_mesh shift")

    def test_centroid_mesh_with_labels_per_label(self):
        """centroid_mesh + per_label: returns per-label nested dict with all quantities."""
        shift = np.array([5.0, 3.0, 2.0])
        shifted_verts = self.verts + shift
        labels = np.array([0] * 6 + [1] * 6, dtype=np.int64)
        result = minkowski_tensors(shifted_verts, self.faces, labels=labels,
                                   center='centroid_mesh', center_per_label=True)
        assert isinstance(result, dict)
        assert 0 in result and 1 in result
        for lab in [0, 1]:
            assert 'w000' in result[lab]
            assert 'w020' in result[lab]

    def test_centroid_mesh_with_labels_global(self):
        """centroid_mesh + global: a single whole-mesh COM is applied to all labels."""
        shift = np.array([5.0, 3.0, 2.0])
        shifted_verts = self.verts + shift
        labels = np.array([0] * 6 + [1] * 6, dtype=np.int64)
        result = minkowski_tensors(shifted_verts, self.faces, labels=labels,
                                   center='centroid_mesh', center_per_label=False)
        assert isinstance(result, dict)
        assert 0 in result and 1 in result
        assert 'w000' in result[0] and 'w000' in result[1]

    def test_explicit_center_scalars(self):
        shift = np.array([1.0, 2.0, 3.0])
        shifted_verts = self.verts + shift
        result = minkowski_tensors(shifted_verts, self.faces, center=shift)
        # Scalars should match centered box
        expected_vol = self.a * self.b * self.c
        assert result['w000'] == pytest.approx(expected_vol, rel=1e-4)
        expected_area = 2.0 / 3.0 * (self.a * self.b + self.a * self.c + self.b * self.c)
        assert result['w100'] == pytest.approx(expected_area, rel=1e-4)

    def test_explicit_center_vectors_zero(self):
        shift = np.array([1.0, 2.0, 3.0])
        shifted_verts = self.verts + shift
        result = minkowski_tensors(shifted_verts, self.faces, center=shift)
        # Vectors should be zero for re-centered box
        for name in ['w010', 'w110', 'w210', 'w310']:
            np.testing.assert_allclose(result[name], [0, 0, 0], atol=1e-3)

    def test_center_wrong_shape_2d_raises(self):
        """#46: center with shape (2,) raises ValueError with helpful message."""
        with pytest.raises(ValueError, match="center must be a \\(3,\\) array"):
            minkowski_tensors(self.verts, self.faces, center=[1.0, 2.0])

    def test_center_wrong_shape_2d_array_raises(self):
        """#46: center with shape (1, 3) raises ValueError."""
        with pytest.raises(ValueError, match="center must be a \\(3,\\) array"):
            minkowski_tensors(self.verts, self.faces, center=[[1.0, 2.0, 3.0]])


class TestComputeOptions:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.verts, self.faces = _box_mesh(2.0, 3.0, 4.0)

    def test_compute_all_has_extras(self):
        result = minkowski_tensors(self.verts, self.faces, compute='all')
        assert 'w103' in result
        assert 'w104' in result
        assert 'msm_ql' in result
        assert 'msm_wl' in result
        assert result['w103'].shape == (3, 3, 3)
        assert result['w104'].shape == (6, 6)
        assert result['msm_ql'].shape[0] > 0
        assert result['msm_wl'].shape[0] > 0

    def test_compute_subset(self):
        result = minkowski_tensors(self.verts, self.faces, compute=['w000', 'w100'])
        assert set(result.keys()) == {'w000', 'w100'}

    def test_compute_unknown_name_raises(self):
        """#45: unknown name in compute list raises ValueError."""
        with pytest.raises(ValueError, match="Unknown compute names"):
            minkowski_tensors(self.verts, self.faces, compute=['w000', 'typo'])

    def test_compute_all_unknown_raises(self):
        """#45: entirely unrecognised list raises ValueError."""
        with pytest.raises(ValueError, match="Unknown compute names"):
            minkowski_tensors(self.verts, self.faces, compute=['bad_name'])

    def test_compute_single_tensor(self):
        result = minkowski_tensors(self.verts, self.faces, compute=['w102'])
        assert 'w102' in result
        assert 'w102_eigvals' in result
        assert 'w102_eigvecs' in result

    def test_msm_max_l_default_shape(self):
        """msm_max_l=8 (default) produces shape (9,) — one slot per ℓ."""
        result = minkowski_tensors(self.verts, self.faces, compute='all', msm_max_l=8)
        assert result['msm_ql'].shape == (9,)
        assert result['msm_wl'].shape == (9,)

    def test_msm_max_l_11_shape(self):
        """msm_max_l=11 produces shape (12,)."""
        result = minkowski_tensors(self.verts, self.faces, compute='all', msm_max_l=11)
        assert result['msm_ql'].shape == (12,)
        assert result['msm_wl'].shape == (12,)

    def test_msm_max_l_14_shape(self):
        """msm_max_l=14 produces shape (15,)."""
        result = minkowski_tensors(self.verts, self.faces, compute='all', msm_max_l=14)
        assert result['msm_ql'].shape == (15,)
        assert result['msm_wl'].shape == (15,)

    def test_msm_max_l_negative_raises(self):
        """msm_max_l < 0 raises ValueError."""
        with pytest.raises(ValueError, match="msm_max_l"):
            minkowski_tensors(self.verts, self.faces, compute='all', msm_max_l=-1)


class TestNumericSafety:
    """Zero-guard fixes: #42 get_ref_vec, #43 angle_sum==0, #49 toroidal w300=0."""

    def test_get_ref_vec_near_zero_scalar_warns_and_returns_zeros(self):
        """#42: get_ref_vec falls back to origin when scalar denominator is near zero."""
        import warnings
        from pykarambola.minkowski import get_ref_vec
        from pykarambola.results import MinkValResult

        w_scalar = {0: MinkValResult(result=0.0)}
        w_vector = {0: MinkValResult(result=np.array([1.0, 2.0, 3.0]))}

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = get_ref_vec(0, w_scalar, w_vector, denominator_name='w300')

        assert len(w) == 1
        assert issubclass(w[0].category, UserWarning)
        assert "near zero" in str(w[0].message).lower()
        assert "w300" in str(w[0].message)
        np.testing.assert_array_equal(result, [0.0, 0.0, 0.0])

    def test_get_ref_vec_nonzero_scalar_returns_correct_value(self):
        """#42: get_ref_vec works normally when the scalar is non-zero."""
        from pykarambola.minkowski import get_ref_vec
        from pykarambola.results import MinkValResult

        w_scalar = {0: MinkValResult(result=2.0)}
        w_vector = {0: MinkValResult(result=np.array([4.0, 6.0, 8.0]))}
        result = get_ref_vec(0, w_scalar, w_vector)
        np.testing.assert_array_almost_equal(result, [2.0, 3.0, 4.0])

    @pytest.mark.parametrize("fn_name", [
        "calculate_w300",
        "calculate_w310",
        "calculate_w320",
    ])
    def test_zero_angle_sum_no_nan_and_warns(self, fn_name):
        """#43: w300/w310/w320 handle a vertex with angle_sum<=0 without NaN/crash and emit a warning."""
        import warnings
        import pykarambola.minkowski as mink
        from pykarambola.triangulation import Triangulation

        fn = getattr(mink, fn_name)

        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        surf = Triangulation.from_arrays(verts, faces)
        surf._vertex_angle_sums[0] = 0.0  # simulate isolated/degenerate vertex

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = fn(surf)

        assert any(issubclass(warning.category, UserWarning) for warning in w)

        from pykarambola.tensor import SymmetricMatrix3
        for val in result.values():
            r = val.result
            arr = r.to_numpy() if isinstance(r, SymmetricMatrix3) else np.atleast_1d(r)
            assert np.all(np.isfinite(arr.astype(float)))

    def test_w320_centroid_zero_w300_warns_and_falls_back(self):
        """#49: w320 with center='centroid' and w300==0 (torus) falls back to origin."""
        import warnings
        from pykarambola.triangulation import Triangulation
        from pykarambola.minkowski import calculate_w320
        from pykarambola.results import MinkValResult

        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        surf = Triangulation.from_arrays(verts, faces)

        # Simulate w300==0 as occurs for a toroidal surface (Euler characteristic = 0)
        w300_zero = {0: MinkValResult(result=0.0)}
        w310_nonzero = {0: MinkValResult(result=np.array([1.0, 0.0, 0.0]))}

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = calculate_w320(surf, w300=w300_zero, w310=w310_nonzero)

        assert any(issubclass(warning.category, UserWarning) for warning in w)
        for i_idx, j_idx in [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]:
            assert np.isfinite(result[0].result[i_idx, j_idx])


class TestComputeEigensystems:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.verts, self.faces = _box_mesh(2.0, 3.0, 4.0)

    def test_false_omits_eigvals_and_eigvecs(self):
        result = minkowski_tensors(
            self.verts, self.faces, compute_eigensystems=False,
        )
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            assert f'{name}_eigvals' not in result
            assert f'{name}_eigvecs' not in result

    def test_false_retains_tensor_values(self):
        result = minkowski_tensors(
            self.verts, self.faces, compute_eigensystems=False,
        )
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            assert name in result
            assert result[name].shape == (3, 3)

    def test_false_works_with_scalar_only_compute(self):
        result = minkowski_tensors(
            self.verts, self.faces,
            compute=['w000', 'w100', 'w200', 'w300'],
            compute_eigensystems=False,
        )
        assert set(result.keys()) == {'w000', 'w100', 'w200', 'w300'}

    def test_true_default_includes_eigvals_and_eigvecs(self):
        result = minkowski_tensors(self.verts, self.faces)
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            assert f'{name}_eigvals' in result
            assert f'{name}_eigvecs' in result

    def test_single_rank2_tensor_omits_eigensystem(self):
        # Requesting a single rank-2 tensor with compute_eigensystems=False
        # should return the tensor matrix but suppress its eigvals/eigvecs.
        result = minkowski_tensors(
            self.verts, self.faces,
            compute=['w102'],
            compute_eigensystems=False,
        )
        assert 'w102' in result
        assert result['w102'].shape == (3, 3)
        assert 'w102_eigvals' not in result
        assert 'w102_eigvecs' not in result

    def test_beta_plain_key_raises_unknown(self):
        # Plain 'beta' is not a valid compute name; use 'w020_beta' etc. instead.
        with pytest.raises(ValueError, match="Unknown compute names"):
            minkowski_tensors(
                self.verts, self.faces,
                compute=['w020', 'beta'],
                compute_eigensystems=False,
            )

    def test_beta_suffix_with_false_raises_value_error(self):
        with pytest.raises(ValueError, match="compute_eigensystems=True"):
            minkowski_tensors(
                self.verts, self.faces,
                compute=['w020', 'w020_beta'],
                compute_eigensystems=False,
            )


class TestReturnTypeAsymmetry:
    """#48: flat dict vs nested dict depending on labels parameter."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.verts, self.faces = _box_mesh(2.0, 3.0, 4.0)

    def test_no_labels_returns_flat_dict(self):
        result = minkowski_tensors(self.verts, self.faces, labels=None)
        assert 'w000' in result

    def test_labels_provided_returns_nested_dict(self):
        labels = np.zeros(len(self.faces), dtype=int)
        result = minkowski_tensors(self.verts, self.faces, labels=labels)
        assert 0 in result
        assert 'w000' in result[0]
        # Flat key access does not work on the nested result
        assert 'w000' not in result

    def test_labels_single_value_still_nested(self):
        """Even one unique label → nested, not flat."""
        labels = np.ones(len(self.faces), dtype=int)
        result = minkowski_tensors(self.verts, self.faces, labels=labels)
        assert 1 in result
        assert isinstance(result[1], dict)


class TestMultiLabel:

    def test_labels_returns_per_label_dict(self):
        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        # Split faces into two groups
        labels = np.array([0]*6 + [1]*6, dtype=np.int64)
        result = minkowski_tensors(verts, faces, labels=labels)
        assert isinstance(result, dict)
        assert 0 in result
        assert 1 in result
        assert 'w000' in result[0]
        assert 'w000' in result[1]
        # Total volume should equal box volume
        total_vol = result[0]['w000'] + result[1]['w000']
        assert total_vol == pytest.approx(2.0 * 3.0 * 4.0, rel=1e-4)


def _voxel_box(shape, box_slices):
    """Create a 3D label image with a box region set to 1."""
    vol = np.zeros(shape, dtype=np.int32)
    vol[box_slices] = 1
    return vol


try:
    import skimage  # noqa: F401
    _has_skimage = True
except ImportError:
    _has_skimage = False


@pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
class TestLabelImage:
    """Tests for minkowski_tensors_from_label_image()."""

    def test_single_label_returns_dict_keyed_by_label(self):
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result = minkowski_tensors_from_label_image(vol)
        assert isinstance(result, dict)
        assert 1 in result
        assert 'w000' in result[1]

    def test_voxel_box_volume(self):
        # 10x10x10 voxel box at unit spacing → volume ~ 1000
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result = minkowski_tensors_from_label_image(vol)
        assert result[1]['w000'] == pytest.approx(1000.0, rel=0.05)

    def test_spacing_scales_volume(self):
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        r1 = minkowski_tensors_from_label_image(vol, spacing=(1, 1, 1))
        r2 = minkowski_tensors_from_label_image(vol, spacing=(2, 2, 2))
        # Volume scales by 2^3 = 8
        assert r2[1]['w000'] == pytest.approx(8.0 * r1[1]['w000'], rel=0.01)

    def test_spacing_scales_area(self):
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        r1 = minkowski_tensors_from_label_image(vol, spacing=(1, 1, 1))
        r2 = minkowski_tensors_from_label_image(vol, spacing=(2, 2, 2))
        # Area (w100) scales by 2^2 = 4
        assert r2[1]['w100'] == pytest.approx(4.0 * r1[1]['w100'], rel=0.01)

    def test_anisotropic_spacing_centroid(self):
        # With non-isotropic spacing, both centroid methods should still centre a
        # symmetric box (vectors near zero) and volume should reflect physical size.
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        spacing = (1.0, 2.0, 3.0)
        for method in ('centroid_mesh', 'centroid_voxel'):
            result = minkowski_tensors_from_label_image(vol, spacing=spacing,
                                                            center=method)
            for name in ['w010', 'w110', 'w210', 'w310']:
                np.testing.assert_allclose(
                    result[1][name], [0, 0, 0], atol=0.5,
                    err_msg=f"{name} should be near zero with {method} and anisotropic spacing",
                )
        # Volume should equal 10*10*10 * sz*sy*sx = 1000 * 6
        result = minkowski_tensors_from_label_image(vol, spacing=spacing)
        assert result[1]['w000'] == pytest.approx(6000.0, rel=0.05)

    def test_multi_label(self):
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[15:25, 15:25, 15:25] = 2
        result = minkowski_tensors_from_label_image(vol)
        assert 1 in result
        assert 2 in result
        # Label 1: 6^3=216, Label 2: 10^3=1000
        assert result[1]['w000'] == pytest.approx(216.0, rel=0.1)
        assert result[2]['w000'] == pytest.approx(1000.0, rel=0.05)

    def test_centroid_default_symmetric_vectors(self):
        # Symmetric box → vectors should be near zero with centroid centering
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result = minkowski_tensors_from_label_image(vol, center='centroid_mesh')
        for name in ['w010', 'w110', 'w210', 'w310']:
            np.testing.assert_allclose(
                result[1][name], [0, 0, 0], atol=0.5,
                err_msg=f"{name} should be near zero for centered symmetric box",
            )

    def test_ascent_gives_positive_signed_vol(self):
        # gradient_direction='ascent' should produce outward normals (positive signed vol)
        from skimage.measure import marching_cubes
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        mask = (vol == 1).astype(np.float64)
        verts, faces, _, _ = marching_cubes(
            mask, level=0.5, spacing=(1.0, 1.0, 1.0), gradient_direction='ascent',
        )
        v0 = verts[faces[:, 0]]
        cross = np.cross(verts[faces[:, 1]] - v0, verts[faces[:, 2]] - v0)
        signed_vol = np.sum(v0 * cross) / 6.0
        assert signed_vol > 0, f"Expected positive signed volume, got {signed_vol}"

    def test_centroid_mesh_offcenter_box_near_zero_vectors(self):
        # Off-center symmetric box: mesh-volume centroid should centre the functionals
        vol = _voxel_box((30, 30, 30), np.s_[10:20, 10:20, 10:20])
        result = minkowski_tensors_from_label_image(vol, center='centroid_mesh')
        for name in ['w010', 'w110', 'w210', 'w310']:
            np.testing.assert_allclose(
                result[1][name], [0, 0, 0], atol=0.5,
                err_msg=f"{name} should be near zero with centroid_mesh",
            )

    def test_centroid_voxel_offcenter_box_near_zero_vectors(self):
        # Off-center symmetric box: voxel centroid should also centre the functionals
        vol = _voxel_box((30, 30, 30), np.s_[10:20, 10:20, 10:20])
        result = minkowski_tensors_from_label_image(vol, center='centroid_voxel')
        for name in ['w010', 'w110', 'w210', 'w310']:
            np.testing.assert_allclose(
                result[1][name], [0, 0, 0], atol=0.5,
                err_msg=f"{name} should be near zero with centroid_voxel",
            )

    def test_center_none(self):
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result = minkowski_tensors_from_label_image(vol, center=None)
        assert 'w000' in result[1]
        # With origin as center, vectors should NOT be zero (box not at origin)
        w010_norm = np.linalg.norm(result[1]['w010'])
        assert w010_norm > 1.0

    def test_zero_labels_ignored(self):
        vol = np.zeros((10, 10, 10), dtype=np.int32)
        result = minkowski_tensors_from_label_image(vol)
        assert len(result) == 0

    def test_compute_eigensystems_false_threads_through(self):
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result = minkowski_tensors_from_label_image(
            vol, compute_eigensystems=False,
        )
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            assert f'{name}_eigvals' not in result[1]
            assert f'{name}_eigvecs' not in result[1]

    def test_float_label_image_warns(self):
        """#52: float32 label image triggers a UserWarning and still works."""
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15]).astype(np.float32)
        with pytest.warns(UserWarning, match="dtype"):
            result = minkowski_tensors_from_label_image(vol)
        assert 1 in result
        assert 'w000' in result[1]

    def test_integer_label_image_no_dtype_warning(self):
        """#52: integer label image produces no dtype warning."""
        import warnings
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])  # int32
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            minkowski_tensors_from_label_image(vol)
        dtype_warnings = [w for w in caught if "dtype" in str(w.message).lower()]
        assert len(dtype_warnings) == 0

    def test_reference_centroid_from_label_image(self):
        """center='reference_centroid' passes through to minkowski_tensors correctly.

        reference_centroid uses per-tensor Minkowski centroids for rank-2 tensors
        but does NOT shift vertices, so w010 etc. are NOT zeroed out.
        Verify the result matches calling minkowski_tensors directly with the same option.
        """
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result = minkowski_tensors_from_label_image(vol, center='reference_centroid')
        assert 1 in result
        assert 'w000' in result[1]
        assert 'w020' in result[1]
        # rank-2 tensors are computed with per-tensor centroids; scalars are unaffected
        assert result[1]['w000'] == pytest.approx(1000.0, rel=0.05)

    def test_center_per_label_false_centroid_voxel(self):
        """center_per_label=False + centroid_voxel: single shift applied to all labels."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[15:25, 15:25, 15:25] = 2
        result = minkowski_tensors_from_label_image(
            vol, center='centroid_voxel', center_per_label=False
        )
        assert 1 in result and 2 in result
        assert 'w000' in result[1] and 'w000' in result[2]

    def test_center_per_label_false_centroid_mesh(self):
        """center_per_label=False + centroid_mesh: single shift applied to all labels."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[15:25, 15:25, 15:25] = 2
        result = minkowski_tensors_from_label_image(
            vol, center='centroid_mesh', center_per_label=False
        )
        assert 1 in result and 2 in result
        assert 'w000' in result[1] and 'w000' in result[2]

    def test_return_count_single_blob(self):
        """return_count=True: single connected blob → n_objects=1."""
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result, n = minkowski_tensors_from_label_image(vol, return_count=True)
        assert n == 1
        assert 1 in result

    def test_return_count_two_disconnected_blobs_same_label(self):
        """return_count=True: two disconnected blobs under label 1 → n_objects=2."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:6, 2:6, 2:6] = 1    # blob A
        vol[22:26, 22:26, 22:26] = 1  # blob B, same label
        result, n = minkowski_tensors_from_label_image(vol, return_count=True)
        assert n == 2
        assert 1 in result  # still one result entry (labels are not split)

    def test_return_count_two_labels(self):
        """return_count=True: two labels each with one component → n_objects=2."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[15:25, 15:25, 15:25] = 2
        result, n = minkowski_tensors_from_label_image(vol, return_count=True)
        assert n == 2
        assert len(result) == 2

    def test_return_meshes_matches_direct_marching_cubes(self):
        """return_meshes=True yields the same mesh as a direct marching_cubes call."""
        from skimage.measure import marching_cubes
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result, meshes = minkowski_tensors_from_label_image(vol, return_meshes=True)
        assert set(meshes.keys()) == {1}
        verts, faces = meshes[1]
        mask = (vol == 1).astype(np.float64)
        expected_verts, expected_faces, _, _ = marching_cubes(
            mask, level=0.5, spacing=(1.0, 1.0, 1.0), gradient_direction='ascent',
        )
        assert verts.shape == expected_verts.shape
        assert faces.shape == expected_faces.shape
        # Coordinates, not just shape: the internal mesh is produced from a
        # padded+cropped image, so this also exercises crop_origin - _pad_offset
        # correctly restoring world-space coordinates (verts would be shifted
        # by `spacing` per axis if _pad_offset weren't subtracted).
        np.testing.assert_allclose(verts, expected_verts)
        assert 'w000' in result[1]

    def test_return_meshes_center_per_label_false_centroid_mesh(self):
        """return_meshes=True reuses the pre-cached global-centroid meshes."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[15:25, 15:25, 15:25] = 2
        result, meshes = minkowski_tensors_from_label_image(
            vol, center='centroid_mesh', center_per_label=False, return_meshes=True,
        )
        assert set(meshes.keys()) == {1, 2}
        for lab in (1, 2):
            verts, faces = meshes[lab]
            assert verts.shape[1] == 3
            assert faces.shape[1] == 3
            assert faces.max() < len(verts)

    def test_return_count_and_return_meshes_three_tuple(self):
        """return_count=True + return_meshes=True returns (results, n, meshes)."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[15:25, 15:25, 15:25] = 2
        result, n, meshes = minkowski_tensors_from_label_image(
            vol, return_count=True, return_meshes=True,
        )
        assert n == 2
        assert set(result.keys()) == {1, 2}
        assert set(meshes.keys()) == {1, 2}


class TestReturnCount:
    """#80: return_count for minkowski_tensors()."""

    def _two_box_mesh(self):
        """Two disconnected boxes: box A at origin, box B shifted far away."""
        vA, fA = _box_mesh(2.0, 2.0, 2.0)
        vB, fB = _box_mesh(2.0, 2.0, 2.0)
        vB = vB + np.array([20.0, 0.0, 0.0])
        fB_shifted = fB + len(vA)
        verts = np.vstack([vA, vB])
        faces = np.vstack([fA, fB_shifted])
        return verts, faces

    def test_single_box_count_one(self):
        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        result, n = minkowski_tensors(verts, faces, return_count=True)
        assert n == 1
        assert 'w000' in result

    def test_two_disconnected_boxes_count_two(self):
        verts, faces = self._two_box_mesh()
        result, n = minkowski_tensors(verts, faces, return_count=True)
        assert n == 2
        assert 'w000' in result

    def test_return_count_false_returns_plain_dict(self):
        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        result = minkowski_tensors(verts, faces, return_count=False)
        assert isinstance(result, dict)
        assert 'w000' in result

    def test_return_count_with_labels(self):
        """Two labels, each a disconnected half of the box → count=2."""
        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        labels = np.array([0] * 6 + [1] * 6, dtype=np.int64)
        result, n = minkowski_tensors(verts, faces, labels=labels, return_count=True)
        assert n == 2  # one component per label
        assert 0 in result and 1 in result

    def test_return_count_two_disconnected_boxes_labeled(self):
        """Two disconnected boxes under label 0 → count=2."""
        verts, faces = self._two_box_mesh()
        labels = np.zeros(len(faces), dtype=np.int64)
        result, n = minkowski_tensors(verts, faces, labels=labels, return_count=True)
        assert n == 2


class TestLabelMeshComponents:
    """Tests for _label_mesh_components()."""

    def test_single_component_all_same_label(self):
        """Single connected box → all faces get label 1."""
        _, faces = _box_mesh(1.0, 1.0, 1.0)
        labels = _label_mesh_components(faces)
        assert labels.shape == (len(faces),)
        assert set(labels.tolist()) == {1}

    def test_two_disconnected_boxes_two_labels(self):
        """Two disconnected boxes → exactly two distinct labels."""
        vA, fA = _box_mesh(1.0, 1.0, 1.0)
        vB, fB = _box_mesh(1.0, 1.0, 1.0)
        fB_shifted = fB + len(vA)
        faces = np.vstack([fA, fB_shifted])
        labels = _label_mesh_components(faces)
        assert len(set(labels.tolist())) == 2
        # Each box has 12 faces
        assert (labels[:12] == labels[0]).all()
        assert (labels[12:] == labels[12]).all()
        assert labels[0] != labels[12]

    def test_empty_faces_returns_empty(self):
        """Empty face array → empty label array."""
        faces = np.empty((0, 3), dtype=np.int64)
        labels = _label_mesh_components(faces)
        assert len(labels) == 0

    def test_unused_vertex_indices_return_contiguous_labels(self):
        """Orphan/gapped vertex indices still yield contiguous 1-based labels."""
        vA, fA = _box_mesh(1.0, 1.0, 1.0)
        _, fB = _box_mesh(1.0, 1.0, 1.0)
        # Leave vertex 0 unused and insert a gap of 5 unused indices between boxes
        fA_shifted = fA + 2
        fB_shifted = fB + len(vA) + 7
        faces = np.vstack([fA_shifted, fB_shifted])
        labels = _label_mesh_components(faces)
        assert sorted(set(labels.tolist())) == [1, 2]
        assert (labels[:12] == labels[0]).all()
        assert (labels[12:] == labels[12]).all()
        assert labels[0] != labels[12]


class TestAutoLabels:
    """Tests for labels='auto' in minkowski_tensors()."""

    def _two_box_mesh(self):
        vA, fA = _box_mesh(2.0, 2.0, 2.0)
        vB, fB = _box_mesh(2.0, 2.0, 2.0)
        vB = vB + np.array([20.0, 0.0, 0.0])
        fB_shifted = fB + len(vA)
        return np.vstack([vA, vB]), np.vstack([fA, fB_shifted])

    def test_single_box_auto_returns_nested_dict_one_key(self):
        """Single box with labels='auto' → nested dict with one key (1)."""
        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        result = minkowski_tensors(verts, faces, labels='auto')
        assert isinstance(result, dict)
        assert set(result.keys()) == {1}
        assert 'w000' in result[1]

    def test_two_disconnected_boxes_auto_returns_two_keys(self):
        """Two disconnected boxes → dict with keys 1 and 2."""
        verts, faces = self._two_box_mesh()
        result = minkowski_tensors(verts, faces, labels='auto')
        assert set(result.keys()) == {1, 2}
        assert 'w000' in result[1] and 'w000' in result[2]

    def test_auto_volume_matches_single_box(self):
        """Each auto-detected component's volume equals a single-box volume."""
        verts, faces = self._two_box_mesh()
        result = minkowski_tensors(verts, faces, labels='auto')
        single_result = minkowski_tensors(*_box_mesh(2.0, 2.0, 2.0))
        expected_vol = single_result['w000']
        assert result[1]['w000'] == pytest.approx(expected_vol, rel=1e-6)
        assert result[2]['w000'] == pytest.approx(expected_vol, rel=1e-6)

    def test_auto_matches_explicit_label_array(self):
        """labels='auto' gives same tensors as passing the explicit label array."""
        verts, faces = self._two_box_mesh()
        explicit_labels = _label_mesh_components(faces)
        result_auto = minkowski_tensors(verts, faces, labels='auto')
        result_explicit = minkowski_tensors(verts, faces, labels=explicit_labels)
        assert set(result_auto.keys()) == set(result_explicit.keys())
        for key in result_auto:
            np.testing.assert_allclose(
                result_auto[key]['w000'], result_explicit[key]['w000'], rtol=1e-12,
            )

    def test_auto_with_return_count(self):
        """labels='auto' + return_count=True: count equals number of components."""
        verts, faces = self._two_box_mesh()
        result, n = minkowski_tensors(verts, faces, labels='auto', return_count=True)
        assert n == 2
        assert set(result.keys()) == {1, 2}


@pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
class TestAutoLabelsFromLabelImage:
    """Tests for autolabel=True in minkowski_tensors_from_label_image()."""

    def test_single_blob_autolabel_one_key(self):
        """Single connected blob → result keyed by component index 1."""
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        result = minkowski_tensors_from_label_image(vol, autolabel=True)
        assert set(result.keys()) == {1}
        assert 'w000' in result[1]

    def test_two_disconnected_blobs_same_label_split(self):
        """Two disconnected blobs (same label value) → split into components 1 and 2."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:6, 2:6, 2:6] = 1
        vol[22:26, 22:26, 22:26] = 1
        result = minkowski_tensors_from_label_image(vol, autolabel=True)
        assert set(result.keys()) == {1, 2}

    def test_two_labels_treated_as_binary(self):
        """Two different label values → treated as binary, two components, keys 1 and 2."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[15:25, 15:25, 15:25] = 2
        result = minkowski_tensors_from_label_image(vol, autolabel=True)
        assert set(result.keys()) == {1, 2}

    def test_autolabel_vs_default_same_volume_single_blob(self):
        """autolabel=True and default give same volume for a single connected blob."""
        vol = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        r_default = minkowski_tensors_from_label_image(vol)
        r_auto = minkowski_tensors_from_label_image(vol, autolabel=True)
        assert r_auto[1]['w000'] == pytest.approx(r_default[1]['w000'], rel=1e-6)

    def test_autolabel_with_return_count(self):
        """autolabel=True + return_count=True returns correct object count."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:6, 2:6, 2:6] = 1
        vol[22:26, 22:26, 22:26] = 1
        result, n = minkowski_tensors_from_label_image(vol, autolabel=True, return_count=True)
        assert n == 2
        assert len(result) == 2

    def test_autolabel_small_blob_in_large_canvas_matches_tight_crop(self):
        """A small blob padded into a much larger canvas gives the same result
        as the same blob in a tightly-sized image (regression for #173)."""
        big = np.zeros((200, 200, 200), dtype=np.int32)
        big[100:110, 100:110, 100:110] = 1
        small = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        r_big = minkowski_tensors_from_label_image(big, autolabel=True)
        r_small = minkowski_tensors_from_label_image(small, autolabel=True)
        assert r_big[1]['w000'] == pytest.approx(r_small[1]['w000'], rel=1e-6)

    def test_autolabel_centroid_voxel_small_blob_in_large_canvas(self):
        """centroid_voxel center is correct for a blob cropped out of a large canvas."""
        big = np.zeros((200, 200, 200), dtype=np.int32)
        big[100:110, 100:110, 100:110] = 1
        small = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        r_big = minkowski_tensors_from_label_image(big, autolabel=True, center='centroid_voxel')
        r_small = minkowski_tensors_from_label_image(small, autolabel=True, center='centroid_voxel')
        assert r_big[1]['w000'] == pytest.approx(r_small[1]['w000'], rel=1e-6)

    def test_autolabel_with_return_meshes_splits_components(self):
        """autolabel=True + return_meshes=True: meshes are split per component,
        keyed the same as the results dict, with no shared vertex indices."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:6, 2:6, 2:6] = 1
        vol[22:26, 22:26, 22:26] = 1
        result, meshes = minkowski_tensors_from_label_image(
            vol, autolabel=True, return_meshes=True,
        )
        assert set(meshes.keys()) == set(result.keys()) == {1, 2}
        for lab in (1, 2):
            verts, faces = meshes[lab]
            assert faces.max() < len(verts)
            assert faces.min() >= 0

    def test_autolabel_with_return_count_and_return_meshes(self):
        """autolabel=True + return_count=True + return_meshes=True returns a 3-tuple."""
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:6, 2:6, 2:6] = 1
        vol[22:26, 22:26, 22:26] = 1
        result, n, meshes = minkowski_tensors_from_label_image(
            vol, autolabel=True, return_count=True, return_meshes=True,
        )
        assert n == 2
        assert set(result.keys()) == set(meshes.keys()) == {1, 2}

    def test_autolabel_position_dependent_tensor_matches_tight_crop(self):
        """w110/w210 (position-dependent, not shift-invariant) must agree between
        a blob cropped out of a large canvas and the same blob tightly sized,
        when both use an explicit non-centroid reference point (regression for
        #174 review: w000 alone can't detect a dropped crop_origin shift,
        since the crop coordinates would still integrate to the same volume)."""
        big = np.zeros((200, 200, 200), dtype=np.int32)
        big[100:110, 100:110, 100:110] = 1
        small = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        r_big = minkowski_tensors_from_label_image(big, autolabel=True, center=(100.0, 100.0, 100.0))
        r_small = minkowski_tensors_from_label_image(small, autolabel=True, center=(5.0, 5.0, 5.0))
        np.testing.assert_allclose(r_big[1]['w110'], r_small[1]['w110'], rtol=1e-6)
        np.testing.assert_allclose(r_big[1]['w210'], r_small[1]['w210'], rtol=1e-6)

    def test_autolabel_small_blob_non_unit_spacing_matches_tight_crop(self):
        """Crop-origin computation (crop_origin = [z0,y0,x0] * spacing) must
        hold under non-unit, anisotropic spacing; the default tests only use
        spacing=(1,1,1), which can't reveal a coefficient bug in that product."""
        big = np.zeros((200, 200, 200), dtype=np.int32)
        big[100:110, 100:110, 100:110] = 1
        small = _voxel_box((20, 20, 20), np.s_[5:15, 5:15, 5:15])
        spacing = (1.0, 1.0, 2.5)
        r_big = minkowski_tensors_from_label_image(big, autolabel=True, spacing=spacing,
                                                     center=(100.0, 100.0, 250.0))
        r_small = minkowski_tensors_from_label_image(small, autolabel=True, spacing=spacing,
                                                       center=(5.0, 5.0, 12.5))
        assert r_big[1]['w000'] == pytest.approx(r_small[1]['w000'], rel=1e-6)
        np.testing.assert_allclose(r_big[1]['w110'], r_small[1]['w110'], rtol=1e-6)


@pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
class TestCombineLabelMeshes:
    """Tests for combine_label_meshes()."""

    def _two_label_meshes(self):
        vol = np.zeros((30, 30, 30), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[15:25, 15:25, 15:25] = 2
        _, meshes = minkowski_tensors_from_label_image(vol, return_meshes=True)
        return meshes

    def test_combined_counts_equal_sum_of_inputs(self):
        meshes = self._two_label_meshes()
        verts, faces, values, vertex_labels = combine_label_meshes(meshes)
        expected_n_verts = sum(len(v) for v, f in meshes.values())
        expected_n_faces = sum(len(f) for v, f in meshes.values())
        assert len(verts) == expected_n_verts
        assert len(faces) == expected_n_faces
        assert len(values) == expected_n_verts
        assert len(vertex_labels) == expected_n_verts

    def test_faces_stay_in_range_after_offset(self):
        meshes = self._two_label_meshes()
        verts, faces, values, vertex_labels = combine_label_meshes(meshes)
        assert faces.min() >= 0
        assert faces.max() < len(verts)

    def test_color_by_none_uses_label_id(self):
        meshes = self._two_label_meshes()
        verts, faces, values, vertex_labels = combine_label_meshes(meshes, color_by=None)
        for lab in (1, 2):
            mask = vertex_labels == lab
            assert mask.any()
            np.testing.assert_allclose(values[mask], float(lab))

    def test_color_by_dict_broadcasts_scalar(self):
        meshes = self._two_label_meshes()
        color = {1: 0.5, 2: -3.0}
        verts, faces, values, vertex_labels = combine_label_meshes(meshes, color_by=color)
        for lab, val in color.items():
            mask = vertex_labels == lab
            np.testing.assert_allclose(values[mask], val)

    def test_vertex_labels_attribute_correct_source(self):
        meshes = self._two_label_meshes()
        verts, faces, values, vertex_labels = combine_label_meshes(meshes)
        assert set(np.unique(vertex_labels)) == {1, 2}

    def test_empty_input(self):
        verts, faces, values, vertex_labels = combine_label_meshes({})
        assert verts.shape == (0, 3)
        assert faces.shape == (0, 3)
        assert values.shape == (0,)
        assert vertex_labels.shape == (0,)

    def test_color_by_missing_label_raises_descriptive_error(self):
        meshes = self._two_label_meshes()
        with pytest.raises(KeyError, match='label 2'):
            combine_label_meshes(meshes, color_by={1: 0.5})


class TestDerivedScalars:
    """Tests for beta (#1), traces (#2), and dependency chain (#53)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.verts, self.faces = _box_mesh(2.0, 3.0, 4.0)

    def test_w020_beta_via_derived_dep(self):
        """#53: requesting w020_beta alone auto-promotes w020 into wanted."""
        result = minkowski_tensors(self.verts, self.faces, compute=['w020_beta'])
        assert 'w020_beta' in result
        assert 0.0 <= result['w020_beta'] <= 1.0

    def test_beta_range(self):
        """#1: beta in [0, 1] for all rank-2 tensors on the standard box."""
        result = minkowski_tensors(self.verts, self.faces, compute='all')
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            b = result[f'{name}_beta']
            assert 0.0 <= b <= 1.0, f"{name}_beta={b} out of range"

    def test_beta_requires_eigensystems_false_raises(self):
        """#1: requesting beta with compute_eigensystems=False raises ValueError."""
        with pytest.raises(ValueError, match="requires eigensystems"):
            minkowski_tensors(self.verts, self.faces,
                                  compute=['w020_beta'],
                                  compute_eigensystems=False)

    def test_beta_compute_all_eigensystems_false_raises_helpful_message(self):
        """#1: compute='all' with compute_eigensystems=False gives actionable message."""
        with pytest.raises(ValueError, match="pass a list of names"):
            minkowski_tensors(self.verts, self.faces,
                                  compute='all',
                                  compute_eigensystems=False)

    def test_w020_trace(self):
        """#2: w020_trace = Tr(w020) = np.trace of the 3x3 matrix."""
        result = minkowski_tensors(self.verts, self.faces,
                                       compute=['w020', 'w020_trace'])
        expected_trace = float(np.trace(result['w020']))
        assert result['w020_trace'] == pytest.approx(expected_trace, rel=1e-6)

    def test_w020_trace_ratio_via_derived_dep(self):
        """#53: requesting w020_trace_ratio with parents listed returns correct value."""
        result = minkowski_tensors(self.verts, self.faces,
                                       compute=['w020', 'w000', 'w020_trace_ratio'])
        assert 'w020_trace_ratio' in result
        expected = float(np.trace(result['w020'])) / result['w000']
        assert result['w020_trace_ratio'] == pytest.approx(expected, rel=1e-6)

    def test_w020_trace_ratio_auto_promotes(self):
        """#53: requesting w020_trace_ratio alone auto-promotes w020 and w000."""
        result = minkowski_tensors(self.verts, self.faces,
                                       compute=['w020_trace_ratio'])
        assert 'w020_trace_ratio' in result
        assert np.isfinite(result['w020_trace_ratio'])

    def test_compute_all_includes_derived_keys(self):
        """#53: compute='all' includes all beta, trace, trace_ratio keys."""
        result = minkowski_tensors(self.verts, self.faces, compute='all')
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            assert f'{name}_beta' in result
        for name in ['w020', 'w120', 'w220', 'w320', 'w102', 'w202']:
            assert f'{name}_trace' in result
        for name in ['w020', 'w120', 'w220', 'w320']:
            assert f'{name}_trace_ratio' in result


class TestPrerequisiteOptimization:
    """#47: w000/w010 must not be computed when only w020 is wanted (no centroid)."""

    def test_compute_w020_only_no_centroid(self):
        """compute=['w020'] in non-centroid mode must not produce w000/w010."""
        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        result = minkowski_tensors(verts, faces, compute=['w020'])
        assert 'w020' in result
        assert 'w000' not in result
        assert 'w010' not in result

    def test_compute_w020_reference_centroid_includes_prerequisites(self):
        """With center='reference_centroid', w020 is still computed correctly."""
        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        result = minkowski_tensors(verts, faces, compute=['w020'], center='reference_centroid')
        assert 'w020' in result


@pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
class TestScalarField:
    """#143: Tests for minkowski_tensors_from_scalar_field()."""

    @staticmethod
    def _sphere_sdf(shape=(24, 24, 24), center=(12.0, 12.0, 12.0), radius=6.0):
        zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
        r = np.sqrt(
            (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
        )
        return r - radius

    @staticmethod
    def _sphere_prob(shape=(24, 24, 24), center=(12.0, 12.0, 12.0), radius=6.0, scale=1.0):
        sdf = TestScalarField._sphere_sdf(shape=shape, center=center, radius=radius)
        return 1.0 / (1.0 + np.exp(sdf / scale))

    def test_top_level_export(self):
        import pykarambola as pk
        assert pk.minkowski_tensors_from_scalar_field is minkowski_tensors_from_scalar_field

    def test_smooth_probability_sphere_improves_over_binary_mask(self):
        """Smooth probability field yields more accurate surface area and curvature than binary mask."""
        r = 6.0
        prob = self._sphere_prob(shape=(24, 24, 24), center=(12.0, 12.0, 12.0), radius=r)
        binary_labels = (prob > 0.5).astype(np.int32)

        res_prob = minkowski_tensors_from_scalar_field(prob, level=0.5)
        res_bin = minkowski_tensors_from_label_image(binary_labels)[1]

        true_vol = (4.0 / 3.0) * math.pi * r ** 3
        true_area = 4.0 * math.pi * r ** 2
        true_imc = 4.0 * math.pi * r

        # Flat dict by default (autolabel=False)
        assert isinstance(res_prob, dict)
        assert 'w000' in res_prob
        assert res_prob['w000'] == pytest.approx(true_vol, rel=0.03)
        assert 3.0 * res_prob['w100'] == pytest.approx(true_area, rel=0.02)
        assert 3.0 * res_prob['w200'] == pytest.approx(true_imc, rel=0.02)
        assert 3.0 * res_prob['w300'] / (2.0 * math.pi) == pytest.approx(2.0, abs=1e-6)

        # Smooth probability field must beat stair-stepped binary mask on area and curvature
        err_area_prob = abs(3.0 * res_prob['w100'] - true_area)
        err_area_bin = abs(3.0 * res_bin['w100'] - true_area)
        assert err_area_prob < err_area_bin

        err_imc_prob = abs(3.0 * res_prob['w200'] - true_imc)
        err_imc_bin = abs(3.0 * res_bin['w200'] - true_imc)
        assert err_imc_prob < err_imc_bin

    def test_sdf_interior_below_exact_duality_with_negated_above(self):
        """interior='below' on sdf is an exact dual of interior='above' on -sdf."""
        sdf = self._sphere_sdf(shape=(24, 24, 24), center=(12.0, 12.0, 12.0), radius=6.0)
        res_below, mesh_below = minkowski_tensors_from_scalar_field(
            sdf, level=0.0, interior='below', return_meshes=True,
        )
        res_above, mesh_above = minkowski_tensors_from_scalar_field(
            -sdf, level=0.0, interior='above', return_meshes=True,
        )
        np.testing.assert_allclose(mesh_below[0], mesh_above[0])
        np.testing.assert_array_equal(mesh_below[1], mesh_above[1])
        for key in ('w000', 'w100', 'w200', 'w300'):
            assert res_below[key] == pytest.approx(res_above[key], rel=1e-12)
        assert res_below['w000'] > 0
        assert 3.0 * res_below['w300'] / (2.0 * math.pi) == pytest.approx(2.0, abs=1e-6)

    def test_clamped_sdf_below_works_symmetrically(self):
        """Clamped exterior (max == level) works for interior='below' as well as 'above'."""
        sdf = self._sphere_sdf(shape=(20, 20, 20), center=(10.0, 10.0, 10.0), radius=5.0)
        clamped_below = np.minimum(0.0, sdf)
        clamped_above = np.maximum(0.0, -sdf)
        r_below = minkowski_tensors_from_scalar_field(clamped_below, level=0.0, interior='below')
        r_above = minkowski_tensors_from_scalar_field(clamped_above, level=0.0, interior='above')
        assert r_below['w000'] == pytest.approx(r_above['w000'], rel=1e-12)
        assert r_below['w100'] == pytest.approx(r_above['w100'], rel=1e-12)

    def test_hollow_shell_winding_and_topology(self):
        """Hollow spherical shell yields positive net volume and chi=4 without warnings."""
        import warnings
        zz, yy, xx = np.mgrid[:24, :24, :24]
        r = np.sqrt((zz - 12.0) ** 2 + (yy - 12.0) ** 2 + (xx - 12.0) ** 2)
        shell_sdf = np.abs(r - 5.5) - 2.0  # < 0 for 3.5 < r < 7.5

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            res = minkowski_tensors_from_scalar_field(shell_sdf, level=0.0, interior='below')
        assert [x for x in w if issubclass(x.category, (UserWarning, RuntimeWarning))] == []

        expected_vol = (4.0 / 3.0) * math.pi * (7.5 ** 3 - 3.5 ** 3)
        assert res['w000'] == pytest.approx(expected_vol, rel=0.03)
        assert 3.0 * res['w300'] / (2.0 * math.pi) == pytest.approx(4.0, abs=1e-6)

    def test_spacing_scales_volume_and_world_coords(self):
        prob = self._sphere_prob(shape=(20, 20, 20), center=(10.0, 10.0, 10.0), radius=5.0)
        r1, (v1, _) = minkowski_tensors_from_scalar_field(
            prob, level=0.5, spacing=(1.0, 1.0, 1.0), return_meshes=True,
        )
        spacing = (2.0, 1.5, 0.5)
        r2, (v2, _) = minkowski_tensors_from_scalar_field(
            prob, level=0.5, spacing=spacing, return_meshes=True,
        )
        vol_factor = spacing[0] * spacing[1] * spacing[2]
        assert r2['w000'] == pytest.approx(r1['w000'] * vol_factor, rel=1e-6)
        np.testing.assert_allclose(v2, v1 * np.array(spacing))

    def test_boundary_touching_pad_true_vs_pad_false_probability(self):
        """pad=True closes boundary-touching probability object; pad=False warns and gives NaN w000."""
        import warnings
        # Hemisphere touching z=0 boundary
        prob = self._sphere_prob(shape=(16, 20, 20), center=(0.0, 10.0, 10.0), radius=6.0)

        with warnings.catch_warnings(record=True) as w_pad:
            warnings.simplefilter('always')
            res_closed = minkowski_tensors_from_scalar_field(prob, level=0.5, pad=True)
        assert [x for x in w_pad if issubclass(x.category, (UserWarning, RuntimeWarning))] == []
        assert np.isfinite(res_closed['w000']) and res_closed['w000'] > 0

        with pytest.warns(UserWarning, match='Open surface detected'):
            res_open = minkowski_tensors_from_scalar_field(prob, level=0.5, pad=False)
        assert math.isnan(res_open['w000'])
        assert np.isfinite(res_open['w100']) and res_open['w100'] > 0

    def test_boundary_touching_pad_true_sdf(self):
        """pad=True automatically pads on the positive exterior side for SDFs (interior='below')."""
        import warnings
        sdf = self._sphere_sdf(shape=(16, 20, 20), center=(0.0, 10.0, 10.0), radius=6.0)

        with warnings.catch_warnings(record=True) as w_pad:
            warnings.simplefilter('always')
            res_closed = minkowski_tensors_from_scalar_field(
                sdf, level=0.0, interior='below', pad=True,
            )
        assert [x for x in w_pad if issubclass(x.category, (UserWarning, RuntimeWarning))] == []
        assert np.isfinite(res_closed['w000']) and res_closed['w000'] > 0

        with pytest.warns(UserWarning, match='Open surface detected'):
            res_open = minkowski_tensors_from_scalar_field(
                sdf, level=0.0, interior='below', pad=False,
            )
        assert math.isnan(res_open['w000'])

    def test_explicit_pad_value_and_interior_side_warning(self):
        import warnings
        prob = self._sphere_prob(shape=(16, 20, 20), center=(0.0, 10.0, 10.0), radius=6.0)
        res = minkowski_tensors_from_scalar_field(prob, level=0.5, pad=True, pad_value=0.0)
        assert np.isfinite(res['w000']) and res['w000'] > 0

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            minkowski_tensors_from_scalar_field(prob, level=0.5, pad=True, pad_value=0.9)
        assert any('not strictly on the exterior side' in str(w.message) for w in caught)

    def test_autolabel_two_disconnected_spheres(self):
        """autolabel=True separates two disconnected objects and matches combine_label_meshes."""
        zz, yy, xx = np.mgrid[:24, :24, :44]
        r1 = np.sqrt((zz - 12.0) ** 2 + (yy - 12.0) ** 2 + (xx - 10.0) ** 2)
        r2 = np.sqrt((zz - 12.0) ** 2 + (yy - 12.0) ** 2 + (xx - 32.0) ** 2)
        sdf = np.minimum(r1 - 5.0, r2 - 4.0)

        results, n_obj, meshes = minkowski_tensors_from_scalar_field(
            sdf, level=0.0, interior='below',
            autolabel=True, return_count=True, return_meshes=True,
        )
        assert n_obj == 2
        assert set(results.keys()) == {1, 2}
        assert set(meshes.keys()) == {1, 2}

        vols = sorted(r['w000'] for r in results.values())
        assert vols[0] == pytest.approx((4.0 / 3.0) * math.pi * 4.0 ** 3, rel=0.05)
        assert vols[1] == pytest.approx((4.0 / 3.0) * math.pi * 5.0 ** 3, rel=0.05)

        # Compatible with combine_label_meshes
        verts, faces, values, vertex_labels = combine_label_meshes(meshes)
        assert verts.shape[1] == 3
        assert faces.shape[1] == 3
        assert set(np.unique(vertex_labels)) == {1, 2}

    def test_autolabel_center_per_label_true_vs_false(self):
        zz, yy, xx = np.mgrid[:20, :20, :40]
        r1 = np.sqrt((zz - 10.0) ** 2 + (yy - 10.0) ** 2 + (xx - 8.0) ** 2)
        r2 = np.sqrt((zz - 10.0) ** 2 + (yy - 10.0) ** 2 + (xx - 30.0) ** 2)
        sdf = np.minimum(r1 - 4.0, r2 - 4.0)

        r_per = minkowski_tensors_from_scalar_field(
            sdf, level=0.0, interior='below', autolabel=True, center_per_label=True,
        )
        r_glob = minkowski_tensors_from_scalar_field(
            sdf, level=0.0, interior='below', autolabel=True, center_per_label=False,
        )
        # Per-label centered spheres have w010 ≈ 0; global-centered spheres are shifted off-center
        for comp in (1, 2):
            np.testing.assert_allclose(r_per[comp]['w010'], np.zeros(3), atol=1e-6)
            assert np.linalg.norm(r_glob[comp]['w010']) > 100.0

    def test_return_meshes_single_object_matches_direct_marching_cubes(self):
        from skimage.measure import marching_cubes
        prob = self._sphere_prob(shape=(20, 20, 20), center=(10.0, 10.0, 10.0), radius=5.0)
        res, n_obj, (verts, faces) = minkowski_tensors_from_scalar_field(
            prob, level=0.5, return_count=True, return_meshes=True,
        )
        assert n_obj == 1
        assert 'w000' in res
        exp_verts, exp_faces, _, _ = marching_cubes(
            prob, level=0.5, spacing=(1.0, 1.0, 1.0),
            gradient_direction='ascent', allow_degenerate=False,
        )
        np.testing.assert_allclose(verts, exp_verts)
        np.testing.assert_array_equal(faces, exp_faces)

    def test_sparse_large_volume_cropping_invariance(self):
        """Object embedded in a larger sparse volume produces identical results to tight volume."""
        tight = self._sphere_prob(shape=(20, 20, 20), center=(10.0, 10.0, 10.0), radius=5.0)
        large = np.zeros((60, 60, 60), dtype=np.float64)
        large[25:45, 25:45, 25:45] = tight

        r_tight = minkowski_tensors_from_scalar_field(tight, level=0.5)
        r_large = minkowski_tensors_from_scalar_field(large, level=0.5)
        for key in ('w000', 'w100', 'w200', 'w300'):
            assert r_large[key] == pytest.approx(r_tight[key], rel=1e-12)

    def test_center_modes_and_centroid_voxel_rejected(self):
        prob = self._sphere_prob(shape=(20, 20, 20), center=(10.0, 10.0, 10.0), radius=5.0)

        r_mesh = minkowski_tensors_from_scalar_field(prob, level=0.5, center='centroid_mesh')
        np.testing.assert_allclose(r_mesh['w010'], np.zeros(3), atol=1e-6)

        r_ref = minkowski_tensors_from_scalar_field(prob, level=0.5, center='reference_centroid')
        assert r_ref['w000'] == pytest.approx(r_mesh['w000'], rel=1e-12)

        r_none = minkowski_tensors_from_scalar_field(prob, level=0.5, center=None)
        np.testing.assert_allclose(r_none['w010'] / r_none['w000'], [10.0, 10.0, 10.0], atol=1e-2)

        r_explicit = minkowski_tensors_from_scalar_field(prob, level=0.5, center=(10.0, 10.0, 10.0))
        np.testing.assert_allclose(r_explicit['w010'], np.zeros(3), atol=1e-2)

        with pytest.raises(ValueError, match='centroid_voxel'):
            minkowski_tensors_from_scalar_field(prob, level=0.5, center='centroid_voxel')

    def test_compute_options_eigensystems_and_msm_max_l(self):
        prob = self._sphere_prob(shape=(20, 20, 20), center=(10.0, 10.0, 10.0), radius=5.0)

        r_no_eig = minkowski_tensors_from_scalar_field(
            prob, level=0.5, compute_eigensystems=False,
        )
        assert 'w020' in r_no_eig
        assert 'w020_eigvals' not in r_no_eig

        r_all = minkowski_tensors_from_scalar_field(
            prob, level=0.5, compute='all', msm_max_l=6,
        )
        assert r_all['msm_ql'].shape == (7,)
        assert 'w220_beta' in r_all

    def test_edge_cases_empty_and_constant_fields(self):
        zeros = np.zeros((10, 10, 10), dtype=np.float64)
        ones = np.ones((10, 10, 10), dtype=np.float64)
        at_level = np.full((10, 10, 10), 0.5, dtype=np.float64)

        # All-zero probability image: raises for autolabel=False, empty for autolabel=True
        with pytest.raises(ValueError, match='No isosurface found'):
            minkowski_tensors_from_scalar_field(zeros, level=0.5)
        assert minkowski_tensors_from_scalar_field(zeros, level=0.5, autolabel=True) == {}
        assert minkowski_tensors_from_scalar_field(
            zeros, level=0.5, autolabel=True, return_count=True,
        ) == ({}, 0)
        assert minkowski_tensors_from_scalar_field(
            zeros, level=0.5, autolabel=True, return_meshes=True,
        ) == ({}, {})
        assert minkowski_tensors_from_scalar_field(
            zeros, level=0.5, autolabel=True, return_count=True, return_meshes=True,
        ) == ({}, 0, {})

        # All-one probability image: pad=True closes the whole box; pad=False has no crossing
        res_box = minkowski_tensors_from_scalar_field(ones, level=0.5, pad=True)
        assert res_box['w000'] > 0
        with pytest.raises(ValueError, match='No isosurface found'):
            minkowski_tensors_from_scalar_field(ones, level=0.5, pad=False)
        assert minkowski_tensors_from_scalar_field(ones, level=0.5, pad=False, autolabel=True) == {}

        # Constant field equal to level: no isosurface
        with pytest.raises(ValueError, match='No isosurface found'):
            minkowski_tensors_from_scalar_field(at_level, level=0.5)
        assert minkowski_tensors_from_scalar_field(at_level, level=0.5, autolabel=True) == {}

    def test_unbounded_and_integer_fields_accepted_cleanly(self):
        """Arbitrary scalar ranges (outside [0, 1]) and integer dtypes work without warning."""
        import warnings
        prob = self._sphere_prob(shape=(20, 20, 20), center=(10.0, 10.0, 10.0), radius=5.0)
        scaled_int = np.round(prob * 1000).astype(np.int32)
        shifted_float = prob * 20.0 - 10.0  # range [-10, 10], level 0.0

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            r_int = minkowski_tensors_from_scalar_field(scaled_int, level=500.0)
            r_shift = minkowski_tensors_from_scalar_field(shifted_float, level=0.0)
        assert [x for x in w if issubclass(x.category, (UserWarning, RuntimeWarning))] == []
        assert r_int['w000'] == pytest.approx(r_shift['w000'], rel=1e-2)

    def test_input_validation_errors(self):
        prob = self._sphere_prob(shape=(12, 12, 12), center=(6.0, 6.0, 6.0), radius=3.0)

        with pytest.raises(ValueError, match='3D array'):
            minkowski_tensors_from_scalar_field(np.zeros((10, 10)), level=0.5)
        with pytest.raises(ValueError, match='empty'):
            minkowski_tensors_from_scalar_field(np.zeros((0, 4, 4)), level=0.5)

        nan_field = prob.copy()
        nan_field[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match='finite'):
            minkowski_tensors_from_scalar_field(nan_field, level=0.5)

        inf_field = prob.copy()
        inf_field[0, 0, 0] = np.inf
        with pytest.raises(ValueError, match='finite'):
            minkowski_tensors_from_scalar_field(inf_field, level=0.5)

        with pytest.raises(ValueError, match='level must be finite'):
            minkowski_tensors_from_scalar_field(prob, level=float('nan'))

        with pytest.raises(ValueError, match='interior'):
            minkowski_tensors_from_scalar_field(prob, level=0.5, interior='inside')

        with pytest.raises(ValueError, match='spacing must be a 3-tuple'):
            minkowski_tensors_from_scalar_field(prob, level=0.5, spacing=(1.0, 1.0))
        with pytest.raises(ValueError, match='spacing must be a 3-tuple'):
            minkowski_tensors_from_scalar_field(prob, level=0.5, spacing=(1.0, 0.0, 1.0))

        with pytest.raises(ValueError, match='pad_value must be finite'):
            minkowski_tensors_from_scalar_field(prob, level=0.5, pad_value=float('inf'))

        complex_field = prob.astype(np.complex128) + 1j
        with pytest.raises(ValueError, match='real-valued'):
            minkowski_tensors_from_scalar_field(complex_field, level=0.5)

    def test_singleton_axis_pad_false_raises_and_pad_true_works(self):
        """A <2 axis raises ValueError when pad=False, and extracts a closed slab when pad=True."""
        thin = np.zeros((1, 10, 10), dtype=np.float64)
        thin[0, 3:7, 3:7] = 1.0

        with pytest.raises(ValueError, match=r'shape >= \(2, 2, 2\)'):
            minkowski_tensors_from_scalar_field(thin, level=0.5, pad=False)
        with pytest.raises(ValueError, match=r'shape >= \(2, 2, 2\)'):
            minkowski_tensors_from_scalar_field(thin, level=0.5, pad=False, autolabel=True)

        res = minkowski_tensors_from_scalar_field(thin, level=0.5, pad=True)
        assert np.isfinite(res['w000']) and res['w000'] > 0

    def test_orphan_vertices_from_degenerate_removal_compacted(self):
        """Orphan vertices left by allow_degenerate=False are compacted and autolabel keys are 1..K."""
        import warnings
        from skimage.measure import marching_cubes

        rng = np.random.default_rng(42)
        arr = None
        for _ in range(50):
            cand = rng.choice([-1.0, 0.0, 1.0], size=(8, 8, 8))
            v_raw, f_raw, _, _ = marching_cubes(
                cand, level=0.0, gradient_direction='ascent', allow_degenerate=False,
            )
            if len(np.unique(f_raw)) < len(v_raw):
                arr = cand
                break
        assert arr is not None

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, (verts, faces) = minkowski_tensors_from_scalar_field(
                arr, level=0.0, pad=False, return_meshes=True,
            )
        # All orphan vertices from allow_degenerate=False must be pruned
        assert len(np.unique(faces)) == len(verts)
        assert faces.min() == 0 and faces.max() == len(verts) - 1

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            results, n_obj, meshes = minkowski_tensors_from_scalar_field(
                arr, level=0.0, pad=False, autolabel=True,
                return_count=True, return_meshes=True,
            )
        assert sorted(results.keys()) == list(range(1, n_obj + 1))
        assert sorted(meshes.keys()) == list(range(1, n_obj + 1))

    def test_crop_first_matches_full_padded_on_high_and_low_boundaries(self):
        """Crop-first selective boundary padding matches full-volume marching_cubes on both low and high faces."""
        from skimage.measure import marching_cubes

        spacing = (1.5, 1.0, 0.5)
        # Touching high boundary z=15 and low boundary x=0, as float32
        prob = self._sphere_prob(
            shape=(16, 20, 18), center=(15.0, 10.0, 0.0), radius=5.0,
        ).astype(np.float32)

        for interior, field_in, lvl in [
            ('above', prob, 0.5),
            ('below', -prob, -0.5),
        ]:
            _, (verts, faces) = minkowski_tensors_from_scalar_field(
                field_in, level=lvl, spacing=spacing, interior=interior,
                pad=True, return_meshes=True,
            )
            full_f64 = np.asarray(field_in, dtype=np.float64)
            pad_val = float(full_f64.min()) if interior == 'above' else float(full_f64.max())
            full_padded = np.pad(full_f64, pad_width=1, mode='constant', constant_values=pad_val)
            if interior == 'below':
                full_padded = -full_padded
                work_lvl = -lvl
            else:
                work_lvl = lvl
            exp_v, exp_f, _, _ = marching_cubes(
                full_padded, level=work_lvl, spacing=spacing,
                gradient_direction='ascent', allow_degenerate=False,
            )
            exp_v = np.asarray(exp_v, dtype=np.float64) - np.array(spacing, dtype=np.float64)
            np.testing.assert_allclose(verts, exp_v, atol=1e-12)
            np.testing.assert_array_equal(faces, exp_f)

    def test_float32_and_float16_non_binary_level_matches_float64(self):
        """Sub-float64 fields at non-power-of-2 levels match float64 without slicing objects open."""
        import warnings

        for dtype in (np.float32, np.float16):
            # interior='above': dtype(0.3) > 0.3 in float64 (for float32) or < 0.3 (for float16)
            arr_above = np.zeros((10, 10, 10), dtype=dtype)
            arr_above[3:7, 3:7, 3:7] = dtype(0.8)
            arr_above[3:7, 3:7, 7] = dtype(0.3)

            with warnings.catch_warnings(record=True) as w_a:
                warnings.simplefilter('always')
                res_a, (v_a, f_a) = minkowski_tensors_from_scalar_field(
                    arr_above, level=0.3, interior='above', return_meshes=True,
                )
            assert [x for x in w_a if issubclass(x.category, (UserWarning, RuntimeWarning))] == []
            res_a64, (v_a64, f_a64) = minkowski_tensors_from_scalar_field(
                arr_above.astype(np.float64), level=0.3, interior='above', return_meshes=True,
            )
            assert np.isfinite(res_a['w000']) and res_a['w000'] > 0
            assert res_a['w000'] == pytest.approx(res_a64['w000'], rel=1e-12)
            np.testing.assert_allclose(v_a, v_a64, atol=1e-12)
            np.testing.assert_array_equal(f_a, f_a64)

            # interior='below': dtype(0.7) < 0.7 in float64 for float32
            arr_below = np.ones((10, 10, 10), dtype=dtype)
            arr_below[3:7, 3:7, 3:7] = dtype(0.2)
            arr_below[3:7, 3:7, 7] = dtype(0.7)

            with warnings.catch_warnings(record=True) as w_b:
                warnings.simplefilter('always')
                res_b, (v_b, f_b) = minkowski_tensors_from_scalar_field(
                    arr_below, level=0.7, interior='below', return_meshes=True,
                )
            assert [x for x in w_b if issubclass(x.category, (UserWarning, RuntimeWarning))] == []
            res_b64, (v_b64, f_b64) = minkowski_tensors_from_scalar_field(
                arr_below.astype(np.float64), level=0.7, interior='below', return_meshes=True,
            )
            assert np.isfinite(res_b['w000']) and res_b['w000'] > 0
            assert res_b['w000'] == pytest.approx(res_b64['w000'], rel=1e-12)
            np.testing.assert_allclose(v_b, v_b64, atol=1e-12)
            np.testing.assert_array_equal(f_b, f_b64)

        # Boundary-only value strictly > level in float64 must still extract an isosurface
        arr_only = np.zeros((10, 10, 10), dtype=np.float32)
        arr_only[3:7, 3:7, 3:7] = np.float32(0.3)  # 0.3000000119... > 0.3 in float64
        res_only = minkowski_tensors_from_scalar_field(arr_only, level=0.3, interior='above')
        res_only64 = minkowski_tensors_from_scalar_field(
            arr_only.astype(np.float64), level=0.3, interior='above',
        )
        assert res_only['w000'] == pytest.approx(res_only64['w000'], rel=1e-12)

    def test_empty_input_validates_compute_center_and_msm_max_l(self):
        """Issue #180: invalid compute/center/msm_max_l still raise on empty inputs."""
        empty_field = np.zeros((8, 8, 8), dtype=np.float64)
        empty_labels = np.zeros((8, 8, 8), dtype=np.int32)

        for fn, args, kw in [
            (minkowski_tensors_from_scalar_field, (empty_field, 0.5), {'autolabel': True}),
            (minkowski_tensors_from_label_image, (empty_labels,), {}),
            (minkowski_tensors_from_label_image, (empty_labels,), {'autolabel': True}),
        ]:
            with pytest.raises(ValueError, match='Unknown compute preset'):
                fn(*args, compute='bogus', **kw)
            with pytest.raises(ValueError, match='requires eigensystems'):
                fn(*args, compute='all', compute_eigensystems=False, **kw)
            with pytest.raises(ValueError, match='msm_max_l'):
                fn(*args, msm_max_l=-1, **kw)
            with pytest.raises(ValueError, match='Unknown center mode'):
                fn(*args, center='bogus', **kw)
            with pytest.raises(ValueError, match=r'center must be a \(3,\) array'):
                fn(*args, center=(1.0, 2.0), **kw)
            with pytest.raises(ValueError, match='finite'):
                fn(*args, center=(float('nan'), 0.0, 0.0), **kw)
            with pytest.raises(ValueError, match='finite'):
                fn(*args, center=(float('inf'), 0.0, 0.0), **kw)
            with pytest.raises(ValueError, match='real-valued'):
                fn(*args, center=(1.0 + 1j, 0.0, 0.0), **kw)

    def test_large_level_auto_pad_remains_strictly_exterior(self):
        """Auto-padding fallback stays strictly exterior even when |level| >= 2**53."""
        import warnings

        for interior, fill_val, lvl in [
            ('above', 1e17, 1e17 - 1e10),
            ('below', -1e17, -1e17 + 1e10),
        ]:
            vol = np.full((4, 4, 4), fill_val, dtype=np.float64)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                res = minkowski_tensors_from_scalar_field(
                    vol, level=lvl, interior=interior, pad=True,
                )
            assert [x for x in w if issubclass(x.category, (UserWarning, RuntimeWarning))] == []
            assert np.isfinite(res['w000']) and res['w000'] > 0

    def test_many_components_autolabel_return_meshes(self):
        """Issue #180: multi-component mesh splitting produces compact, valid per-component meshes."""
        # 3x3x3 grid of 27 disconnected 2x2x2 cubes
        vol = np.zeros((20, 20, 20), dtype=np.float64)
        for iz in range(3):
            for iy in range(3):
                for ix in range(3):
                    z0, y0, x0 = 2 + iz * 6, 2 + iy * 6, 2 + ix * 6
                    vol[z0:z0 + 2, y0:y0 + 2, x0:x0 + 2] = 1.0

        results, n_obj, meshes = minkowski_tensors_from_scalar_field(
            vol, level=0.5, autolabel=True, return_count=True, return_meshes=True,
        )
        assert n_obj == 27
        assert sorted(results.keys()) == list(range(1, 28))
        assert sorted(meshes.keys()) == list(range(1, 28))
        for comp in range(1, 28):
            v, f = meshes[comp]
            assert len(v) > 0 and len(f) > 0
            assert f.min() == 0 and f.max() == len(v) - 1
            assert len(np.unique(f)) == len(v)
            assert results[comp]['w000'] > 0

        # Same check via minkowski_tensors_from_label_image(autolabel=True)
        lab_res, lab_n, lab_meshes = minkowski_tensors_from_label_image(
            vol.astype(np.int32), autolabel=True, return_count=True, return_meshes=True,
        )
        assert lab_n == 27
        assert sorted(lab_res.keys()) == list(range(1, 28))
        assert sorted(lab_meshes.keys()) == list(range(1, 28))
        for comp in range(1, 28):
            v, f = lab_meshes[comp]
            assert f.min() == 0 and f.max() == len(v) - 1
            assert len(np.unique(f)) == len(v)


class TestIssue187Fixes:
    """Regression tests for public API correctness fixes in Issue #187."""

    @pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
    def test_autolabel_all_zero_label_image_returns_empty(self):
        """All-zero label_image with autolabel=True returns empty structures without crashing."""
        empty = np.zeros((10, 10, 10), dtype=np.int32)
        assert minkowski_tensors_from_label_image(empty, autolabel=True) == {}
        assert minkowski_tensors_from_label_image(empty, autolabel=True, return_count=True) == ({}, 0)
        assert minkowski_tensors_from_label_image(empty, autolabel=True, return_meshes=True) == ({}, {})
        assert minkowski_tensors_from_label_image(
            empty, autolabel=True, return_count=True, return_meshes=True,
        ) == ({}, 0, {})

    @pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
    def test_autolabel_centroid_voxel_per_label_vs_global(self):
        """autolabel=True + center='centroid_voxel' respects center_per_label."""
        vol = np.zeros((40, 40, 40), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[20:32, 22:34, 18:30] = 2
        spacing = (1.0, 2.0, 3.0)

        r_auto_per = minkowski_tensors_from_label_image(
            vol, autolabel=True, center='centroid_voxel', center_per_label=True, spacing=spacing,
        )
        r_ref_per = minkowski_tensors_from_label_image(
            vol, autolabel=False, center='centroid_voxel', center_per_label=True, spacing=spacing,
        )
        assert set(r_auto_per.keys()) == {1, 2}
        # Match autolabel=False per-label results by volume
        auto_by_vol = sorted(r_auto_per.values(), key=lambda d: d['w000'])
        ref_by_vol = sorted(r_ref_per.values(), key=lambda d: d['w000'])
        for a, r in zip(auto_by_vol, ref_by_vol):
            for name in ('w010', 'w110', 'w210', 'w310'):
                np.testing.assert_allclose(a[name], [0.0, 0.0, 0.0], atol=0.5)
                np.testing.assert_allclose(a[name], r[name], atol=1e-6)
            np.testing.assert_allclose(a['w020'], r['w020'], rtol=1e-6, atol=1e-6)

        # Global scope leaves large opposing w010 vectors relative to combined voxel centroid
        # and matches autolabel=False with center_per_label=False.
        r_auto_glob = minkowski_tensors_from_label_image(
            vol, autolabel=True, center='centroid_voxel', center_per_label=False, spacing=spacing,
        )
        r_ref_glob = minkowski_tensors_from_label_image(
            vol, autolabel=False, center='centroid_voxel', center_per_label=False, spacing=spacing,
        )
        auto_glob_by_vol = sorted(r_auto_glob.values(), key=lambda d: d['w000'])
        ref_glob_by_vol = sorted(r_ref_glob.values(), key=lambda d: d['w000'])
        assert np.linalg.norm(auto_glob_by_vol[0]['w010']) > 100.0
        assert np.linalg.norm(auto_glob_by_vol[1]['w010']) > 100.0
        assert np.dot(auto_glob_by_vol[0]['w010'], auto_glob_by_vol[1]['w010']) < 0.0
        for a, r in zip(auto_glob_by_vol, ref_glob_by_vol):
            np.testing.assert_allclose(a['w010'], r['w010'], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(a['w020'], r['w020'], rtol=1e-6, atol=1e-6)

    @pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
    def test_autolabel_centroid_voxel_sparse_canvas_and_corner_touching(self):
        """Per-label centroid_voxel works in a sparse canvas and for corner-touching blobs."""
        # Sparse canvas
        big = np.zeros((100, 100, 100), dtype=np.int32)
        big[10:16, 10:16, 10:16] = 1
        big[70:78, 70:78, 70:78] = 1
        r_big = minkowski_tensors_from_label_image(
            big, autolabel=True, center='centroid_voxel', center_per_label=True,
        )
        assert set(r_big.keys()) == {1, 2}
        for comp in (1, 2):
            for name in ('w010', 'w110', 'w210', 'w310'):
                np.testing.assert_allclose(r_big[comp][name], [0.0, 0.0, 0.0], atol=0.5)

        # Corner-touching blobs (6-disconnected, 26-connected)
        corner = np.zeros((20, 20, 20), dtype=np.int32)
        corner[2:6, 2:6, 2:6] = 1
        corner[6:12, 6:12, 6:12] = 1
        r_corner = minkowski_tensors_from_label_image(
            corner, autolabel=True, center='centroid_voxel', center_per_label=True,
        )
        assert len(r_corner) == 2
        for comp_res in r_corner.values():
            for name in ('w010', 'w110', 'w210', 'w310'):
                np.testing.assert_allclose(comp_res[name], [0.0, 0.0, 0.0], atol=0.5)

    def test_per_label_centroid_mesh_preserves_shared_boundaries(self):
        """Per-label centroid_mesh must not detach shared boundaries or warn falsely."""
        import warnings

        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        verts = verts + np.array([5.0, 3.0, 2.0])
        labels = np.array([0] * 6 + [1] * 6, dtype=np.int64)
        full = minkowski_tensors(verts, faces, center='centroid_mesh')

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = minkowski_tensors(
                verts, faces, labels=labels, center='centroid_mesh', center_per_label=True,
            )

        assert not any("open surface" in str(w.message).lower() for w in caught)
        for lab in (0, 1):
            assert np.isfinite(res[lab]['w000'])
            assert np.all(np.isfinite(res[lab]['w010']))
            assert np.all(np.isfinite(res[lab]['w020']))
        assert res[0]['w200'] + res[1]['w200'] == pytest.approx(full['w200'], rel=1e-10)
        assert res[0]['w300'] + res[1]['w300'] == pytest.approx(full['w300'], rel=1e-10)

        # Two disconnected shifted boxes: each centered independently
        vA, fA = _box_mesh(2.0, 3.0, 4.0)
        vB, fB = _box_mesh(1.0, 2.0, 3.0)
        vA = vA + np.array([10.0, -5.0, 3.0])
        vB = vB + np.array([-8.0, 12.0, -4.0])
        v2 = np.vstack([vA, vB])
        f2 = np.vstack([fA, fB + len(vA)])
        l2 = np.array([1] * len(fA) + [2] * len(fB), dtype=np.int64)
        r2 = minkowski_tensors(v2, f2, labels=l2, center='centroid_mesh', center_per_label=True)
        assert r2[1]['w000'] == pytest.approx(24.0, rel=1e-10)
        assert r2[2]['w000'] == pytest.approx(6.0, rel=1e-10)
        for lab in (1, 2):
            for name in ('w010', 'w110', 'w210', 'w310'):
                np.testing.assert_allclose(r2[lab][name], [0.0, 0.0, 0.0], atol=1e-10)

        # Mixed closed (label 1) and genuinely open (label 2): warns on [2], not [0]
        f_open = fB[:-1]
        v_mix = np.vstack([vA, vB])
        f_mix = np.vstack([fA, f_open + len(vA)])
        l_mix = np.array([1] * len(fA) + [2] * len(f_open), dtype=np.int64)
        with warnings.catch_warnings(record=True) as caught_mix:
            warnings.simplefilter("always")
            r_mix = minkowski_tensors(
                v_mix, f_mix, labels=l_mix, center='centroid_mesh', center_per_label=True,
            )
        open_msgs = [str(w.message) for w in caught_mix if "open surface" in str(w.message).lower()]
        assert len(open_msgs) == 1
        assert "[2]" in open_msgs[0]
        assert "[0]" not in open_msgs[0]
        assert np.isfinite(r_mix[1]['w000'])
        assert np.all(np.isfinite(r_mix[1]['w010']))
        assert np.all(np.isfinite(r_mix[1]['w020']))
        assert np.isnan(r_mix[2]['w000'])
        assert np.all(np.isnan(r_mix[2]['w010']))
        assert np.all(np.isnan(r_mix[2]['w020']))

    def test_labels_validation(self):
        """Mismatched length, 2D labels, and invalid string labels raise ValueError."""
        from pykarambola.triangulation import Triangulation

        verts, faces = _box_mesh(2.0, 3.0, 4.0)
        bad_labels = [
            np.zeros(len(faces) - 1, dtype=np.int64),
            np.zeros(len(faces) + 1, dtype=np.int64),
            np.zeros((len(faces), 1), dtype=np.int64),
        ]
        for center in (None, 'centroid_mesh'):
            for lbl in bad_labels:
                with pytest.raises(ValueError, match="labels must be a 1D array"):
                    minkowski_tensors(verts, faces, labels=lbl, center=center)
            with pytest.raises(ValueError, match="Unknown labels value"):
                minkowski_tensors(verts, faces, labels='invalid', center=center)

        for lbl in bad_labels:
            with pytest.raises(ValueError, match="labels must be a 1D array"):
                Triangulation.from_arrays(verts, faces, labels=lbl)

    def test_w104_eigvals_consistency(self):
        """w104_eigvals respects compute_eigensystems, guards NaN/Inf, and sorts by |λ|."""
        from unittest.mock import patch
        from pykarambola.results import MinkValResult
        from pykarambola.tensor import SymmetricRank4Tensor

        verts, faces = _box_mesh(2.0, 3.0, 4.0)

        res_no_eig = minkowski_tensors(verts, faces, compute=['w104'], compute_eigensystems=False)
        assert 'w104' in res_no_eig
        assert 'w104_eigvals' not in res_no_eig

        res_eig = minkowski_tensors(verts, faces, compute=['w104'], compute_eigensystems=True)
        assert res_eig['w104_eigvals'].shape == (6,)
        abs_eigs = np.abs(res_eig['w104_eigvals'])
        assert np.all(abs_eigs[:-1] <= abs_eigs[1:])

        # Mixed-sign eigenvalues sorted by ascending magnitude
        t_mixed = SymmetricRank4Tensor()
        diag_vals = [-5.0, 3.0, -1.0, 4.0, -0.5, 2.0]
        for i, v in enumerate(diag_vals):
            t_mixed[i, i] = v
        with patch('pykarambola.api.calculate_w104', return_value={0: MinkValResult(result=t_mixed)}):
            res_mixed = minkowski_tensors(verts, faces, compute=['w104'])
        np.testing.assert_allclose(
            res_mixed['w104_eigvals'], [-0.5, -1.0, 2.0, 3.0, 4.0, -5.0],
        )

        # Non-finite (NaN / Inf) w104 returns all-NaN without crashing
        for bad_val in (float('nan'), float('inf')):
            t_bad = SymmetricRank4Tensor()
            t_bad[0, 0] = bad_val
            with patch('pykarambola.api.calculate_w104', return_value={0: MinkValResult(result=t_bad)}):
                res_bad = minkowski_tensors(verts, faces, compute=['w104'])
            assert res_bad['w104_eigvals'].shape == (6,)
            assert np.all(np.isnan(res_bad['w104_eigvals']))

    @pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
    def test_return_count_hollow_shell_matches_surface_components(self):
        """return_count counts surface components for both autolabel=False and autolabel=True."""
        vol = np.zeros((21, 21, 21), dtype=np.int32)
        vol[3:18, 3:18, 3:18] = 1
        vol[7:14, 7:14, 7:14] = 0  # enclosed cavity -> 2 closed surface shells, 1 voxel component

        _, n_default = minkowski_tensors_from_label_image(vol, autolabel=False, return_count=True)
        _, n_auto = minkowski_tensors_from_label_image(vol, autolabel=True, return_count=True)
        assert n_default == 2
        assert n_auto == 2

    @pytest.mark.skipif(not _has_skimage, reason='scikit-image not installed')
    def test_failed_label_marching_cubes_called_once_and_excluded_from_count(self):
        """Failed label in global centroid_mesh pass is not retried or counted."""
        import warnings
        from unittest.mock import patch
        from skimage.measure import marching_cubes as real_mc

        vol = np.zeros((24, 24, 24), dtype=np.int32)
        vol[2:8, 2:8, 2:8] = 1
        vol[14:20, 14:20, 14:20] = 2

        calls = []

        def flaky_mc(volume, *args, **kwargs):
            # Label 1 has smaller shape or call order; fail on first call for label 2
            idx = len(calls)
            calls.append(volume.shape)
            if idx == 1:
                raise ValueError("synthetic failure for label 2")
            return real_mc(volume, *args, **kwargs)

        with patch('skimage.measure.marching_cubes', side_effect=flaky_mc):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results, n_obj, meshes = minkowski_tensors_from_label_image(
                    vol, center='centroid_mesh', center_per_label=False,
                    return_count=True, return_meshes=True,
                )

        assert len(calls) == 2  # once per label, no retry for failed label 2
        mc_warnings = [str(w.message) for w in caught if "marching_cubes failed" in str(w.message)]
        assert len(mc_warnings) == 1
        assert "label 2" in mc_warnings[0]
        assert set(results.keys()) == {1}
        assert set(meshes.keys()) == {1}
        assert n_obj == 1

    def test_dead_helper_removed_and_package_all(self):
        """_build_label_dict is removed and pykarambola.__all__ exports public symbols cleanly."""
        import pykarambola as pk
        import pykarambola.api as pk_api

        assert not hasattr(pk_api, '_build_label_dict')
        assert hasattr(pk, '__all__')
        assert len(pk.__all__) > 0
        for name in pk.__all__:
            assert hasattr(pk, name), f"{name} listed in __all__ but missing from pykarambola"
        assert 'version' not in pk.__all__
        assert 'PackageNotFoundError' not in pk.__all__



