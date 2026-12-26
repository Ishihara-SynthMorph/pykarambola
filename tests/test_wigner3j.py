"""Tests for the pure-Python Wigner 3j implementation."""

import math
import pytest
from pykarambola.spherical import _wigner3j


class TestSelectionRules:
    """Verify that selection rules correctly return 0."""

    def test_m_sum_nonzero(self):
        assert _wigner3j(1, 1, 1, 1, 1, 0) == 0.0

    def test_m_exceeds_j(self):
        assert _wigner3j(2, 2, 2, 3, -1, -2) == 0.0

    def test_triangle_inequality(self):
        assert _wigner3j(1, 1, 3, 0, 0, 0) == 0.0

    def test_odd_j_sum(self):
        # j1+j2+j3 = 3 is odd, all m=0
        assert _wigner3j(1, 1, 1, 0, 0, 0) == 0.0


class TestKnownValues:
    """Verify against known analytical values."""

    def test_110_1m10(self):
        # (1,1,0; 1,-1,0) = (-1)^(1-1-0) / sqrt(3) = 1/sqrt(3)
        expected = 1.0 / math.sqrt(3)
        assert _wigner3j(1, 1, 0, 1, -1, 0) == pytest.approx(expected)

    def test_222_000(self):
        # (2,2,2; 0,0,0) -- verified against sympy
        expected = -0.23904572186687872
        assert _wigner3j(2, 2, 2, 0, 0, 0) == pytest.approx(expected)

    def test_224_000(self):
        # (2,2,4; 0,0,0) -- verified against sympy
        expected = 0.23904572186687872
        assert _wigner3j(2, 2, 4, 0, 0, 0) == pytest.approx(expected)

    def test_110_m110(self):
        # (1,1,0; -1,1,0) = (-1)^(1-1-0) * 1/sqrt(3) ... sign from (-1)^(j1-j2-m3)
        # Actually (1,1,0; -1,1,0): (-1)^(1-1-0) / sqrt(3) = 1/sqrt(3)
        expected = 1.0 / math.sqrt(3)
        assert _wigner3j(1, 1, 0, -1, 1, 0) == pytest.approx(expected)

    def test_symmetry(self):
        # Even permutation of columns: unchanged
        # (j1,j2,j3;m1,m2,m3) = (j2,j3,j1;m2,m3,m1)
        val1 = _wigner3j(2, 3, 4, 1, -2, 1)
        val2 = _wigner3j(3, 4, 2, -2, 1, 1)
        assert val1 == pytest.approx(val2)

    def test_all_zero_m_l246(self):
        # (2,4,6; 0,0,0)
        # Known: (-1)^6 * sqrt(delta) * sum
        # Use the fact that this is a well-known value
        val = _wigner3j(2, 4, 6, 0, 0, 0)
        # Verify it's nonzero (J=12 is even, triangle ok)
        assert val != 0.0
        # Check sign: should be positive for (2,4,6;0,0,0)
        assert val > 0


class TestConsistency:
    """Cross-check properties of the implementation."""

    def test_orthogonality_sum(self):
        # Sum over m1,m2 of (2*j3+1) * 3j(j1,j2,j3;m1,m2,m3)^2 = 1
        # for valid j3, m3
        j1, j2, j3, m3 = 2, 2, 2, 0
        s = 0.0
        for m1 in range(-j1, j1 + 1):
            m2 = -m1 - m3
            if abs(m2) > j2:
                continue
            w = _wigner3j(j1, j2, j3, m1, m2, m3)
            s += w * w
        expected = 1.0 / (2 * j3 + 1)
        assert s == pytest.approx(expected)

    def test_odd_j_sum_nonzero_m_is_nonzero(self):
        # j1+j2+j3 = 3 is odd, but m = (1, 0, -1) != (0, 0, 0), so nonzero!
        expected = -1.0 / math.sqrt(6.0)
        assert _wigner3j(1, 1, 1, 1, 0, -1) == pytest.approx(expected)
        assert _wigner3j(1, 1, 1, -1, 0, 1) == pytest.approx(-expected)

        # Orthogonality sum for odd J=3 with m3=1
        s = 0.0
        for m1 in (-1, 0, 1):
            m2 = -m1 - 1
            if abs(m2) <= 1:
                w = _wigner3j(1, 1, 1, m1, m2, 1)
                s += w * w
        assert s == pytest.approx(1.0 / 3.0)

    def test_large_l_no_overflow(self):
        # l=50 overflows standard factorial products (> 1e308), must succeed via lgamma
        w = _wigner3j(50, 50, 50, 0, 0, 0)
        assert math.isfinite(w)
        assert w != 0.0

        # Single-term stretched edge (m1=50, m2=-50, m3=0) has no alternating cancellation:
        # 3j(j, j, j; j, -j, 0) = j! / sqrt((3j+1)! / (2j)!) -> here (2j)! / sqrt((3j+1)! * j!)
        w_edge = _wigner3j(50, 50, 50, 50, -50, 0)
        expected_edge = math.exp(math.lgamma(101) - 0.5 * (math.lgamma(152) + math.lgamma(51)))
        assert w_edge == pytest.approx(expected_edge, rel=1e-12)

        # Check orthogonality at l=50: sum_{m1,m2} 3j(50,50,50;m1,m2,0)^2 == 1/101
        # (Racah alternating sum has ~1e-7 cancellation loss at l=50 in float64)
        s = 0.0
        for m1 in range(-50, 51):
            m2 = -m1
            val = _wigner3j(50, 50, 50, m1, m2, 0)
            assert math.isfinite(val)
            s += val * val
        assert s == pytest.approx(1.0 / 101.0, rel=1e-6)


class TestSphericalMinkowskisGuards:
    """PR #186: zero-area guards and wl(odd l) == 0."""

    def test_zero_area_facet_and_empty_ql_wl(self):
        import numpy as np
        from pykarambola.spherical import SphericalMinkowskis, calculate_sphmink
        from pykarambola.triangulation import Triangulation

        sm = SphericalMinkowskis(max_l=4)
        sm.add_facet(np.array([0.0, 0.0, 0.0]))
        assert sm.total_area == 0.0
        for l in range(5):
            assert sm.ql(l) == 0.0
            assert sm.wl(l) == 0.0

        # Mesh with one label having only a degenerate face
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ], dtype=np.float64)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        surf = Triangulation.from_arrays(verts, faces)
        res = calculate_sphmink(surf, max_l=4)
        assert res[0].result.ql == [0.0] * 5
        assert res[0].result.wl == [0.0] * 5

    def test_wl_odd_l_is_exactly_zero(self):
        import numpy as np
        from pykarambola.spherical import calculate_sphmink
        from pykarambola.triangulation import Triangulation

        # Asymmetric tetrahedron so d_lm for odd l are nonzero
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ], dtype=np.float64)
        faces = np.array([
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ], dtype=np.int64)
        surf = Triangulation.from_arrays(verts, faces)
        res = calculate_sphmink(surf, max_l=7)
        for odd_l in (1, 3, 5, 7):
            assert res[0].result.wl[odd_l] == 0.0

