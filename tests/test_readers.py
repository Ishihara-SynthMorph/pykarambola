"""
Tests for .poly, .off, .obj, .glb, and .stl file readers.
"""

import json
import os
import pytest
import numpy as np

from pykarambola.io_poly import parse_poly_file, _label_from_alpha_value
from pykarambola.io_off import parse_off_file, is_off_file
from pykarambola.io_obj import parse_obj_file, is_obj_file
from pykarambola.io_glb import parse_glb_file, is_glb_file
from pykarambola.io_stl import parse_stl_file, is_stl_file
from pykarambola.triangulation import LABEL_UNASSIGNED
from pykarambola.surface import check_surface
from pykarambola.results import CalcOptions
from pykarambola.minkowski import calculate_w000, calculate_w010, calculate_w100

TEST_INPUTS = os.path.join(os.path.dirname(__file__), "fixtures")


class TestPolyReader:
    """Tests for .poly file parsing."""

    def test_box_poly(self):
        """Read box.poly and verify vertex/triangle counts."""
        filepath = os.path.join(TEST_INPUTS, "box_a=2_b=3_c=4.poly")
        surface = parse_poly_file(filepath)
        assert surface.n_vertices() == 8
        assert surface.n_triangles() == 12

    def test_box_poly_volume(self):
        """Read box.poly and verify volume computation."""
        filepath = os.path.join(TEST_INPUTS, "box_a=2_b=3_c=4.poly")
        surface = parse_poly_file(filepath)
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        assert w000[LABEL_UNASSIGNED].result == pytest.approx(24.0, rel=1e-4)

    def test_empty_poly(self):
        """Empty poly should raise an error during surface check."""
        filepath = os.path.join(TEST_INPUTS, "empty.poly")
        surface = parse_poly_file(filepath)
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        co = CalcOptions()
        with pytest.raises(RuntimeError, match="no polygons"):
            check_surface(co, surface)

    def test_zero_byte_poly_raises(self, tmp_path):
        """Zero-byte .poly file raises ValueError instead of IndexError."""
        p = tmp_path / "zero.poly"
        p.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="POINTS"):
            parse_poly_file(str(p))

    def test_comment_only_poly_raises(self, tmp_path):
        """Comment-only .poly file raises ValueError instead of IndexError."""
        p = tmp_path / "comments.poly"
        p.write_text("# comment\n\n# another comment\n", encoding="utf-8")
        with pytest.raises(ValueError, match="POINTS"):
            parse_poly_file(str(p))

    def test_truncated_missing_polys_raises(self, tmp_path):
        """Truncated .poly file missing POLYS section raises ValueError."""
        p = tmp_path / "no_polys.poly"
        p.write_text("POINTS\n1: 0 0 0\n2: 1 0 0\n3: 0 1 0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="POLYS"):
            parse_poly_file(str(p))

    def test_float_rgba_alpha_label(self, tmp_path):
        """Float RGBA alpha in c(...) attribute parses cleanly as integer label."""
        p = tmp_path / "float_alpha.poly"
        p.write_text(
            "POINTS\n"
            "1: 0 0 0\n"
            "2: 1 0 0\n"
            "3: 0 1 0\n"
            "POLYS\n"
            "1: 1 2 3 < c(0.5, 0.5, 0.5, 2.0)\n"
            "END\n",
            encoding="utf-8",
        )
        surface = parse_poly_file(str(p), with_labels=True)
        assert surface.n_triangles() == 1
        assert surface.label_of_triangle(0) == 2

    def test_nonfinite_alpha_raises(self):
        """Non-finite float alpha in c(...) raises ValueError."""
        with pytest.raises(ValueError, match="Non-finite"):
            _label_from_alpha_value(["c(0.5, 0.5, 0.5, nan)"])


class TestOffReader:
    """Tests for .off file parsing."""

    def test_cuboid_off(self):
        """Read cuboid.off and verify vertex/triangle counts."""
        filepath = os.path.join(TEST_INPUTS, "cuboid.off")
        surface = parse_off_file(filepath)
        assert surface.n_vertices() == 8
        # 6 faces * 2 triangles each = 12 triangles (quads are triangulated)
        assert surface.n_triangles() == 12

    def test_cuboid_off_volume(self):
        """Read cuboid.off and verify volume."""
        filepath = os.path.join(TEST_INPUTS, "cuboid.off")
        surface = parse_off_file(filepath)
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        # Cuboid volume should be positive
        assert w000[LABEL_UNASSIGNED].result > 0

    def test_cuboid_with_labels(self):
        """Read cuboid with labels from alpha channel."""
        filepath = os.path.join(TEST_INPUTS, "cuboid-labels.off")
        if not os.path.exists(filepath):
            pytest.skip("cuboid-labels.off not found")
        surface = parse_off_file(filepath, with_labels=True)
        assert surface.n_vertices() >= 8

    def test_cuboid_with_comments(self):
        """Read cuboid with comments in .off file."""
        filepath = os.path.join(TEST_INPUTS, "cuboid-labelsWithComments.off")
        if not os.path.exists(filepath):
            pytest.skip("cuboid-labelsWithComments.off not found")
        surface = parse_off_file(filepath)
        assert surface.n_vertices() >= 8

    def test_is_off_file(self):
        assert is_off_file("test.off")
        assert is_off_file("test.OFF")
        assert not is_off_file("test.poly")
        assert not is_off_file("test.txt")

    def _unit_cube_body(self, vertex_suffix="", w_coord=None):
        verts = [
            (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.0, 1.0, 1.0),
        ]
        if w_coord is not None:
            v_lines = [
                f"{x} {y} {z} {w_coord}{vertex_suffix}" for x, y, z in verts
            ]
        else:
            v_lines = [f"{x} {y} {z}{vertex_suffix}" for x, y, z in verts]
        f_lines = [
            "4 0 3 2 1",
            "4 4 5 6 7",
            "4 0 1 5 4",
            "4 1 2 6 5",
            "4 2 3 7 6",
            "4 3 0 4 7",
        ]
        return "\n".join(v_lines + f_lines) + "\n"

    @pytest.mark.parametrize(
        "header,suffix,w_coord,expected_vol",
        [
            ("COFF\n8 6 12", " 255 0 0 255", None, 1.0),
            ("NOFF\n8 6 12", " 0 0 1", None, 1.0),
            ("STOFF\n8 6 12", " 0.5 0.5", None, 1.0),
            ("4OFF\n8 6 12", "", 2.0, 0.125),
            ("OFF 8 6 12", "", None, 1.0),
        ],
    )
    def test_off_header_variants(self, tmp_path, header, suffix, w_coord, expected_vol):
        """COFF, NOFF, STOFF, 4OFF (w=2.0), and single-line OFF V F E parse cleanly."""
        p = tmp_path / "variant.off"
        p.write_text(f"{header}\n{self._unit_cube_body(suffix, w_coord)}", encoding="utf-8")
        surface = parse_off_file(str(p))
        assert surface.n_vertices() == 8
        assert surface.n_triangles() == 12
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        assert w000[LABEL_UNASSIGNED].result == pytest.approx(expected_vol, rel=1e-6)

    def test_4off_zero_w_raises(self, tmp_path):
        """4OFF with w=0 raises ValueError."""
        p = tmp_path / "zero_w.off"
        p.write_text(
            f"4OFF\n8 6 12\n{self._unit_cube_body(w_coord=0.0)}",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="zero"):
            parse_off_file(str(p))

    @pytest.mark.parametrize(
        "fixture_name",
        [
            "cuboid-truncated.off",
            "cuboid-truncated2.off",
            "cuboid-truncated3.off",
            "cuboid-wrongVertexIndexInFacet.off",
        ],
    )
    def test_malformed_off_fixtures_raise_value_error(self, fixture_name):
        """Truncated and invalid-index OFF fixtures raise ValueError."""
        filepath = os.path.join(TEST_INPUTS, fixture_name)
        with pytest.raises(ValueError):
            parse_off_file(filepath)

    def test_float_rgba_alpha_label(self, tmp_path):
        """Float RGBA facet alpha (e.g. 1.0 0.0 0.0 2.0) parses as integer label 2."""
        p = tmp_path / "float_alpha.off"
        p.write_text(
            "OFF\n"
            "3 1 3\n"
            "0 0 0\n"
            "1 0 0\n"
            "0 1 0\n"
            "3 0 1 2 1.0 0.0 0.0 2.0\n",
            encoding="utf-8",
        )
        surface = parse_off_file(str(p), with_labels=True)
        assert surface.n_triangles() == 1
        assert surface.label_of_triangle(0) == 2


class TestObjReader:
    """Tests for .obj file parsing."""

    def test_box_obj(self):
        """Read box.obj and verify vertex/triangle counts."""
        filepath = os.path.join(TEST_INPUTS, "box.obj")
        surface = parse_obj_file(filepath)
        assert surface.n_vertices() == 8
        assert surface.n_triangles() == 12

    def test_box_obj_volume(self):
        """Read box.obj and verify volume = 24."""
        filepath = os.path.join(TEST_INPUTS, "box.obj")
        surface = parse_obj_file(filepath)
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        assert w000[LABEL_UNASSIGNED].result == pytest.approx(24.0, rel=1e-4)

    def test_is_obj_file(self):
        assert is_obj_file("test.obj")
        assert is_obj_file("test.OBJ")
        assert not is_obj_file("test.poly")
        assert not is_obj_file("test.off")

    def test_inline_comments_on_vertices_and_faces(self, tmp_path):
        """Inline # comments on v and f lines are stripped cleanly."""
        p = tmp_path / "inline_comments.obj"
        p.write_text(
            "v 0 0 0 # v0\n"
            "v 1 0 0 # v1\n"
            "v 1 1 0 # v2\n"
            "v 0 1 0 # v3\n"
            "v 0 0 1 # v4\n"
            "v 1 0 1 # v5\n"
            "v 1 1 1 # v6\n"
            "v 0 1 1 # v7\n"
            "f 1 4 3 2 # bottom\n"
            "f 5 6 7 8 # top\n"
            "f 1 2 6 5 # front\n"
            "f 2 3 7 6 # right\n"
            "f 3 4 8 7 # back\n"
            "f 4 1 5 8 # left\n",
            encoding="utf-8",
        )
        surface = parse_obj_file(str(p))
        assert surface.n_vertices() == 8
        assert surface.n_triangles() == 12
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        assert w000[LABEL_UNASSIGNED].result == pytest.approx(1.0, rel=1e-6)

    @pytest.mark.parametrize(
        "bad_line",
        [
            "f 0 1 2",
            "f 1 2 9",
            "f -9 1 2",
            "v 1.0 2.0",
        ],
    )
    def test_malformed_obj_raises_value_error(self, tmp_path, bad_line):
        """Zero index, out-of-range positive/negative index, and short vertex raise ValueError."""
        p = tmp_path / "bad.obj"
        p.write_text(
            "v 0 0 0\n"
            "v 1 0 0\n"
            "v 0 1 0\n"
            f"{bad_line}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            parse_obj_file(str(p))

    def test_labels_object_directive(self, tmp_path):
        """o directives assign sequential labels when with_labels=True."""
        p = tmp_path / "objects.obj"
        p.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "v 0 0 1\nv 1 0 1\nv 0 1 1\n"
            "o first\n"
            "f 1 2 3\n"
            "o second\n"
            "f 4 5 6\n",
            encoding="utf-8",
        )
        surface = parse_obj_file(str(p), with_labels=True)
        assert surface.label_of_triangle(0) == 0
        assert surface.label_of_triangle(1) == 1

    def test_labels_group_not_overwritten_by_usemtl(self, tmp_path):
        """usemtl inside a g group does not overwrite the group label."""
        p = tmp_path / "g_usemtl.obj"
        p.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "g partA\n"
            "usemtl mat1\n"
            "f 1 2 3\n"
            "usemtl mat2\n"
            "f 1 2 3\n"
            "g partB\n"
            "usemtl mat1\n"
            "f 1 2 3\n",
            encoding="utf-8",
        )
        surface = parse_obj_file(str(p), with_labels=True)
        assert surface.label_of_triangle(0) == 0
        assert surface.label_of_triangle(1) == 0
        assert surface.label_of_triangle(2) == 1

    def test_labels_object_not_overwritten_by_usemtl(self, tmp_path):
        """usemtl inside an o object does not overwrite the object label."""
        p = tmp_path / "o_usemtl.obj"
        p.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "o objA\n"
            "usemtl mat1\n"
            "f 1 2 3\n"
            "usemtl mat2\n"
            "f 1 2 3\n"
            "o objB\n"
            "usemtl mat1\n"
            "f 1 2 3\n",
            encoding="utf-8",
        )
        surface = parse_obj_file(str(p), with_labels=True)
        assert surface.label_of_triangle(0) == 0
        assert surface.label_of_triangle(1) == 0
        assert surface.label_of_triangle(2) == 1

    def test_labels_usemtl_only(self, tmp_path):
        """usemtl assigns labels when no o or g directive is active."""
        p = tmp_path / "usemtl_only.obj"
        p.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
            "usemtl mat1\n"
            "f 1 2 3\n"
            "usemtl mat2\n"
            "f 1 2 3\n",
            encoding="utf-8",
        )
        surface = parse_obj_file(str(p), with_labels=True)
        assert surface.label_of_triangle(0) == 0
        assert surface.label_of_triangle(1) == 1


class TestGlbReader:
    """Tests for .glb file parsing."""

    @pytest.fixture
    def box_glb(self, tmp_path):
        """Create a GLB fixture of the same box via trimesh."""
        trimesh = pytest.importorskip("trimesh")
        vertices = np.array([
            [ 1.0, -1.5,  2.0],
            [-1.0, -1.5,  2.0],
            [ 1.0,  1.5,  2.0],
            [-1.0,  1.5,  2.0],
            [-1.0, -1.5, -2.0],
            [ 1.0, -1.5, -2.0],
            [-1.0,  1.5, -2.0],
            [ 1.0,  1.5, -2.0],
        ])
        faces = np.array([
            [3, 1, 0], [2, 3, 0], [7, 5, 4], [6, 7, 4],
            [2, 7, 6], [3, 2, 6], [1, 4, 5], [0, 1, 5],
            [2, 0, 5], [7, 2, 5], [6, 4, 1], [3, 6, 1],
        ])
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        filepath = str(tmp_path / "box.glb")
        mesh.export(filepath)
        return filepath

    def test_box_glb(self, box_glb):
        """Read GLB box and verify vertex/triangle counts."""
        surface = parse_glb_file(box_glb)
        assert surface.n_vertices() == 8
        assert surface.n_triangles() == 12

    def test_box_glb_volume(self, box_glb):
        """Read GLB box and verify volume = 24."""
        surface = parse_glb_file(box_glb)
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        assert w000[LABEL_UNASSIGNED].result == pytest.approx(24.0, rel=1e-4)

    def test_is_glb_file(self):
        assert is_glb_file("test.glb")
        assert is_glb_file("test.gltf")
        assert is_glb_file("test.GLB")
        assert not is_glb_file("test.obj")
        assert not is_glb_file("test.off")

    def test_transformed_scene_node(self, tmp_path):
        """Scene-graph node scale and translation are applied to geometry."""
        trimesh = pytest.importorskip("trimesh")
        unit_box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        transform = np.diag([2.0, 3.0, 4.0, 1.0])
        transform[:3, 3] = [10.0, -5.0, 3.0]
        scene = trimesh.Scene()
        scene.add_geometry(unit_box, transform=transform)
        filepath = str(tmp_path / "transformed.glb")
        scene.export(filepath)

        surface = parse_glb_file(filepath)
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        w010 = calculate_w010(surface)
        vol = w000[LABEL_UNASSIGNED].result
        centroid = w010[LABEL_UNASSIGNED].result / vol
        assert vol == pytest.approx(24.0, rel=1e-6)
        np.testing.assert_allclose(centroid, [10.0, -5.0, 3.0], atol=1e-6)

    def test_instanced_geometry_scene(self, tmp_path):
        """Multiple scene nodes referencing one mesh produce all instances."""
        trimesh = pytest.importorskip("trimesh")
        unit_box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        filepath = str(tmp_path / "instanced.gltf")
        unit_box.export(filepath)
        with open(filepath, "r", encoding="utf-8") as f:
            gltf = json.load(f)
        gltf["nodes"] = [
            {"mesh": 0, "translation": [-3.0, 0.0, 0.0]},
            {"mesh": 0, "translation": [3.0, 0.0, 0.0]},
        ]
        gltf["scenes"] = [{"nodes": [0, 1]}]
        gltf["scene"] = 0
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(gltf, f)

        surface = parse_glb_file(filepath, with_labels=False)
        assert surface.n_triangles() == 24
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        assert w000[LABEL_UNASSIGNED].result == pytest.approx(2.0, rel=1e-6)

        labeled = parse_glb_file(filepath, with_labels=True)
        labeled.create_vertex_polygon_lookup_table()
        labeled.create_polygon_polygon_lookup_table()
        w000_lab = calculate_w000(labeled)
        w010_lab = calculate_w010(labeled)
        assert set(w000_lab.keys()) == {0, 1}
        assert w000_lab[0].result == pytest.approx(1.0, rel=1e-6)
        assert w000_lab[1].result == pytest.approx(1.0, rel=1e-6)
        centroids = sorted(
            round(float((w010_lab[k].result / w000_lab[k].result)[0]), 5)
            for k in (0, 1)
        )
        assert centroids == [-3.0, 3.0]


class TestStlReader:
    """Tests for .stl file parsing (ASCII and binary)."""

    # Box vertices and faces shared by both ASCII and binary fixtures.
    _vertices = np.array([
        [ 1.0, -1.5,  2.0],
        [-1.0, -1.5,  2.0],
        [ 1.0,  1.5,  2.0],
        [-1.0,  1.5,  2.0],
        [-1.0, -1.5, -2.0],
        [ 1.0, -1.5, -2.0],
        [-1.0,  1.5, -2.0],
        [ 1.0,  1.5, -2.0],
    ])
    _faces = np.array([
        [3, 1, 0], [2, 3, 0], [7, 5, 4], [6, 7, 4],
        [2, 7, 6], [3, 2, 6], [1, 4, 5], [0, 1, 5],
        [2, 0, 5], [7, 2, 5], [6, 4, 1], [3, 6, 1],
    ])

    def _write_ascii_stl(self, filepath):
        """Write a minimal ASCII STL file for a box."""
        verts = self._vertices
        faces = self._faces
        with open(filepath, "w") as f:
            f.write("solid box\n")
            for face in faces:
                v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
                f.write("  facet normal 0 0 0\n")
                f.write("    outer loop\n")
                f.write(f"      vertex {v0[0]} {v0[1]} {v0[2]}\n")
                f.write(f"      vertex {v1[0]} {v1[1]} {v1[2]}\n")
                f.write(f"      vertex {v2[0]} {v2[1]} {v2[2]}\n")
                f.write("    endloop\n")
                f.write("  endfacet\n")
            f.write("endsolid box\n")

    def _write_binary_stl(self, filepath):
        """Write a minimal binary STL file for a box."""
        import struct
        verts = self._vertices
        faces = self._faces
        with open(filepath, "wb") as f:
            f.write(b"\x00" * 80)  # 80-byte header
            f.write(struct.pack("<I", len(faces)))
            for face in faces:
                v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
                f.write(struct.pack("<fff", 0.0, 0.0, 0.0))  # normal
                f.write(struct.pack("<fff", *v0))
                f.write(struct.pack("<fff", *v1))
                f.write(struct.pack("<fff", *v2))
                f.write(struct.pack("<H", 0))  # attribute byte count

    @pytest.fixture
    def ascii_stl(self, tmp_path):
        pytest.importorskip("stl")
        filepath = str(tmp_path / "box_ascii.stl")
        self._write_ascii_stl(filepath)
        return filepath

    @pytest.fixture
    def binary_stl(self, tmp_path):
        pytest.importorskip("stl")
        filepath = str(tmp_path / "box_binary.stl")
        self._write_binary_stl(filepath)
        return filepath

    def test_ascii_stl_counts(self, ascii_stl):
        """Parse ASCII STL and verify vertex/triangle counts after dedup."""
        surface = parse_stl_file(ascii_stl)
        assert surface.n_vertices() == 8
        assert surface.n_triangles() == 12

    def test_ascii_stl_volume(self, ascii_stl):
        """Parse ASCII STL and verify volume = 24."""
        surface = parse_stl_file(ascii_stl)
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        assert w000[LABEL_UNASSIGNED].result == pytest.approx(24.0, rel=1e-4)

    def test_binary_stl_counts(self, binary_stl):
        """Parse binary STL and verify vertex/triangle counts after dedup."""
        surface = parse_stl_file(binary_stl)
        assert surface.n_vertices() == 8
        assert surface.n_triangles() == 12

    def test_binary_stl_volume(self, binary_stl):
        """Parse binary STL and verify volume = 24."""
        surface = parse_stl_file(binary_stl)
        surface.create_vertex_polygon_lookup_table()
        surface.create_polygon_polygon_lookup_table()
        w000 = calculate_w000(surface)
        assert w000[LABEL_UNASSIGNED].result == pytest.approx(24.0, rel=1e-4)

    def test_importerror_without_numpy_stl(self, tmp_path, monkeypatch):
        """ImportError raised with install hint if numpy-stl is missing."""
        import sys
        monkeypatch.setitem(sys.modules, "stl", None)
        with pytest.raises(ImportError, match="numpy-stl"):
            parse_stl_file(str(tmp_path / "dummy.stl"))

    def test_malformed_stl_raises(self, tmp_path):
        """Malformed STL file raises ValueError."""
        pytest.importorskip("stl")
        bad_file = tmp_path / "bad.stl"
        bad_file.write_text("this is not an stl file at all!!!")
        with pytest.raises(ValueError, match="Failed to parse STL file"):
            parse_stl_file(str(bad_file))

    def test_missing_stl_raises_file_not_found(self, tmp_path):
        """Missing STL file preserves FileNotFoundError."""
        pytest.importorskip("stl")
        with pytest.raises(FileNotFoundError):
            parse_stl_file(str(tmp_path / "does_not_exist.stl"))

    def test_stl_accepts_with_labels(self, ascii_stl):
        """parse_stl_file accepts with_labels=True and assigns LABEL_UNASSIGNED."""
        surface = parse_stl_file(ascii_stl, with_labels=True)
        assert surface.n_triangles() == 12
        for i in range(surface.n_triangles()):
            assert surface.label_of_triangle(i) == LABEL_UNASSIGNED

    def test_parse_stl_exported_from_top_level(self):
        """parse_stl_file is accessible from the top-level package."""
        import pykarambola
        assert hasattr(pykarambola, "parse_stl_file")

    def test_is_stl_file(self):
        assert is_stl_file("test.stl")
        assert is_stl_file("test.STL")
        assert not is_stl_file("test.obj")
        assert not is_stl_file("test.off")
