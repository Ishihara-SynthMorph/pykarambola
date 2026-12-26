"""
Tests for the CLI, output writers, and module entry point.
"""

import importlib
import os
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

import pykarambola
from pykarambola import output
from pykarambola.cli import main
from pykarambola.results import CalcOptions

TEST_INPUTS = os.path.join(os.path.dirname(__file__), "fixtures")

# 2x3x4 box vertices and faces
_BOX_VERTS = np.array([
    [ 1.0, -1.5,  2.0],
    [-1.0, -1.5,  2.0],
    [ 1.0,  1.5,  2.0],
    [-1.0,  1.5,  2.0],
    [-1.0, -1.5, -2.0],
    [ 1.0, -1.5, -2.0],
    [-1.0,  1.5, -2.0],
    [ 1.0,  1.5, -2.0],
], dtype=np.float64)

_BOX_FACES = np.array([
    [3, 1, 0], [2, 3, 0], [7, 5, 4], [6, 7, 4],
    [2, 7, 6], [3, 2, 6], [1, 4, 5], [0, 1, 5],
    [2, 0, 5], [7, 2, 5], [6, 4, 1], [3, 6, 1],
], dtype=np.int64)


def _write_poly(path, verts, faces):
    with open(path, "w", encoding="utf-8") as f:
        f.write("POINTS\n")
        for idx, (x, y, z) in enumerate(verts, start=1):
            f.write(f"{idx}: {x} {y} {z}\n")
        f.write("POLYS\n")
        for idx, (a, b, c) in enumerate(faces, start=1):
            f.write(f"{idx}: {a + 1} {b + 1} {c + 1} <\n")
        f.write("END\n")


def _write_off(path, verts, faces):
    with open(path, "w", encoding="utf-8") as f:
        f.write("OFF\n")
        f.write(f"{len(verts)} {len(faces)} 0\n")
        for x, y, z in verts:
            f.write(f"{x} {y} {z}\n")
        for a, b, c in faces:
            f.write(f"3 {a} {b} {c}\n")


def _write_obj(path, verts, faces):
    with open(path, "w", encoding="utf-8") as f:
        for x, y, z in verts:
            f.write(f"v {x} {y} {z}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def _write_ascii_stl(path, verts, faces):
    with open(path, "w", encoding="utf-8") as f:
        f.write("solid box\n")
        for a, b, c in faces:
            f.write("  facet normal 0 0 0\n")
            f.write("    outer loop\n")
            for vi in (a, b, c):
                x, y, z = verts[vi]
                f.write(f"      vertex {x} {y} {z}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid box\n")


def _write_binary_stl(path, verts, faces):
    with open(path, "wb") as f:
        f.write(b"\x00" * 80)
        f.write(struct.pack("<I", len(faces)))
        for a, b, c in faces:
            f.write(struct.pack("<fff", 0.0, 0.0, 0.0))
            for vi in (a, b, c):
                f.write(struct.pack("<fff", *verts[vi]))
            f.write(struct.pack("<H", 0))


def _read_data_rows(filepath):
    rows = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                rows.append(stripped.split())
    return rows


def _parse_matrix_values(filepath):
    rows = _read_data_rows(filepath)
    assert len(rows) == 1
    # label, 9 matrix entries, name, keywords...
    return [float(x) for x in rows[0][1:10]], rows[0][10:]


class TestCliCentroidReference:
    """Verify --reference-centroid auto-enables scalar/vector prerequisites."""

    @pytest.mark.parametrize("mat", ["w020", "w120", "w220", "w320"])
    def test_reference_centroid_single_matrix_matches_full_run(self, tmp_path, mat):
        """--reference-centroid --compute wX20 uses centroid, not origin fallback."""
        shifted_verts = _BOX_VERTS + np.array([5.0, -7.0, 11.0])
        poly_path = str(tmp_path / "shifted_box.poly")
        _write_poly(poly_path, shifted_verts, _BOX_FACES)

        full_dir = tmp_path / "full_centroid"
        main(["-i", poly_path, "-o", str(full_dir), "--nolabels", "--reference-centroid"])
        expected_vals, expected_tail = _parse_matrix_values(full_dir / mat)

        origin_dir = tmp_path / "full_origin"
        main(["-i", poly_path, "-o", str(origin_dir), "--nolabels"])
        origin_vals, _ = _parse_matrix_values(origin_dir / mat)
        assert not np.allclose(expected_vals, origin_vals)

        single_dir = tmp_path / f"single_{mat}"
        main([
            "-i", poly_path, "-o", str(single_dir),
            "--nolabels", "--reference-centroid", "--compute", mat,
        ])
        actual_vals, actual_tail = _parse_matrix_values(single_dir / mat)
        np.testing.assert_allclose(actual_vals, expected_vals, rtol=1e-10, atol=1e-10)
        assert actual_tail == expected_tail
        assert "reference_centroid" in actual_tail

    def test_reference_centroid_force_w020_closed_and_open(self, tmp_path):
        """--reference-centroid --force w020 propagates force to w000 and w010."""
        shifted_verts = _BOX_VERTS + np.array([5.0, -7.0, 11.0])
        poly_path = str(tmp_path / "shifted_box.poly")
        _write_poly(poly_path, shifted_verts, _BOX_FACES)

        full_dir = tmp_path / "full_centroid"
        main(["-i", poly_path, "-o", str(full_dir), "--nolabels", "--reference-centroid"])
        expected_vals, _ = _parse_matrix_values(full_dir / "w020")

        force_only_dir = tmp_path / "force_only"
        main([
            "-i", poly_path, "-o", str(force_only_dir),
            "--nolabels", "--reference-centroid",
            "--compute", "w100", "--force", "w020",
        ])
        actual_vals, actual_tail = _parse_matrix_values(force_only_dir / "w020")
        np.testing.assert_allclose(actual_vals, expected_vals, rtol=1e-10, atol=1e-10)
        assert "reference_centroid" in actual_tail

        # Open surface (drop 1 triangle): forcing w020 must also force w000/w010
        # so w020 computes a finite centroid-referenced tensor rather than NaN.
        open_poly_path = str(tmp_path / "open_shifted_box.poly")
        _write_poly(open_poly_path, shifted_verts, _BOX_FACES[:-1])
        open_dir = tmp_path / "open_force"
        main([
            "-i", open_poly_path, "-o", str(open_dir),
            "--nolabels", "--reference-centroid",
            "--compute", "w020", "--force", "w020",
        ])
        open_rows = _read_data_rows(open_dir / "w020")
        assert len(open_rows) == 1
        assert "ERROR" not in open_rows[0]
        assert "calculation_forced" in open_rows[0]
        assert "reference_centroid" in open_rows[0]


class TestCliInputsAndOutputFolders:
    """Verify STL CLI support and case-insensitive default output folder detection."""

    def test_stl_ascii_and_binary_default_output_folder(self, tmp_path):
        pytest.importorskip("stl")

        ascii_path = tmp_path / "box_ascii.stl"
        _write_ascii_stl(ascii_path, _BOX_VERTS, _BOX_FACES)
        main(["-i", str(ascii_path), "--nolabels"])
        ascii_out = tmp_path / "box_ascii_mink_val" / "w000_w100_w200_w300"
        assert ascii_out.is_file()
        rows = _read_data_rows(ascii_out)
        assert float(rows[0][1]) == pytest.approx(24.0, rel=1e-4)

        binary_path = tmp_path / "box_binary.stl"
        _write_binary_stl(binary_path, _BOX_VERTS, _BOX_FACES)
        main(["-i", str(binary_path), "--nolabels"])
        binary_out = tmp_path / "box_binary_mink_val" / "w000_w100_w200_w300"
        assert binary_out.is_file()
        rows = _read_data_rows(binary_out)
        assert float(rows[0][1]) == pytest.approx(24.0, rel=1e-4)

        # --labels with STL should succeed and assign ALL
        labeled_out = tmp_path / "stl_labels_out"
        main(["-i", str(ascii_path), "-o", str(labeled_out), "--labels"])
        rows = _read_data_rows(labeled_out / "w000_w100_w200_w300")
        assert rows[0][0] == "ALL"
        assert float(rows[0][1]) == pytest.approx(24.0, rel=1e-4)

    @pytest.mark.parametrize("ext", [".OFF", ".OBJ", ".GLB", ".GLTF", ".STL", ".POLY"])
    def test_uppercase_extensions_default_output_folder(self, tmp_path, ext):
        if ext in (".GLB", ".GLTF"):
            trimesh = pytest.importorskip("trimesh")
        if ext == ".STL":
            pytest.importorskip("stl")

        subdir = tmp_path / ext.lstrip(".")
        subdir.mkdir()
        infile = subdir / f"box{ext}"

        if ext == ".OFF":
            _write_off(infile, _BOX_VERTS, _BOX_FACES)
        elif ext == ".OBJ":
            _write_obj(infile, _BOX_VERTS, _BOX_FACES)
        elif ext in (".GLB", ".GLTF"):
            mesh = trimesh.Trimesh(vertices=_BOX_VERTS, faces=_BOX_FACES)
            mesh.export(str(infile), file_type=ext.lstrip(".").lower())
        elif ext == ".STL":
            _write_ascii_stl(infile, _BOX_VERTS, _BOX_FACES)
        elif ext == ".POLY":
            _write_poly(infile, _BOX_VERTS, _BOX_FACES)

        main(["-i", str(infile), "--nolabels"])
        out_file = subdir / "box_mink_val" / "w000_w100_w200_w300"
        assert out_file.is_file()
        rows = _read_data_rows(out_file)
        assert float(rows[0][1]) == pytest.approx(24.0, rel=1e-4)

    def test_unknown_extension_without_output_exits(self, tmp_path):
        unknown = tmp_path / "box.txt"
        _write_poly(unknown, _BOX_VERTS, _BOX_FACES)
        with pytest.raises(SystemExit) as exc:
            main(["-i", str(unknown), "--nolabels"])
        assert exc.value.code == 1


class TestCliValidation:
    """Verify invalid CLI arguments exit cleanly with SystemExit(2)."""

    def test_negative_msm_max_l_exits_2(self):
        poly_path = os.path.join(TEST_INPUTS, "box_a=2_b=3_c=4.poly")
        with pytest.raises(SystemExit) as exc:
            main(["-i", poly_path, "--nolabels", "--msm-max-l", "-1"])
        assert exc.value.code == 2

    def test_invalid_compute_exits_2(self):
        poly_path = os.path.join(TEST_INPUTS, "box_a=2_b=3_c=4.poly")
        with pytest.raises(SystemExit) as exc:
            main(["-i", poly_path, "--nolabels", "--compute", "bogus"])
        assert exc.value.code == 2

    def test_invalid_force_exits_2(self):
        poly_path = os.path.join(TEST_INPUTS, "box_a=2_b=3_c=4.poly")
        with pytest.raises(SystemExit) as exc:
            main(["-i", poly_path, "--nolabels", "--force", "bogus"])
        assert exc.value.code == 2


class TestOutputFormatting:
    """Verify output header version and write_sphmink_file column alignment."""

    @pytest.mark.parametrize("max_l", [4, 8])
    def test_sphmink_header_includes_name_and_matches_row_columns(self, tmp_path, max_l):
        poly_path = os.path.join(TEST_INPUTS, "box_a=2_b=3_c=4.poly")
        out_dir = tmp_path / f"msm_{max_l}"
        main([
            "-i", poly_path, "-o", str(out_dir),
            "--nolabels", "--compute", "msm", "--msm-max-l", str(max_l),
        ])

        msm_file = out_dir / "msm_ql"
        text = msm_file.read_text(encoding="utf-8")
        assert f"# calculated with pykarambola {pykarambola.__version__}" in text
        assert "pykarambola 2.0" not in text

        lines = text.splitlines()
        col_header = next(ln for ln in lines if "#1 label" in ln)
        cols = re.findall(r"#\d+\s+\S+", col_header)
        n_cols = max_l + 1
        expected_total_cols = 3 + 2 * n_cols
        assert len(cols) == expected_total_cols
        assert cols[-2] == f"#{2 + 2 * n_cols} name"
        assert cols[-1] == f"#{3 + 2 * n_cols} Keywords"

        rows = _read_data_rows(msm_file)
        assert len(rows) == 1
        row = rows[0]
        # label (1) + 2*(max_l+1) values + name (1) + at least 2 keywords
        assert row[0] == "ALL"
        assert row[1 + 2 * n_cols] == "msm"
        assert row[2 + 2 * n_cols:] == ["closed", "reference_origin"]

    def test_empty_sphmink_header_includes_name_and_version(self, tmp_path):
        co = CalcOptions()
        co.infilename = "dummy.poly"
        co.outfoldername = str(tmp_path / "empty_msm")
        output.write_sphmink_file(co, {})
        text = (tmp_path / "empty_msm" / "msm_ql").read_text(encoding="utf-8")
        assert f"# calculated with pykarambola {pykarambola.__version__}" in text
        col_header = next(ln for ln in text.splitlines() if "#1 label" in ln)
        cols = re.findall(r"#\d+\s+\S+", col_header)
        assert cols[-2] == "#20 name"
        assert cols[-1] == "#21 Keywords"

    def test_scalar_output_reports_package_version(self, tmp_path):
        poly_path = os.path.join(TEST_INPUTS, "box_a=2_b=3_c=4.poly")
        out_dir = tmp_path / "scalar_ver"
        main(["-i", poly_path, "-o", str(out_dir), "--nolabels", "--compute", "w000"])
        text = (out_dir / "w000_w100_w200_w300").read_text(encoding="utf-8")
        assert f"# calculated with pykarambola {pykarambola.__version__}" in text
        assert "pykarambola 2.0" not in text


class TestMainEntryPoint:
    """Verify __main__.py guards main() under if __name__ == '__main__'."""

    def test_importing_main_module_does_not_run_cli(self):
        mod = importlib.import_module("pykarambola.__main__")
        importlib.reload(mod)

        proc = subprocess.run(
            [sys.executable, "-c", "import pykarambola.__main__"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stderr == ""

    def test_python_m_pykarambola_help(self):
        proc = subprocess.run(
            [sys.executable, "-m", "pykarambola", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert ".stl" in proc.stdout
