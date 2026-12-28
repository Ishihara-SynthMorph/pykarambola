# Changelog

All notable changes to this project will be documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Version numbers follow [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Added
- `minkowski_tensors_from_scalar_field(field, level, ...)` computes Minkowski
  tensors directly on an isosurface extracted from a continuous 3D scalar field
  (e.g. segmentation probability maps with `level=0.5`, signed distance
  functions with `level=0.0, interior='below'`, or intensity volumes),
  preserving sub-voxel boundary interpolation instead of thresholding to a
  binary mask first. Supports `interior='above' | 'below'`, `autolabel`,
  exterior `pad` / `pad_value`, `return_count`, and `return_meshes`. (#143)
- `examples/scalar_field_demo.ipynb` demonstrating `minkowski_tensors_from_scalar_field()`
  on a low-resolution binary sphere compared against a Gaussian-filtered scalar field
  (`skimage.filters.gaussian`) and a continuous SDF against analytical sphere values. (#179)
- `pykarambola.invariants` module for computing rotational invariants from Minkowski tensors (#102)
  - `compute_invariants(tensors_dict, max_degree, symmetry, deduplicate_scalars)` builds polynomial invariants up to degree 3 from any combination of rank-0/1/2 tensors (not limited to the 14 standard Minkowski tensors)
  - `decompose_all(tensors_dict)` decomposes tensors into irreducible representations (trace/traceless split for rank-2)
  - `filter_by_degree(invs, degree)` selects invariants of one or more polynomial degrees (1, 2, or 3) across all symmetry groups
  - Symmetry groups: `O3` (true scalars), `SO3` (adds pseudo-scalars), `SO2` (z-rotation), and `O2` (z-rotation + xy-plane reflections, omitting 2D pseudo-scalars `wed1_`/`wed2_`/`tp_im_`)
  - Linearly dependent scalars are deduplicated automatically (e.g. `Tr(w102) = w100`, so `Tr(w102)/3 = w100/3`); non-tensor keys (`*_eigvals`/`*_eigvecs`, `msm_ql`/`msm_wl`) are dropped with a warning, and key collisions raise `ValueError`
- **2D Irreducible Minkowski Tensors (`pykarambola.imt2d`)** — pure NumPy/SciPy port of [papaya2](https://github.com/morphometry/papaya2), validated to machine precision against C++ papaya2 (`tests/notebooks/papaya2_pykarambola_validation.ipynb`). (#178)
  - `imt_polygon()`: 2D IMTs for simple polygons (`area`, `perimeter`, `w102_beta`, `isoper`, `psi`, `q`), with optional `ensure_ccw=True` winding normalization.
  - `imt_image()`: vectorized interpolated and regular 2D marching squares with scalar or 1D multi-threshold sweeps, physical pixel `spacing`, constant/`'periodic'`/`None` boundary conditions, and bioimage `(row, col)` convention by default (`xy_order=True` for bit-exact papaya2 `(x, y)` phase parity).
  - `imt_label_image()`: per-label 2D IMTs on integer or boolean label images via $O(HW)$ tight bounding-box cropping, with optional `autolabel=True` (4- or 8-connectivity).
  - `minkowski_map()`: spatially resolved per-$2 \times 2$-cell complex $\psi_s$ maps that sum directly to `imt_image()["psi"][s]`.
  - `imt_pointpattern()`: open and periodic (3×3 ghost-seed tiled) 2D Voronoi tessellation IMTs.

### Performance
- Per-component mesh extraction in `minkowski_tensors`
  (`center='centroid_mesh', center_per_label=True`),
  `minkowski_tensors_from_label_image(..., autolabel=True, return_meshes=True)`,
  and `minkowski_tensors_from_scalar_field(..., autolabel=True, return_meshes=True)`
  now groups faces in a single stable sort pass and remaps vertex indices via
  `np.searchsorted`, reducing scaling from O(K × (V + F)) to O((V + F) log V)
  for meshes with K components, and avoids a duplicate component-labeling pass
  in `minkowski_tensors_from_label_image`. (#180)

### Fixed
- `minkowski_tensors()`, `minkowski_tensors_from_label_image()`, and
  `minkowski_tensors_from_scalar_field()` now validate `compute`,
  `compute_eigensystems`, `msm_max_l`, and `center` (including rejecting
  non-finite or complex `(3,)` center coordinates) upfront before returning
  empty results on empty inputs. (#180, #179)
- `_label_mesh_components()` now renumbers component labels contiguously from
  `1..K` even when face vertex indices contain unreferenced gaps. (#179)
- `minkowski_tensors_from_scalar_field()` now uses a scale-aware automatic
  exterior padding fallback (`max(1.0, abs(level) * 1e-6)`) so `pad_value=None`
  remains strictly on the exterior side even for large `|level| >= 2**53`. (#179)

---

## [0.7.1] - 2026-12-07

### Added
- Console script entry point `pykarambola` (`[project.scripts]`) alongside `python -m pykarambola`. (#189)
- `.stl` mesh input support and case-insensitive file extension handling in the CLI. (#188)
- Tag-triggered (`v*`) PyPI release workflow (`.github/workflows/publish.yml`) building sdists and multi-platform wheels via `cibuildwheel` and PyPI Trusted Publishing. (#189)

### Changed
- Moved `cython>=3.0` into `[build-system].requires` so the Cython acceleration extension (`pykarambola._accel`) compiles automatically from source when a C compiler is available (falling back to pure Python unless `PYKARAMBOLA_REQUIRE_ACCEL=1`); `[accel]` is retained as an empty backwards-compatibility extra. (#189)
- Expanded CI matrix in `.github/workflows/ci.yml` to Python 3.9–3.13 with `pip install ".[dev,glb,stl]"` and hardened Slack notification JSON escaping. (#189)
- Vectorized multi-label accumulation across Minkowski functionals and spherical Minkowski metrics via `np.bincount`. (#186)

### Fixed
- Fixed `_wigner3j` parity selection rule (`m1 == m2 == m3 == 0` with odd `j1 + j2 + j3`) in log-gamma (`math.lgamma`) space, moved the odd-`l` antisymmetry shortcut into `SphericalMinkowskis.wl`, and added zero-area guards. (#186)
- Fixed `Triangulation.change_pos_of_vertex` geometry recomputation, degenerate/fold angle edge cases, non-finite matrix guards in `calculate_eigensystem`, `check_surface` orientation/manifoldness checks, and Cython `_accel` open-addressing hash-table safety. (#186)
- Fixed CLI argument and `--reference-centroid` prerequisite validation, `write_sphmink_file` `#name` header alignment, UTF-8 file I/O encoding, and `.glb`/`.stl`/`.obj`/`.off`/`.poly` parser edge cases. (#188)

### Documentation
- Updated `README.md`, `CONTRIBUTING.md`, `docs/minkowski_tensors.md`, `CITATION.cff` (`v0.7.0`), `CHANGELOG.md`, and example notebooks (`demo.ipynb`, `minkowski_additivity.ipynb`) for CLI usage, `.stl` support, automatic Cython builds, `w104_eigvals`, ascending-magnitude eigensystem sorting, Wigner 3j selection rules, and `center` defaults. (#190)

---

## [0.7.0] - 2026-10-19

### Added
- `minkowski_tensors_from_label_image(..., return_meshes=True)` returns the
  per-label meshes already produced internally by `marching_cubes`,
  avoiding a duplicate marching-cubes pass for downstream visualization.
  New helper `combine_label_meshes()` concatenates per-label meshes into a
  single mesh suitable for `napari.Viewer.add_surface`. (#175)

### Performance
- `minkowski_tensors_from_label_image(..., autolabel=True)` now crops the
  binary mask to the global bounding box of all non-zero voxels (padded by
  1 voxel) before calling `marching_cubes`, instead of operating on the
  full padded image. (#173)
  The `autolabel=False` path is unaffected by this change: it has cropped
  each label to its own per-label bounding box since #156.

---

## [0.6.1] - 2026-09-17

### Documentation
- Citation updated to the published journal article — Khurana & Ishihara, *Bioinformatics Advances*, vbag273 (2026), doi:10.1093/bioadv/vbag273 — replacing the bioRxiv preprint reference in `CITATION.cff` and `README.md`. The M2 (bioRxiv submission) and M3 (journal submission) milestones are now closed.

---

## [0.6.0] - 2026-08-01

### Added
- `msm_max_l` parameter on `minkowski_tensors` and `minkowski_tensors_from_label_image` (default 8, matching C++ karambola) to control the maximum spherical harmonic order for MSM. Output arrays `msm_ql`/`msm_wl` have shape `(msm_max_l + 1,)`. The `--msm-max-l` flag exposes this option on the CLI.

### Performance
- `minkowski_tensors_from_label_image` now pre-computes per-label bounding boxes via `skimage.measure.regionprops` (one O(image_size) pass) and crops the image to each object's bounding box before calling `marching_cubes`. This eliminates the previous O(N_labels × image_size) cost and yields a ~13× wall-time speedup on a representative 77×576×576 image with 4334 labels (from ~10 min to ~0.7 min). (#156)
- `_get_open_and_nonmanifold` (called once per `minkowski_tensors` invocation) now uses a vectorized NumPy fan-traversal: the per-vertex loop replaces ~5 Python method calls per edge step with a pre-built `entry_succ` array and a local dict lookup, eliminating generator overhead. This reduces the non-manifold check from ~2.7 ms/label to sub-millisecond on typical nuclei. (#158)

---

## [0.5.1] - 2026-06-14

### Changed
- License changed from GPL-3.0-or-later to BSD-3-Clause, with the consent of the karambola authors (Schaller, Kapfer, Schröder-Turk). (#146)

---

## [0.5.0] - 2026-05-27

### Added
- `w104_eigvals`: the 6 eigenvalues of the W₁⁰⁴ rank-4 tensor's 6×6 Voigt matrix (computed via `np.linalg.eigh`), added to the `minkowski_tensors` output dict alongside `w104`. Directly comparable to karambola's `w104_eigval` file output. (#130)

---

## [0.4.0] - 2026-05-11

### Added
- `parse_stl_file()`: load ASCII and binary STL files directly into a `Triangulation`, enabling `minkowski_tensors()` to accept STL meshes without manual parsing. Vertex deduplication is performed automatically. Requires the optional `numpy-stl` extra (`pip install "pykarambola[stl]"`). (#119)

---

## [0.3.0] - 2026-04-30

### Added
- `minkowski_tensors` now accepts a `Triangulation` object as its first argument; `faces` may be omitted. Works with objects returned by all four parsers (`parse_obj_file`, `parse_off_file`, `parse_poly_file`, `parse_glb_file`). Labels embedded in the triangulation are extracted automatically when they carry meaningful per-body information. (#90)
- `pad=True` parameter in `minkowski_tensors_from_label_image`: applies a 1-voxel zero-padding on all six faces before calling `marching_cubes`, ensuring that objects touching the array boundary produce closed (non-open) surfaces. Vertex coordinates and `centroid_voxel` computations are corrected for the offset. Set `pad=False` to restore prior behaviour. (#99)

### Changed
- `minkowski_tensors` now emits a `UserWarning` for **open surfaces** (meshes with boundary edges) and sets `w000` and `w020` to `NaN` for the affected labels, matching C++ karambola's behaviour. (#94)
- `minkowski_tensors` now emits a `UserWarning` for **non-manifold meshes** (more permissive than the C++ CLI, which aborts). (#94)
- `minkowski_tensors_from_label_image` now pads the label image with a 1-voxel zero border by default (`pad=True`). Callers whose inputs already include padding, or who intentionally want open surfaces at the boundary, should pass `pad=False` to restore prior behaviour. (#99)
- Dependency lower bounds added: `numpy>=1.22`, `scipy>=1.8`; `scikit-image>=0.19` in the `dev` and `notebooks` extras; `numpy<2.0` upper bound added to the `[build-system]` requires. (#64)

### Fixed
- `np.asarray` calls for `labels` and face-index arrays now specify `dtype=np.int64` explicitly, preventing silent coercion when callers pass float-dtype label arrays. (#64)

### Documentation
- Added `Examples` sections to `parse_obj_file`, `parse_off_file`, `parse_poly_file`, and `parse_glb_file` docstrings (numpydoc conformance). (#64)
- Added `Notes` section to `calculate_eigensystem` clarifying its role relative to the high-level API. (#64)
- Improved error message in `parse_poly_file` to report the actual token count when vertex coordinates are missing. (#64)
- README and manuscript: documented `labels='auto'`, `return_count`, `_beta`/`_trace`/`_trace_ratio` derived quantities, `compute_eigensystems`, and `center_per_label` — all previously undocumented. Added `labels='auto'` code example, `center` argument reference table, quantities-table preset annotation, and CLI `--help` note. (#95)

---

## [0.2.0] - 2026-03-19

### Added
- `compute_eigensystems=False` parameter in `minkowski_tensors` and `minkowski_tensors_from_label_image`: skips eigendecomposition for rank-2 tensors (`*_eigvals` / `*_eigvecs` keys are omitted), reducing runtime for batch jobs that do not need eigensystems (#51)
- `{name}_beta` anisotropy index (ratio of smallest to largest eigenvalue magnitude) for each rank-2 tensor (#1)
- `{name}_trace` (matrix trace) and `{name}_trace_ratio` (trace divided by the corresponding Minkowski scalar, e.g. `Tr(w020)/w000`) for each rank-2 tensor; `_trace_ratio` is defined only for the wX20 family (#2)
- `center='centroid_mesh'` option in `minkowski_tensors` (volume-weighted center of mass via divergence theorem), consistent with the existing option in `minkowski_tensors_from_label_image` (#73)
- `center_per_label=True` boolean parameter in both `minkowski_tensors` and `minkowski_tensors_from_label_image` to control whether the centroid is computed independently per label (`True`, default) or from the full mesh (`False`) (#73)
- `return_count=False` flag in both `minkowski_tensors` and `minkowski_tensors_from_label_image`; when `True`, returns `(results, n_objects)` where `n_objects` is the total number of connected components (#80)
- `labels='auto'` option in `minkowski_tensors()` to automatically detect connected mesh components and return results keyed by 1-based component index (#80)
- `autolabel=False` parameter in `minkowski_tensors_from_label_image()`: when `True`, treats the label image as binary, builds one mesh from all non-zero voxels, and detects connected components automatically (#80)

### Changed
- All API symbols and documentation renamed from "Minkowski functionals" to "Minkowski tensors" throughout the codebase (#3)
- Eigenvalues and eigenvectors are now sorted by ascending eigenvalue magnitude, matching C++ karambola behaviour (#59)
- `minkowski_tensors_from_label_image` now uses `gradient_direction='ascent'` in marching cubes and computes centroid references from mesh geometry rather than voxel coordinates (#4)
- `center='centroid'` in `minkowski_tensors` renamed to `center='reference_centroid'` to match the C++ `--reference_centroid` flag (#73)
- Prerequisite scalars and vectors are now skipped in non-centroid mode; only quantities that are actually needed are computed (#47)

### Fixed
- Zero-denominator guards added to `get_ref_vec`, `calculate_w300`, and `calculate_w320` to prevent silent `ZeroDivisionError` on flat, open, or toroidal surfaces (#42, #43, #49)
- Degenerate (zero-area) triangles now emit a `UserWarning` instead of producing spurious normals that corrupt dihedral-angle calculations (#44)
- Unknown names in `compute=[…]` now raise `ValueError` instead of being silently ignored (#45)
- `center` argument now validated for shape `(3,)` before use; invalid shapes raise `ValueError` (#46)
- `minkowski_tensors` return type is now consistently `dict[int, dict]` whenever `labels` is provided, even for a single unique label (#48)
- `minkowski_tensors_from_label_image` now enforces integer dtype on the input array, emitting a `UserWarning` when conversion is required (#52)
- `_EXTRA` derived quantities (`_beta`, `_trace`, `_trace_ratio`) dependency-chain bug fixed: parent tensors are now correctly promoted into `wanted` before computation (#53)

---

## [0.1.0] - 2026-02-25

Initial Python port of [karambola](https://github.com/morphometry/karambola).

### Added

- Core Minkowski tensor compute functions (`calculate_w*`) ported from C++ karambola
- `Triangulation` data structure with precomputed per-face normals, edge lengths, and dihedral angles
- High-level NumPy array API: `minkowski_tensors(verts, faces)` returns a plain dict
- Label-image API: `minkowski_tensors_from_label_image()` runs marching cubes per label and returns results keyed by label value
- Rank-2 tensor eigensystem decomposition (`_eigvals`, `_eigvecs` entries in results)
- File format parsers: `.poly` (karambola native), `.off`, `.obj` (new), `.glb` / binary glTF (new, requires `trimesh`)
- Command-line interface: `python -m pykarambola`
- Optional Cython acceleration (`pip install "pykarambola[accel]"`)
- CI via GitHub Actions: pytest on Ubuntu, macOS, and Windows across Python 3.9, 3.11, and 3.13
- Slack notifications for CI failures on `main` and PR merges
- `pykarambola.__version__` attribute (reads from package metadata at runtime)
- `CONTRIBUTING.md` developer guide covering dev setup, Git workflow, versioning, and release steps
- GitHub Actions workflow to automatically add new issues to the project board

---

[Unreleased]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.7.1...HEAD
[0.7.1]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Ishihara-SynthMorph/pykarambola/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Ishihara-SynthMorph/pykarambola/releases/tag/v0.1.0
