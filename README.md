# pykarambola
<!-- CI badge disabled: GitHub Actions disabled at org level -->
<!-- [![CI](https://github.com/Ishihara-SynthMorph/pykarambola/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishihara-SynthMorph/pykarambola/actions/workflows/ci.yml) -->
[![PyPI version](https://img.shields.io/pypi/v/pykarambola)](https://pypi.org/project/pykarambola/)
[![Python versions](https://img.shields.io/pypi/pyversions/pykarambola)](https://pypi.org/project/pykarambola/)
[![Documentation Status](https://readthedocs.org/projects/pykarambola/badge/?version=latest)](https://pykarambola.readthedocs.io/en/latest/?badge=latest)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)

**pykarambola** computes Minkowski tensors for 3D objects represented as triangulated meshes — a family of shape descriptors rooted in integral geometry that rigorously quantify size, shape, and orientation.

<p align="center">
  <img src="assets/banner.png" alt="pykarambola — Minkowski tensor morphometry of 3D structures" width="75%"/>
</p>

Given a mesh, it returns scalar, vector, and tensor quantities including volume, surface area, integrated mean curvature, and Euler characteristic (the Minkowski functionals), as well as higher-rank tensors that capture anisotropy and preferred orientation independently of coordinate frame.
pykarambola is a Python implementation of [karambola](https://github.com/morphometry/karambola), the reference C++ package for Minkowski tensor computation on 3D triangulated surfaces.
Minkowski tensors are widely applicable to analyzing 3D structures in biomedical imaging, astrophysics, and materials science.
For background, see [Schroder-Turk et al. (2013)](https://doi.org/10.1088/1367-2630/15/8/083028), [Mickel et al. (2013)](https://doi.org/10.1063/1.4774084), and [morphometry.org](https://morphometry.org/).

For interactive use on segmented 3D images, see [napari-pykarambola](https://github.com/Ishihara-SynthMorph/napari-pykarambola), a napari widget built on top of this package.

### End-to-end pipeline: confocal nuclei → segmentation → shape clustering

<table align="center">
  <tr>
    <td align="center"><img src="assets/demo_raw.png" width="220"/><br/><sub>Raw confocal (nuclei channel)</sub></td>
    <td align="center"><img src="assets/demo_segmented.png" width="220"/><br/><sub>Segmented nuclei</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/demo_pca_full.png" width="220"/><br/><sub>PCA — scalars + β + eigvals + trace + msm</sub></td>
    <td align="center"><img src="assets/demo_mesh_full.png" width="220"/><br/><sub>Meshes coloured by cluster</sub></td>
  </tr>
</table>

## New in pykarambola

Compared to the original C++ karambola, this Python port adds:

- **OBJ, GLB, and STL parsers** — read Wavefront OBJ, binary glTF (`.glb`), and STL (ASCII and binary) meshes directly via `parse_stl_file()`, in addition to the original `.poly` and `.off` formats.
- **High-level API** — `minkowski_tensors()` accepts NumPy arrays and returns a plain dict, making it easy to integrate into pipelines without dealing with the lower-level triangulation types.
- **`labels='auto'`** — pass `labels='auto'` to detect connected mesh components automatically and compute tensors for each body separately, without supplying a face-label array.
- **`return_count=True`** — append the number of connected objects to the return value as a `(results, n_objects)` tuple.
- **Derived scalar quantities** — each rank-2 tensor (e.g. `w020`) additionally yields `{name}_beta` (anisotropy index: ratio of smallest to largest eigenvalue magnitude), `{name}_trace` (matrix trace), and `{name}_trace_ratio` (trace divided by the corresponding Minkowski scalar, e.g. `w020_trace_ratio = Tr(w020) / w000`).
  These are pykarambola-specific extensions not present in C++ karambola; they are included in the `compute='all'` preset.
- **Label-image API** — `minkowski_tensors_from_label_image()` extracts surfaces from a 3D integer label image via marching cubes and computes tensors for every label in one call.
- **Scalar-field API** — `minkowski_tensors_from_scalar_field()` extracts sub-voxel isosurfaces directly from continuous 3D scalar fields (segmentation probability maps, signed distance functions, or intensity volumes) without binarizing first.
- **2D Irreducible Minkowski Tensors (Papaya2 port)** — pure NumPy/SciPy port of [papaya2](https://github.com/morphometry/papaya2) providing `imt_polygon()`, `imt_image()`, `imt_label_image()`, `minkowski_map()`, and `imt_pointpattern()` for 2D polygons, grayscale/binary images, 2D label masks, spatial maps, and periodic/open Voronoi tessellations.

## Requirements

- Python ≥ 3.9
- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/)

**Optional:**
- [Cython](https://cython.org/) ≥ 3.0 — compiled C acceleration (prebuilt wheels include the extension; source installs compile it automatically when a C compiler is available; `pip install "pykarambola[accel]"` remains accepted as a no-op compatibility extra)
- [scikit-image](https://scikit-image.org/) — label-image and scalar-field APIs (`pip install "pykarambola[notebooks]"`)
- [trimesh](https://trimesh.org/) — GLB/glTF file support (`pip install "pykarambola[glb]"`)
- [numpy-stl](https://github.com/WoLpH/numpy-stl) — STL file support (`pip install "pykarambola[stl]"`)

## Installation

```bash
pip install pykarambola
```

Prebuilt wheels include the compiled Cython acceleration extension (`pykarambola._accel`); when installing from source, `pip install pykarambola` compiles it automatically if a C compiler is available (falling back to pure Python otherwise). For backwards compatibility, `[accel]` remains accepted as a no-op extra:

```bash
pip install "pykarambola[accel]"
```

For development (includes pytest and scikit-image):

```bash
pip install "pykarambola[dev]"
```

To run the example notebooks (includes scikit-image and tifffile):

```bash
pip install "pykarambola[notebooks]"
```

GLB/glTF support requires [trimesh](https://trimesh.org/):

```bash
pip install "pykarambola[glb]"
```

STL support requires [numpy-stl](https://github.com/WoLpH/numpy-stl):

```bash
pip install "pykarambola[stl]"
```

You can combine extras in a single install:

```bash
pip install "pykarambola[dev,glb,stl,notebooks]"
```

## High-level API

### From NumPy arrays

`minkowski_tensors()` is the main entry point. Pass vertices and faces as NumPy arrays and get back a plain dict:

```python
import pykarambola as pk

result = pk.minkowski_tensors(
    verts,   # (V, 3) float64 array of vertex positions
    faces,   # (F, 3) int64 array of vertex indices
)

print(result["w000"])   # volume
print(result["w100"])   # surface area
print(result["w200"])   # integrated mean curvature
print(result["w300"])   # Euler characteristic
print(result["w020"])   # 3×3 Minkowski tensor
print(result["w020_eigvals"])   # eigenvalues of w020
print(result["w020_eigvecs"])   # eigenvectors of w020 (columns)
```

Control which quantities are computed with the `compute` argument:

```python
# default: 14 standard tensors + eigensystems for rank-2 tensors
result = pk.minkowski_tensors(verts, faces, compute="standard")

# include higher-order tensors (w103, w104) and spherical Minkowski metrics
result = pk.minkowski_tensors(verts, faces, compute="all")

# compute only specific quantities
result = pk.minkowski_tensors(verts, faces, compute=["w000", "w100", "w020"])
```

If the mesh has boundary edges (open surface), `w000` and `w020` are set to `NaN` and a `UserWarning` is emitted. Non-manifold meshes also emit a `UserWarning` but are otherwise computed.

### From a 3D label image

`minkowski_tensors_from_label_image()` takes a 3D integer array, runs marching cubes on each label, and returns a dict of results keyed by label value. Requires [scikit-image](https://scikit-image.org/).

```python
import numpy as np
import pykarambola as pk

label_image = np.zeros((64, 64, 64), dtype=int)
label_image[10:40, 10:40, 10:40] = 1
label_image[40:60, 40:60, 40:60] = 2

result = pk.minkowski_tensors_from_label_image(
    label_image,
    spacing=(0.5, 0.5, 0.5),   # voxel size in physical units
    center="centroid_mesh",     # shift tensors to per-label centroid
)

print(result[1]["w000"])   # volume of label 1
print(result[2]["w100"])   # surface area of label 2
```

By default a 1-voxel zero border is added before running marching cubes (`pad=True`), so objects touching the array boundary produce closed surfaces. Pass `pad=False` to skip this.

The `center` argument controls the reference point for position-dependent tensors:

| Value | Behaviour |
|-------|-----------|
| `None` (default for mesh API) | Use the array origin `(0, 0, 0)` |
| `'centroid_mesh'` (default for image/field APIs) | Shift each object to its volume-weighted centre of mass |
| `'centroid_voxel'` | Use the mean voxel coordinate (label-image API only) |
| `'reference_centroid'` | Reproduce the C++ karambola `--reference_centroid` flag |
| `(3,)` array | Apply an explicit fixed shift |

### From a 3D scalar field (probability maps, SDFs)

`minkowski_tensors_from_scalar_field()` runs marching cubes directly on a continuous 3D scalar field at a specified `level`, preserving sub-voxel boundary interpolation instead of thresholding to a binary mask first. Requires [scikit-image](https://scikit-image.org/).

```python
import pykarambola as pk

# Continuous segmentation probability map (interior > 0.5)
result = pk.minkowski_tensors_from_scalar_field(
    prob_image,
    level=0.5,
    spacing=(0.5, 0.5, 0.5),
)

# Signed distance function (interior < 0.0)
result = pk.minkowski_tensors_from_scalar_field(
    sdf,
    level=0.0,
    interior="below",
)

# Multiple disconnected objects in one field
results, meshes = pk.minkowski_tensors_from_scalar_field(
    prob_image,
    level=0.5,
    autolabel=True,
    return_meshes=True,
)
```

By default `interior="above"` treats `field > level` as solid; pass `interior="below"` for standard signed distance functions (`field < 0` inside). A 1-voxel exterior border is added by default (`pad=True`, with an automatic exterior value or explicit `pad_value`) so boundary-touching objects produce closed surfaces.

> **Calibration caveat for probability images:** Sub-voxel accuracy gains over thresholding + `minkowski_tensors_from_label_image()` require a well-calibrated probability gradient near the boundary (transitioning smoothly over 2–3 voxels). Networks that saturate sharply to 0 and 1 behave like binary masks and yield little geometric improvement.

### Multi-label meshes

Pass per-face integer labels to compute tensors for multiple bodies in a single mesh:

```python
result = pk.minkowski_tensors(verts, faces, labels=face_labels)
# result is dict[int, dict]
print(result[1]["w000"])
print(result[2]["w000"])
```

Or let pykarambola detect connected components automatically:

```python
result = pk.minkowski_tensors(verts, faces, labels="auto")
# bodies are numbered 1, 2, … by connected component
print(result[1]["w000"])
```

### 2D Irreducible Minkowski Tensors (Papaya2 port)

For 2D polygons, grayscale/binary images, 2D label masks, and point patterns, pykarambola includes a pure NumPy/SciPy port of [papaya2](https://github.com/morphometry/papaya2) (`pykarambola.imt2d`), validated to machine precision against C++ papaya2 (see [`tests/notebooks/papaya2_pykarambola_validation.ipynb`](tests/notebooks/papaya2_pykarambola_validation.ipynb)):

```python
import numpy as np
import pykarambola as pk

# 1. Closed 2D polygon (CCW vertices)
poly = pk.imt_polygon([[0, 0], [3, 0], [3, 1], [0, 1]])
print(poly["area"], poly["perimeter"], poly["w102_beta"], poly["q"][2])

# 2. 2D grayscale or binary image — (row, col) with spacing=(sy, sx) by default;
#    pass xy_order=True for papaya2's native (x, y) convention
res = pk.imt_image(image, threshold=0.5, spacing=(1.0, 1.0), boundary=0.0)

# 3. 2D integer or boolean label image (single-pass vectorized or cropped, optional autolabel=True)
per_obj = pk.imt_label_image(mask, autolabel=True, connectivity=1)
cols = pk.imt_label_image(mask, return_format="arrays", smooth="gaussian", n_jobs=1)

# 4. Per-pixel Minkowski map (sums directly to res["psi"][s])
psi2_map = pk.minkowski_map(image, threshold=0.5, s=2, boundary=0.0)

# 5. Periodic, open, ROI-clipped, or weighted Laguerre 2D Voronoi tessellation
vor = pk.imt_pointpattern(seeds, box=(10.0, 10.0), neighbor_orders=(2, 6))

# 6. Multi-scale Euclidean SDF & intensity-quantile filtrations
sdf_ml = pk.imt_sdf_filtration(mask, summarize=True, return_format="arrays")
q_filt = pk.imt_quantile_filtration(image, mask=mask > 0, summarize=True)

# 7. Tissue spatial order, equivariant Voronoi/Laguerre GNN & cross-compartment pairing
order_field = pk.orientational_order_field(image, threshold=0.5, s=2, sigma=5.0)
gnn = pk.tissue_gnn_features(seeds, roi=roi_poly, weights=cell_radii**2, max_s=6)
paired = pk.cross_compartment_invariants(nuclei_labels, cell_labels, spacing=(1.0, 1.0))

# 8. 2.5D (Z, Y, X) slice profiles, (T, Y, X) time-series kinematics & optional PyTorch loss
z_cols = pk.imt_stack_2d(stack_3d, spacing=(2.0, 0.5, 0.5), return_format="arrays")
t_cols = pk.imt_timeseries(movie_3d, dt=0.5, return_format="arrays")
# Optional (requires `pip install pykarambola[torch]`):
# from pykarambola.imt2d_torch import imt_image_torch, imt_polygon_torch, imt_shape_loss_torch

# 9. Continuous multi-scale gradient-harmonic 2D IMTs (coarea formula, threshold-free;
#    sigma / sigmas are in physical units matching spacing)
g_map = pk.imt_gradient_map(image, sigma=2.0, orders=(2, 3, 4))
g_ms = pk.imt_gradient_multiscale(image, sigmas=(1.0, 2.0, 4.0, 8.0), mask=mask > 0)
g_lbl = pk.imt_gradient_label_image(image, mask, sigmas=(1.0, 2.0, 4.0, 8.0), return_format="arrays")
```

Each IMT function returns `area`, `perimeter`, `isoper` ($4\pi A / P^2$), `w102_beta` ($\beta_1^{0,2} = (1 - q_2)/(1 + q_2)$, matching 3D `w102_beta` and papaya2's `beta102`), complex moments `psi[0..max_s]`, and rotation-invariant magnitudes `q[0..max_s]` by default (`compute='imt'`). Pass `compute='all'` (or presets `'topology'`, `'moments'`, `'curvature'`, `'bispectrum'`, or an explicit list of names) to also compute 2D topology (`euler`, `w200`, `num_components`, `num_holes`), position-weighted 2D tensors (`w010..w220`, `w102`, eigensystems, `*_beta`, `*_trace`, `*_trace_ratio`, centroid offsets, principal-axis alignment), absolute-curvature-weighted IMTs (`psi_curv`, `q_curv`, `total_abs_curvature`, `ruffling_index`), and the selective $O(\text{max\_s})$ IMT bispectrum & chirality invariants (`bispectrum`, `bispectrum_even_odd`, `bispectrum_centroid`, `bispectrum_curv`, `bispectrum_w020`, `chirality`, `chirality_index`). For large multi-label segmentation masks, `imt_label_image()` uses a fast single-pass `np.bincount` marching-squares path and supports `return_format='arrays'` (`dict[str, 1D ndarray]`) or `'table'` (structured NumPy array), `boundary='periodic'` (including periodic `autolabel=True`), `smooth='gaussian' | 'sdf'` contour anti-aliasing, and `n_jobs` parallelism.

`minkowski_map()` computes the **spatially resolved Minkowski map** — a 2D complex array storing the local boundary contribution $\psi_s$ in each $2 \times 2$ pixel neighborhood (with $s = 0$ giving local contour length and $s \ge 2$ encoding local $s$-fold boundary orientation and anisotropy). By additivity, summing `minkowski_map(..., s=s)` over the entire image equals `imt_image(...)["psi"][s]`; smoothing with `orientational_order_field()` yields coarse-grained nematic/hexatic order parameters $Q_s(x, y; \sigma)$ and local director angles across tissues. Multi-scale morphology, Cell Painting, and live-cell / volumetric workflows are supported via `imt_sdf_filtration()` (Steiner non-convexity residuals, erosion spectrum, and persistent Euler Characteristic Curves), `imt_quantile_filtration()`, threshold-free coarea-formula gradient-harmonic IMTs (`imt_gradient_map()`, `imt_gradient_multiscale()`, `imt_gradient_label_image()` with physical-unit scales `sigma`/`sigmas` matching `spacing`, returning per-scale $q_s$, `w102_beta`, cross-order phase alignment `align_2_4`, and cross-scale orientation `coherence`), convex-ROI and weighted Laguerre extensions in `imt_pointpattern()` / `tissue_order_parameters()` / `tissue_gnn_features()`, `cross_compartment_invariants()`, `imt_stack_2d()`, `imt_timeseries()` ($\pi$-periodic unwrapped orientation velocities $\dot{\alpha}_2(t)$ and shape rates $\dot{q}_s(t)$), and the strictly optional PyTorch module `pykarambola.imt2d_torch` (`pip install pykarambola[torch]`).

## Example notebooks

| Notebook | What it covers |
|----------|----------------|
| [`examples/demo.ipynb`](examples/demo.ipynb) | A hands-on tour of the mesh API: passing vertices and faces as NumPy arrays, supplying per-face labels or using `labels='auto'` to separate connected bodies, retrieving the object count with `return_count`, and computing derived scalars (`_beta`, `_trace`, `_trace_ratio`) |
| [`examples/segmentation_workflow.ipynb`](examples/segmentation_workflow.ipynb) | End-to-end pipeline: confocal stack → segmentation → Minkowski tensors → PCA + clustering |
| [`examples/multilabel_image_workflow.ipynb`](examples/multilabel_image_workflow.ipynb) | Working with 3D segmentation images: measures whole-cell morphology from a single label, compares nucleus and cell body separately using two labels, and runs per-nuclear object anisotropy analysis across three connected components from a real AllenCell hiPSC dataset |
| [`examples/scalar_field_demo.ipynb`](examples/scalar_field_demo.ipynb) | Scalar-field API walkthrough: compares Minkowski scalars on a low-resolution binary 3D sphere against a Gaussian-filtered scalar field (`skimage.filters.gaussian`) and a continuous SDF on the same voxel grid |
| [`examples/minkowski_additivity.ipynb`](examples/minkowski_additivity.ipynb) | How the `center` parameter affects additivity of Minkowski tensors; when per-body vs. global centering matters |
| [`examples/parallel_processing.ipynb`](examples/parallel_processing.ipynb) | Parallel tensor computation with `joblib`: sequential baseline, multi-core speedup, keyword arguments, and processing mesh files in bulk |

## File I/O

pykarambola can read five mesh formats. The parsers return a `Triangulation` object that can be passed directly to `minkowski_tensors()`.

```python
surface = pk.parse_poly_file("my_surface.poly")   # karambola native
surface = pk.parse_off_file("my_surface.off")     # Object File Format
surface = pk.parse_obj_file("my_surface.obj")     # Wavefront OBJ  (new)
surface = pk.parse_glb_file("my_surface.glb")     # binary glTF    (new, requires trimesh)
surface = pk.parse_stl_file("my_surface.stl")     # STL ASCII/binary (new, requires numpy-stl)

result = pk.minkowski_tensors(surface)
```

| Extension | Description |
|-----------|-------------|
| `.poly`   | karambola native format |
| `.off`    | Object File Format |
| `.obj`    | Wavefront OBJ |
| `.glb`    | GL Transmission Format (binary glTF) — requires `trimesh` |
| `.stl`    | STereoLithography (ASCII and binary) — requires `numpy-stl` |

## Command-line interface

```bash
pykarambola -i <surface_file> --nolabels [options]
# or: python -m pykarambola -i <surface_file> --labels [options]
```

Supported input formats: `.poly`, `.off`, `.obj`, `.glb`/`.gltf`, `.stl`.
Run `pykarambola --help` (or `python -m pykarambola --help`) for the full list of options.

## Computed quantities

All quantities below are returned by `compute='standard'` unless noted `(compute='all')`.

> **Normalization convention.** pykarambola follows the karambola/Hadwiger convention in which
> each Minkowski functional carries a factor of 1/3: `w100` = surface area / 3,
> `w200` = integrated mean curvature / 3, `w300` = 2π χ / 3.
> Recover physical quantities as `A = 3·w100`, `M = 3·w200`, `χ = 3·w300 / (2π)`.
> For full mathematical definitions, discrete formulas, and normalization derivations see
> [`docs/minkowski_tensors.md`](docs/minkowski_tensors.md).

| Name | Type | Description |
|------|------|-------------|
| `w000` | scalar | Volume |
| `w100` | scalar | Surface area / 3 |
| `w200` | scalar | Integrated mean curvature / 3 |
| `w300` | scalar | 2π × Euler characteristic / 3 |
| `w010` | vector | Minkowski vector (volume) |
| `w110` | vector | Minkowski vector (surface) |
| `w210` | vector | Minkowski vector (curvature) |
| `w310` | vector | Minkowski vector (topology) |
| `w020` | rank-2 tensor | Minkowski tensor (volume) |
| `w120` | rank-2 tensor | Minkowski tensor (surface) |
| `w220` | rank-2 tensor | Minkowski tensor (curvature) |
| `w320` | rank-2 tensor | Minkowski tensor (topology) |
| `w102` | rank-2 tensor | Minkowski tensor (surface, normal-normal) |
| `w202` | rank-2 tensor | Minkowski tensor (curvature, normal-normal) |
| `w103` | rank-3 tensor | Higher-order tensor (`compute='all'`) |
| `w104` | rank-4 tensor | Higher-order tensor (`compute='all'`) |
| `w104_eigvals` | array (6 eigenvalues) | Eigenvalues of the `w104` Voigt matrix (`compute='all'`) |
| `msm_ql`, `msm_wl` | arrays | Minkowski structure metrics (spherical, `compute='all'`) |
| `{name}_beta` | scalar | Anisotropy index: min\|λ\| / max\|λ\| for each rank-2 tensor (`compute='all'`) |
| `{name}_trace` | scalar | Trace of each rank-2 tensor matrix (`compute='all'`) |
| `{name}_trace_ratio` | scalar | Trace divided by corresponding Minkowski scalar, e.g. `Tr(w020)/w000` (wX20 family only; `compute='all'`) |

For rank-2 tensors, `{name}_eigvals` (sorted by ascending magnitude $|\lambda_1| \le |\lambda_2| \le |\lambda_3|$) and `{name}_eigvecs` (eigenvectors as columns) are computed by default under `compute='standard'` (and `compute='all'`) when `compute_eigensystems=True`.

## FAQ

**My mesh is not water-tight. What should I do?**

pykarambola will still run on open (non-water-tight) meshes and will emit a `UserWarning` listing the affected labels.
Volume-dependent quantities (`w000`, `w020`) are set to `NaN` for open labels because the divergence theorem requires a closed surface to define volume unambiguously.
All other quantities — surface area (`w100`), curvature integrals (`w200`, `w300`), and their associated vectors and tensors — remain valid and are computed normally.

If you need volume, the recommended fix is to close the surface before calling pykarambola.
Common tools for this are [PyMeshFix](https://github.com/pyvista/pymeshfix) (`pymeshfix.MeshFix(verts, faces).repair()`) and [Open3D](http://www.open3d.org/) (`mesh.fill_holes()`).
Alternatively, if your mesh comes from a 3D label image, use `minkowski_tensors_from_label_image` directly — it always produces closed surfaces via marching cubes and automatically pads the image at boundaries to prevent open surfaces.

**I have point cloud data. Can I use pykarambola?**

Not directly — pykarambola requires a triangulated surface mesh (vertex array + face array), not raw point positions.
You first need to reconstruct a surface from your point cloud.
[Open3D](http://www.open3d.org/) provides two common approaches: Poisson surface reconstruction (`o3d.geometry.TriangleMesh.create_from_point_cloud_poisson`) for smooth, water-tight surfaces, and ball-pivoting (`create_from_point_cloud_ball_pivoting`) for locally faithful but potentially open surfaces.
Once you have a mesh, pass its vertex and face arrays to `minkowski_tensors(verts, faces)` directly.

## Citation

If you use pykarambola in your work, please cite pykarambola and Schröder-Turk group's publication on Minkowski tensors:

> Khurana, Y., & Ishihara, K.
> *pykarambola: Minkowski tensor morphometry of 3D structures.*
> *Bioinformatics Advances*, vbag273 (2026).
> https://doi.org/10.1093/bioadv/vbag273

> Schröder-Turk, G. E., Mickel, W., Kapfer, S. C., Schaller, F. M., Breidenbach, B., Hug, D., & Mecke, K.
> *Minkowski tensors of anisotropic spatial structure.*
> *New Journal of Physics*, 15, 083028 (2013).
> https://doi.org/10.1088/1367-2630/15/8/083028

If you use the 2D Irreducible Minkowski Tensor module (`pykarambola.imt2d`), please also cite papaya2:

> Schaller, F. M., Wagner, J., & Kapfer, S. C.
> *papaya2: 2D Irreducible Minkowski Tensor computation.*
> *Journal of Open Source Software*, 5(54), 2538 (2020).
> https://doi.org/10.21105/joss.02538

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup, Git workflow, versioning, and release instructions.
See [`CHANGELOG.md`](CHANGELOG.md) for a history of changes between versions.

## License

pykarambola is released under the [BSD 3-Clause License](LICENSE).

The authors of [karambola](https://github.com/morphometry/karambola) — Schaller, Kapfer, and Schröder-Turk — kindly agreed to pykarambola being distributed under the BSD 3-Clause License.

The 2D Irreducible Minkowski Tensor module (`pykarambola/imt2d.py`) is ported from [papaya2](https://github.com/morphometry/papaya2) (Sebastian Kapfer, Fabian Schaller, Michael Klatt, and Gerd Schröder-Türk), which is distributed under the Boost Software License 1.0 (BSL-1.0); the full BSL-1.0 notice is preserved in [`pykarambola/imt2d.py`](pykarambola/imt2d.py).
