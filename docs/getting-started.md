# Getting Started

## Requirements

- Python ≥ 3.9
- [NumPy](https://numpy.org/) ≥ 1.22
- [SciPy](https://scipy.org/) ≥ 1.8

**Optional dependencies:**

- [Cython](https://cython.org/) ≥ 3.0 — compiled C acceleration (included in prebuilt wheels; compiled automatically from source when a C compiler is available)
- [scikit-image](https://scikit-image.org/) — 3D label-image API (`minkowski_tensors_from_label_image`)
- [trimesh](https://trimesh.org/) — GLB/glTF file support
- [numpy-stl](https://github.com/WoLpH/numpy-stl) — STL file support

## Installation

Install the base package from PyPI:

```bash
pip install pykarambola
```

Install optional extras as needed:

```bash
pip install "pykarambola[dev]"        # pytest and scikit-image
pip install "pykarambola[notebooks]"  # dependencies for running example notebooks
pip install "pykarambola[glb]"        # GLB/glTF support (trimesh)
pip install "pykarambola[stl]"        # STL support (numpy-stl)
pip install "pykarambola[docs]"       # MkDocs documentation toolchain
```

You can combine extras in a single install:

```bash
pip install "pykarambola[dev,glb,stl,notebooks]"
```

## Computing Minkowski tensors

### From NumPy arrays

[`minkowski_tensors()`](api/index.md#pykarambola.api.minkowski_tensors) is the primary entry point. Pass vertices and faces as NumPy arrays to receive a plain `dict`:

```python
import pykarambola as pk

# default: 14 standard tensors + eigensystems for rank-2 tensors
result = pk.minkowski_tensors(verts, faces, compute="standard")

# include higher-order tensors (w103, w104), spherical metrics, and derived scalars
result = pk.minkowski_tensors(verts, faces, compute="all")

# compute only specific quantities
result = pk.minkowski_tensors(verts, faces, compute=["w000", "w100", "w020"])
```

If the mesh has boundary edges (open surface), `w000` and `w020` are set to `NaN` and a `UserWarning` is emitted. Non-manifold meshes also emit a `UserWarning` but are otherwise computed.

### From a 3D label image

[`minkowski_tensors_from_label_image()`](api/index.md#pykarambola.api.minkowski_tensors_from_label_image) takes a 3D integer array, extracts surfaces via marching cubes, and returns a dict keyed by label value (requires `scikit-image`):

```python
import numpy as np
import pykarambola as pk

label_image = np.zeros((64, 64, 64), dtype=int)
label_image[10:40, 10:40, 10:40] = 1
label_image[40:60, 40:60, 40:60] = 2

result = pk.minkowski_tensors_from_label_image(
    label_image,
    spacing=(0.5, 0.5, 0.5),   # voxel size in physical units
    center="centroid_mesh",    # shift tensors to per-label centroid
)

print(result[1]["w000"])   # volume of label 1
print(result[2]["w100"])   # surface area / 3 of label 2
```

By default a 1-voxel zero border is added before running marching cubes (`pad=True`), so objects touching the array boundary produce closed surfaces. Pass `pad=False` to disable padding.

#### Reference center options

The `center` argument controls the reference point for position-dependent tensors:

| Value | Behaviour |
|---|---|
| `None` (default for mesh API) | Use the array origin `(0, 0, 0)` |
| `'centroid_mesh'` (default for label-image API) | Shift each object to its volume-weighted centre of mass |
| `'centroid_voxel'` | Use the mean voxel coordinate (label-image API only) |
| `'reference_centroid'` | Reproduce the C++ karambola `--reference_centroid` flag |
| `(3,)` array | Apply an explicit fixed shift |

### Multi-label meshes

Pass per-face integer labels to compute tensors for multiple bodies in a single mesh:

```python
result = pk.minkowski_tensors(verts, faces, labels=face_labels)
# result is dict[int, dict]
print(result[1]["w000"])
print(result[2]["w000"])
```

Or detect connected components automatically:

```python
result = pk.minkowski_tensors(verts, faces, labels="auto")
# bodies are numbered 1, 2, … by connected component
print(result[1]["w000"])
```

## Reading mesh files

`pykarambola` supports five mesh formats. Each parser returns a [`Triangulation`](api/low_level.md#pykarambola.triangulation.Triangulation) object that can be passed directly to `minkowski_tensors()`:

```python
surface = pk.parse_poly_file("my_surface.poly")   # karambola native
surface = pk.parse_off_file("my_surface.off")     # Object File Format
surface = pk.parse_obj_file("my_surface.obj")     # Wavefront OBJ
surface = pk.parse_glb_file("my_surface.glb")     # binary glTF (requires trimesh)
surface = pk.parse_stl_file("my_surface.stl")     # STL ASCII/binary (requires numpy-stl)

result = pk.minkowski_tensors(surface)
```

## Computed quantities

!!! note "Normalization convention"
    `pykarambola` follows the karambola/Hadwiger convention in which each Minkowski functional carries a factor of $1/3$: `w100` $= A/3$, `w200` $= M/3$, `w300` $= 2\pi\chi/3$.
    Recover physical quantities as $A = 3\,\text{w100}$, $M = 3\,\text{w200}$, $\chi = 3\,\text{w300}/(2\pi)$.
    See the [Minkowski Tensor Reference](minkowski_tensors.md) for complete definitions.

All quantities below are returned by `compute='standard'` unless noted `(compute='all')`:

| Name | Type | Description |
|---|---|---|
| `w000` | scalar | Volume |
| `w100` | scalar | Surface area / 3 |
| `w200` | scalar | Integrated mean curvature / 3 |
| `w300` | scalar | $2\pi \times \text{Euler characteristic} / 3$ |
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
| `w104_eigvals` | array (6 values) | Eigenvalues of the `w104` Voigt matrix (`compute='all'`) |
| `msm_ql`, `msm_wl` | arrays | Minkowski structure metrics (spherical, `compute='all'`) |
| `{name}_beta` | scalar | Anisotropy index $\min|\lambda|/\max|\lambda|$ for rank-2 tensors (`compute='all'`) |
| `{name}_trace` | scalar | Trace of each rank-2 tensor matrix (`compute='all'`) |
| `{name}_trace_ratio` | scalar | Trace divided by corresponding Minkowski scalar, e.g. $\operatorname{Tr}(w_{020})/w_{000}$ (`compute='all'`) |

For rank-2 tensors, `{name}_eigvals` (sorted by ascending magnitude $|\lambda_1| \le |\lambda_2| \le |\lambda_3|$) and `{name}_eigvecs` (eigenvectors as columns) are computed by default when `compute_eigensystems=True`.

## FAQ

### My mesh is not water-tight. What should I do?

`pykarambola` still runs on open (non-water-tight) meshes and emits a `UserWarning` listing the affected labels. Volume-dependent quantities (`w000`, `w020`) are set to `NaN` for open labels because the divergence theorem requires a closed surface to define volume unambiguously. All other quantities — surface area (`w100`), curvature integrals (`w200`, `w300`), and their associated vectors and tensors — remain valid and are computed normally.

If you need volume, close the surface before calling `pykarambola`, for example with [PyMeshFix](https://github.com/pyvista/pymeshfix) (`pymeshfix.MeshFix(verts, faces).repair()`) or [Open3D](http://www.open3d.org/) (`mesh.fill_holes()`). If your mesh comes from a 3D label image, use `minkowski_tensors_from_label_image()` directly — it always produces closed surfaces via marching cubes with automatic boundary padding.

### I have point cloud data. Can I use pykarambola?

Not directly — `pykarambola` requires a triangulated surface mesh (vertices + faces), not raw point positions. Reconstruct a surface first using a tool such as [Open3D](http://www.open3d.org/) (`create_from_point_cloud_poisson` for smooth water-tight surfaces, or `create_from_point_cloud_ball_pivoting`), then pass the resulting vertex and face arrays to `minkowski_tensors(verts, faces)`.
