# pykarambola

**pykarambola** computes Minkowski tensors for 3D objects represented as triangulated meshes — a family of shape descriptors rooted in integral geometry that rigorously quantify size, shape, and orientation.

<p align="center">
  <img src="assets/banner.png" alt="pykarambola — Minkowski tensor morphometry of 3D structures" width="75%"/>
</p>

Given a mesh, `pykarambola` returns scalar, vector, and tensor quantities including volume, surface area, integrated mean curvature, and Euler characteristic (the Minkowski functionals), as well as higher-rank tensors that capture anisotropy and preferred orientation independently of coordinate frame.

`pykarambola` is a Python implementation of [karambola](https://github.com/morphometry/karambola), the reference C++ package for Minkowski tensor computation on 3D triangulated surfaces. Minkowski tensors are widely applicable to analyzing 3D structures in biomedical imaging, astrophysics, and materials science. For background, see [Schröder-Turk et al. (2013)](https://doi.org/10.1088/1367-2630/15/8/083028), [Mickel et al. (2013)](https://doi.org/10.1063/1.4774084), and [morphometry.org](https://morphometry.org/).

For interactive use on segmented 3D images, see [napari-pykarambola](https://github.com/Ishihara-SynthMorph/napari-pykarambola), a napari widget built on top of this package.

## Quick install

```bash
pip install pykarambola
```

## Quick example

```python
import pykarambola as pk

result = pk.minkowski_tensors(
    verts,   # (V, 3) float64 array of vertex positions
    faces,   # (F, 3) int64 array of vertex indices
)

print(result["w000"])          # volume
print(result["w100"])          # surface area / 3
print(result["w200"])          # integrated mean curvature / 3
print(result["w300"])          # 2π × Euler characteristic / 3
print(result["w020"])          # 3×3 Minkowski tensor
print(result["w020_eigvals"])  # eigenvalues of w020
print(result["w020_eigvecs"])  # eigenvectors of w020 (columns)
```

## End-to-end pipeline

Confocal nuclei → segmentation → Minkowski tensors → shape clustering:

| Raw confocal (nuclei channel) | Segmented nuclei |
| :---: | :---: |
| ![Raw confocal](assets/demo_raw.png){ width="240" } | ![Segmented nuclei](assets/demo_segmented.png){ width="240" } |

| PCA — scalars + β + eigvals + trace + msm | Meshes coloured by cluster |
| :---: | :---: |
| ![PCA plot](assets/demo_pca_full.png){ width="240" } | ![Clustered meshes](assets/demo_mesh_full.png){ width="240" } |

## Key features

- **High-level NumPy & label-image APIs** — pass `(verts, faces)` arrays to `minkowski_tensors()` or a 3D integer label array directly to `minkowski_tensors_from_label_image()`.
- **Multi-label & automatic component detection** — pass per-face labels or `labels="auto"` to separate connected components automatically.
- **Five mesh formats** — read `.poly`, `.off`, `.obj`, `.glb`/`.gltf`, and `.stl` (ASCII and binary).
- **Cython acceleration** — prebuilt wheels ship with a compiled C extension (`pykarambola._accel`), with automatic pure-Python fallback.
- **Derived scalar descriptors** — anisotropy index (`_beta`), matrix trace (`_trace`), and normalized trace ratio (`_trace_ratio`) for rank-2 tensors.

## Where to go next

- **[Getting Started](getting-started.md)** — installation extras, mesh & label-image workflows, CLI, and FAQ.
- **[Minkowski Tensor Reference](minkowski_tensors.md)** — mathematical definitions, discrete mesh formulas, and normalization conventions.
- **[Examples](examples/demo.ipynb)** — interactive Jupyter notebook tutorials.
- **[API Reference](api/index.md)** — full Python API documentation.

## Citation

If you use `pykarambola` in your work, please cite:

> Khurana, Y., & Ishihara, K.
> *pykarambola: Minkowski tensor morphometry of 3D structures.*
> *Bioinformatics Advances*, vbag273 (2026).
> [https://doi.org/10.1093/bioadv/vbag273](https://doi.org/10.1093/bioadv/vbag273)

> Schröder-Turk, G. E., Mickel, W., Kapfer, S. C., Schaller, F. M., Breidenbach, B., Hug, D., & Mecke, K.
> *Minkowski tensors of anisotropic spatial structure.*
> *New Journal of Physics*, 15, 083028 (2013).
> [https://doi.org/10.1088/1367-2630/15/8/083028](https://doi.org/10.1088/1367-2630/15/8/083028)

## License

`pykarambola` is released under the [BSD 3-Clause License](https://github.com/Ishihara-SynthMorph/pykarambola/blob/main/LICENSE).
