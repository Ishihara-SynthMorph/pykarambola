# Command-Line Interface

`pykarambola` installs a `pykarambola` console script (also runnable via `python -m pykarambola`) that mirrors the C++ `karambola` command-line interface.

## Usage

```bash
pykarambola -i <surface_file> --nolabels [options]
# or
python -m pykarambola -i <surface_file> --labels [options]
```

Supported input formats: `.poly`, `.off`, `.obj`, `.glb`/`.gltf`, and `.stl`.

## Options

| Flag | Description |
|---|---|
| `-i`, `--input FILE` | **(Required)** Input mesh file (`.poly`, `.off`, `.obj`, `.glb`, `.gltf`, or `.stl`). |
| `-o`, `--output DIR` | Output directory for karambola-format result files. |
| `--labels` | Read per-face labels from the color alpha channel (mutually exclusive with `--nolabels`). |
| `--nolabels`, `--no-labels` | Treat the mesh as a single unlabeled body (mutually exclusive with `--labels`). |
| `--compute NAME` | Compute a specific functional (can be repeated, e.g. `--compute w000 --compute w020`). |
| `--force NAME` | Force computation of a functional even on open/shared surfaces (can be repeated). |
| `--reference-centroid` | Use each tensor's Minkowski centroid instead of the origin as the reference point. |
| `--msm-max-l INT` | Maximum spherical harmonic order $l$ for Minkowski structure metrics (default: `8`). |

## Entry point

::: pykarambola.cli.main
