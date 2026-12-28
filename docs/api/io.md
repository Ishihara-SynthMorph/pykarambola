# Mesh File I/O

Each parser reads a 3D triangulated mesh file and returns a [`Triangulation`](low_level.md#pykarambola.triangulation.Triangulation) object that can be passed directly to [`minkowski_tensors()`](index.md#pykarambola.api.minkowski_tensors).

| Format | Extension | Parser | Extra required |
|---|---|---|---|
| Karambola native | `.poly` | `parse_poly_file` | — |
| Object File Format | `.off` | `parse_off_file` | — |
| Wavefront OBJ | `.obj` | `parse_obj_file` | — |
| Binary glTF | `.glb`, `.gltf` | `parse_glb_file` | `pykarambola[glb]` (`trimesh`) |
| STereoLithography | `.stl` | `parse_stl_file` | `pykarambola[stl]` (`numpy-stl`) |

::: pykarambola.io_poly.parse_poly_file

::: pykarambola.io_off.parse_off_file

::: pykarambola.io_obj.parse_obj_file

::: pykarambola.io_glb.parse_glb_file

::: pykarambola.io_stl.parse_stl_file
