# 3D Raylib Rules

Hard deterministic rules for Raylib-compatible `.glb` assets, configured per profile in [default-lowpoly.toml](../profiles/default-lowpoly.toml) or [raylib-retro.toml](../profiles/raylib-retro.toml). All checks emit JSON matching [eval-metrics.schema.json](../schemas/eval-metrics.schema.json). For rigging, vertex wind, and attachment sockets, see [3d-rig-socket-rules.md](3d-rig-socket-rules.md).

## Coordinate System & Export Flags

- **World space**: `+Y` up, `+Z` forward, `1.0` unit = `1.0` meter.
- **Pivot**: `bottom-center` (default: `min_y = 0`, X/Z centered at `0`), `center`, or `custom`.
- **Blender 5.3 GLB export**: `export_format='GLB'`, `export_yup=True`, `export_materials='EXPORT'`, `export_texcoords=True`, `export_normals=True`, `export_extras=True`, `export_vertex_color='ACTIVE'`; disable Draco, Meshopt, glTFpack, KTX, morphs, animations, cameras, and lights.
  - **Static (`rigged=False`)**: `export_apply=True`, `export_skins=False`.
  - **Rigged (`rigged=True`)**: `export_apply=False` (pre-apply all non-Armature constructive modifiers before export), `export_skins=True`, `export_def_bones=True`, `export_rest_position_armature=True`, `export_armature_object_remove=False`, `export_leaf_bone=False`, `export_influence_nb=4`, `export_all_influences=False`.
- **Principled BSDF**: use `'Base Color'`, `'Metallic'`, `'Roughness'`, `'Specular IOR Level'`, `'Normal'`, `'Alpha'`, `'Emission Color'`, `'Emission Strength'`.

## GLB Container Rules (`_tools/validate_gltf.py`)

| Rule ID | Pass Condition |
|---|---|
| `GLTF_VALID_BINARY` | 12-byte GLB header magic `0x46546C67`, version `== 2`, `length == file_bytes`, chunk 0 `0x4E4F534A` parses as UTF-8 JSON object. |
| `GLTF_RAYLIB_EXTENSIONS` | `extensionsUsed` ∪ `extensionsRequired` contains zero entries from `profile.raylib_gltf.disallow_extensions`. |
| `GLTF_U16_VERTEX_LIMIT` | Every primitive's `POSITION` accessor has `count <= 65535` (prevents Raylib `u32 -> u16` truncation). |
| `GLTF_NO_MORPH_TARGETS` | No primitive has non-empty `targets` and no mesh has non-empty `weights`. |
| `GLTF_EMBEDDED_RESOURCES` | No external `uri` on `buffers` or `images`; images use `bufferView` (or data URI) with `mimeType` in `{"image/png", "image/jpeg"}`. |

## Mesh, Material & Texture Rules (`_tools/blender/validate_3d.py`)

| Rule ID | Pass Condition |
|---|---|
| `MESH_NON_EMPTY` | `>= 1` mesh object, total triangles `> 0`, all vertex coordinates finite (`math.isfinite`). |
| `MESH_POLY_BUDGET` | Post-triangulation total triangles `<= budgets_3d.<category>.max_triangles`. |
| `MESH_TRANSFORMS_APPLIED` | Blender `MESH` and `ARMATURE` objects (and glTF mesh/armature-root nodes) have `location`/`rotation` within `1e-4` of `(0,0,0)` and `scale` within `1e-4` of `(1,1,1)` (`arm_obj.matrix_world` identity for parented meshes). `skin.joints` and `socket_*` Empty nodes are exempt from `(0,0,0)` loc/rot checks; see [3d-rig-socket-rules.md](3d-rig-socket-rules.md). |
| `MESH_SCALE_MATCH` | In Y-up bounds `size = [sx, sy, sz]`: `abs(sy - target_height_m) / target_height_m * 100 <= dimension_tolerance_pct`, or `abs(max(size) - max(target_dimensions_m)) / max(target_dimensions_m) * 100 <= dimension_tolerance_pct`; passes if neither target is declared. |
| `MESH_PIVOT_ANCHOR` | Y-up world vertex bounds: `bottom-center` requires `abs(min_y) <= 0.01`, `abs((min_x+max_x)/2) <= 0.02`, `abs((min_z+max_z)/2) <= 0.02`; `center` requires `abs(center_x/y/z) <= 0.02`; `custom` always passes. |
| `MESH_HYGIENE_DEGENERATE` | `0` loose vertices (in 0 faces), and `(faces with area <= 1e-8) / total_faces <= max_degenerate_face_ratio`. |
| `MESH_HYGIENE_NORMALS` | Consistent face winding across shared manifold edges (`not edge.is_contiguous` count `== 0`, catching flipped normals without penalizing open planar cards). |
| `MESH_UV_HYGIENE` | Textured materials require `len(mesh.uv_layers) >= 1`, finite UVs, and all UV coords within `[-0.01, 1.01]`. |
| `TEX_BUDGET_AND_POT` | Every embedded/packed image has `max(w, h) <= max_texture_size` and power-of-two `w, h` when `require_power_of_two_textures` is true. |
| `MAT_COUNT_BUDGET` | Unique materials across asset meshes `<= budgets_3d.<category>.max_materials`. |
