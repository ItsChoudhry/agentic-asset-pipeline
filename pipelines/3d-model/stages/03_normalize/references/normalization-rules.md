# 3D Normalization Rules

`normalize_3d.py` brings raw geometry into strict Raylib compliance without altering silhouette intent.

## Transform & Pivot

1. Join or retain valid mesh objects and apply object transforms (`location=(0,0,0)`, `rotation=(0,0,0)`, `scale=(1,1,1)`).
2. Scale uniformly to match `--target-height` (`Y` extent in glTF) or `--target-size` (max dimension in glTF) when specified.
3. Shift vertex geometry so the origin `(0,0,0)` rests at `--pivot`:
   - `bottom-center`: `min_y = 0`, X/Z centered at `0`.
   - `center`: bounding-box center at `(0,0,0)`.
   - `custom`: preserve authored origin.
4. Re-apply transforms so node matrices remain identity (`transform_apply`).

## Geometry, UVs & Textures

- Remove loose vertices and recalculate outward normals (`bmesh.ops.recalc_face_normals`).
- Generate `UVMap` via `kit.ensure_uv_box_project(obj)` if any material uses image textures and lacks UVs.
- Resize packed images to power-of-two `<= max_texture_size` using `bpy.types.Image.scale(w, h)` + `.pack()` (never `PIL` inside Blender).
- Export using Raylib-safe GLB settings (`export_yup=True`, `export_apply=True`, zero compression, zero animations/morphs).
