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

- Remove loose vertices and recalculate outward normals (`bmesh.ops.recalc_face_normals`), preserving deform weight layers and `COLOR_0` vertex colors (`foliage_vertex_wind`).
- Generate `UVMap` via `kit.ensure_uv_box_project(obj)` if any material uses image textures and lacks UVs.
- Resize packed images to power-of-two `<= max_texture_size` using `bpy.types.Image.scale(w, h)` + `.pack()` (never `PIL` inside Blender).

## Rig- & Socket-Preserving Normalization (`--profile` / `--asset-dir`)

When `raw.glb` contains an `ARMATURE` (`<= 1`) and/or `socket_*` `EMPTY` nodes:
1. Apply any remaining non-Armature constructive mesh modifiers while keeping `ARMATURE` modifiers.
2. Reset armature `pose_position = 'REST'` and clear pose bone transforms; snapshot EditBones and `socket_*` Empties in world space.
3. Bake mesh transforms into world space, clear mesh/armature transforms and `matrix_parent_inverse` to identity.
4. Apply the single shared affine normalization matrix `norm_mat` (uniform scale + `--pivot` shift) identically to mesh vertices, EditBones (`eb.align_roll`), and `socket_*` Empties (recomputing `matrix_basis` with bone-tail parenting compensation and unit scale).
5. Run `skin_helpers.sanitize_weights()` (`<= 4` influences, normalized sum `1.0`, zero orphan vertices). If `--profile` sets `sockets_3d.bake_socket_bones = true`, bake socket bones into the armature.
6. Export via `kit.export_glb(..., rigged=bool(arm_obj))` so `normalized.glb` preserves skinning and `socket_*` Empty nodes for `04_eval` (static un-socketed assets use `rigged=False`).
