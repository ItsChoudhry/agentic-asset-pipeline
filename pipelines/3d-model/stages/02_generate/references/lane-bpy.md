# Local Blender (`local-bpy`) Generation Lane

Standalone v1 generates 3D assets locally using Blender 5.3 headless Python (`bpy` + `bmesh`) and `_tools/blender/kit.py` (or by placing a locally authored `raw.glb`).

## Execution Rules

1. Always run Blender via `_tools/run_blender.sh --python <script.py> -- <args>` (with `BypassSandbox: true`).
2. Call `kit.clear_scene()` before building geometry so the default Cube, Light, and Camera are removed.
3. Keep target triangle counts below the profile's `budgets_3d.<category>.max_triangles` (`1500` prop / `5000` character / `3000` environment in `default-lowpoly`).
4. Author PBR materials via `kit.create_pbr_material(...)` using Blender 5.3 `Principled BSDF` sockets (`'Base Color'`, `'Metallic'`, `'Roughness'`, `'Specular IOR Level'`).
5. Create clean UVs with `kit.ensure_uv_box_project(obj)` when materials use image textures.
6. **Rigging, Topology, Skinning & Sockets** (when `rig_archetype != "none"` or `sockets` is non-empty):
   - Use `_tools/blender/rig_templates.py` (`ARCHETYPE_REGISTRY`, `build_rig_from_archetype(...)`, `add_fk_chain(...)`) for single-skin skeletons (`<= budgets_3d.<cat>.max_bones`, `use_deform=True` on all structural/root/chain bones, Blender 5.3 `arm.collections` — never `arm.layers` or `Bone.select`).
   - Use `_tools/blender/topo_primitives.py` (`build_jointed_limb`, `build_torso_with_shoulder_loops`, `build_cloth_strip`, `paint_foliage_wind_colors` for `foliage_vertex_wind` `COLOR_0` RGBA weights).
   - Use `_tools/blender/skin_helpers.py` (`bind_rigid_part`, `bind_organic_analytic`, `bind_organic_heat_safe`, `bind_fk_chain_gradient`, `sanitize_weights`) so every vertex has `1..4` normalized weights (`sum = 1.0 ± 1e-3`).
   - Use `_tools/blender/socket_helpers.py` (`SOCKET_TYPE_REGISTRY`, `add_socket(...)`, `add_standard_humanoid_sockets(...)`) with `+Y` up / `+Z` forward (`+Z` outward normal for `snap` opposing ports).
   - **CRITICAL**: Apply all constructive non-Armature mesh modifiers (`Mirror`, `Bevel`, `Solidify`, etc.) **before** rigging/export, because rigged export passes `export_apply=False`.
7. Export using `kit.export_glb(filepath, objects, rigged=...)` so `+Y` up, skinning/sockets, and Raylib-safe glTF 2.0 flags are set from the start.

## High-Res Character & Material Lessons

- **Heroic proportions & bone-tail containment**: Use 8-head athletic proportions for humanoid heroes (hips ~50–52% height, V-taper torso, natural S-curve). Keep `hand_*` and `toe_*` bone tails strictly inside fingertip/boot AABBs and `head` tail near crown height.
- **Overhead shoulder & cape skinning**: Blend `chest <-> shoulder_* <-> upper_arm_*` smoothly across the clavicle/deltoid, and weight right/left shoulder cape caps in lockstep with `upper_arm_*`/`shoulder_*` (reserving `robe_*`/`cape_*` chains for the hanging rear drape) so `+140°` Overhead Reach never pinches or pokes through cloth.
- **Matte cloth PBR calibration**: Set ORM Green roughness `0.84–0.94` and low `Specular IOR Level` (`0.15–0.22`) on fabric so dark cloth never renders like glossy vinyl; subdivide/bevel all accessories (pouches, buckles, armor pads) instead of using raw 8-vert boxes.
