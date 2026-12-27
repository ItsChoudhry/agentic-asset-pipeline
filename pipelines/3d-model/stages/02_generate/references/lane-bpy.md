# Local Blender (`local-bpy`) Generation Lane

Standalone v1 generates 3D assets locally using Blender 5.3 headless Python (`bpy` + `bmesh`) and `_tools/blender/kit.py` (or by placing a locally authored `raw.glb`).

## Execution Rules

1. Always run Blender via `_tools/run_blender.sh --python <script.py> -- <args>` (with `BypassSandbox: true`).
2. Call `kit.clear_scene()` before building geometry so the default Cube, Light, and Camera are removed.
3. Keep target triangle counts below the profile's `budgets_3d.<category>.max_triangles` (`1500` prop / `5000` character / `3000` environment in `default-lowpoly`).
4. Author PBR materials via `kit.create_pbr_material(...)` using Blender 5.3 `Principled BSDF` sockets (`'Base Color'`, `'Metallic'`, `'Roughness'`, `'Specular IOR Level'`).
5. Create clean UVs with `kit.ensure_uv_box_project(obj)` when materials use image textures.
6. Export using `kit.export_glb(...)` so `+Y` up, applied modifiers, and Raylib-safe glTF 2.0 flags are set from the start.
