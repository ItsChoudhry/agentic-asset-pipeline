# 3D Brief Guide

Ensure every 3D brief locks the physical and visual constraints before geometry generation starts.

## Required Metadata

In `assets/<id>/CONTEXT.md` (and optionally `01_brief/prompt.md` frontmatter for `target_height_m`):
- `category`: `prop` | `character` | `environment`
- `profile`: `default-lowpoly` | `raylib-retro`
- `pivot`: `bottom-center` (default for grounded assets), `center`, or `custom`
- `target_dimensions_m`: `[x, y, z]` meters in Raylib `+Y` up space (or `target_height_m`)
- `rig_archetype`: `none` (static), `humanoid_core`, `humanoid_fingers`, `quadruped`, `winged_biped`, `mech`, `articulated_rigid`, `kinetic_structure`, `foliage_vertex_wind` (default foliage `COLOR_0` wind), `foliage_bones`, etc.
- `rest_pose`: `a_pose` (default humanoids), `t_pose`, or `rest`
- `secondary_chains`: flat `list[str]` (e.g., `["cape_01", "cape_02", "cape_03"]` or `[]`)
- `sockets`: flat `list[str]` (e.g., `["hand_r", "hand_l", "back_weapon"]` or `[]`)

## Prompt Sections

1. **Subject & Silhouette**: Primary massing and recognizable secondary silhouettes from front, side, and 3/4 views.
2. **Part Breakdown**: Discrete components (e.g., crate planks, corner braces, iron bands) so procedural `bpy` builders construct clean separate/joined geometry.
3. **Materials & Surface**: Target material count (within profile `max_materials`), base colors, roughness (`0.0–1.0`), metallic (`0.0` or `1.0`), and texture resolution (`<= max_texture_size`, POT).
4. **Rigging & Motion**: Chosen `rig_archetype`, `rest_pose`, `secondary_chains`, joint articulation / ROM, or `foliage_vertex_wind` anchor/flutter behavior.
5. **Sockets & Attachments**: Socket names, types (`equip`, `grip`, `mount`, `snap`, `fx`, `interact`, `seat`, `camera`, `aim`), `parent_bone` (or `null`), `mate_mode` (`aligned` vs `opposing`), and pack mating targets.
6. **References**: List filenames placed in `01_brief/inspos/` and note what to match (proportions, silhouette, pose, or palette).
