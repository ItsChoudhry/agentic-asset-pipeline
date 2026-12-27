# 3D Brief Guide

Ensure every 3D brief locks the physical and visual constraints before geometry generation starts.

## Required Metadata

In `assets/<id>/CONTEXT.md` (and optionally `01_brief/prompt.md` frontmatter for `target_height_m`):
- `category`: `prop` | `character` | `environment`
- `profile`: `default-lowpoly` | `raylib-retro`
- `pivot`: `bottom-center` (default for grounded assets), `center`, or `custom`
- `target_dimensions_m`: `[x, y, z]` meters in Raylib `+Y` up space (or `target_height_m`)

## Prompt Sections

1. **Subject & Silhouette**: Primary massing and recognizable secondary silhouettes from front, side, and 3/4 views.
2. **Part Breakdown**: Discrete components (e.g., crate planks, corner braces, iron bands) so procedural `bpy` builders construct clean separate/joined geometry.
3. **Materials & Surface**: Target material count (within profile `max_materials`), base colors, roughness (`0.0–1.0`), metallic (`0.0` or `1.0`), and texture resolution (`<= max_texture_size`, POT).
4. **References**: List filenames placed in `01_brief/inspos/` and note what to match (proportions, silhouette, or palette).
