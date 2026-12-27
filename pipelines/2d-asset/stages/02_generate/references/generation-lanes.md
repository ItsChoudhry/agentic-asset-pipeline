# 2D Local Generation Lanes

All 2D generation runs locally without remote cloud dependencies.

## Supported Local Lanes

1. **Procedural Python (`Pillow` / `NumPy`)**: Deterministic sprites, icons, tiles, UI frames, and pixel-art assets drawn programmatically into `02_generate/raw.png`.
2. **Blender 2D Render**: Orthographic/isometric sprite renders exported as PNG with transparent film (`film_transparent = True`) via `_tools/run_blender.sh`.
3. **Local Artist / Concept Import**: Hand-authored or locally painted PNG placed directly at `02_generate/raw.png`.

## Authoring Tips

- Render `sprite` and `ui` assets on transparent backgrounds (`RGBA`) rather than solid white/black backgrounds whenever possible to eliminate alpha halo artifacts.
- Keep `tile` assets seamless across opposite edges before `03_process`.
