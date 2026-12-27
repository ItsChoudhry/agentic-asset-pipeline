# 2D Brief Guide

Lock pixel dimensions, category constraints, and visual style before generating `raw.png`.

## Category Rules

- `sprite`: Requires alpha channel (`RGBA`); clean silhouette with `>= 1px` framing margin around subject. Power-of-two required in `raylib-retro`.
- `tile`: Seamless edge continuity; opaque (`RGB`) unless transparency is explicitly needed. Power-of-two required in both `default-lowpoly` and `raylib-retro`.
- `ui`: Requires alpha channel (`RGBA`); crisp borders/9-slice-friendly padding.

## Prompt Sections

1. **Subject & Framing**: Focal silhouette, viewing angle (top-down, side, isometric), and margin/tiling behavior.
2. **Style & Linework**: Pixel-art (`NEAREST`) vs painted (`LANCZOS`), outline weight, and palette notes.
3. **Materials & Contrast**: Value separation and highlight placement so the asset reads on both dark and light backgrounds.
4. **References**: Filenames in `01_brief/inspos/` and target pixel dimensions (`target_size_px`).
