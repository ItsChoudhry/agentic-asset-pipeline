# 2D Processing Rules

`_tools/process_2d.py` prepares `raw.png` for deterministic validation and Raylib `LoadTexture(...)`.

## Flags by Category & Style

- **Resampling**: pass `--pixel-art` (`NEAREST`) for pixel art / `raylib-retro`; omit (`LANCZOS`) for painted sprites and smooth UI.
- **Trim & Pad**: use `--trim --pad 2` for `sprite` and `ui` so subjects maintain `>= 1px` framing margin (`IMG_CONTENT_COVERAGE`); omit `--trim` for seamless `tile` textures so tiling continuity is preserved.
- **Power-of-Two (`--pot`)**: required whenever `budgets_2d.<category>.require_power_of_two` is `true` (all `tile` assets, and `sprite` in `raylib-retro`).
- **Dimensions**: keep `--max-width` and `--max-height` within the profile's `budgets_2d.<category>` limits.
