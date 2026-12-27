# 2D Raylib Rules

Hard deterministic rules for Raylib-compatible 2D `.png` assets (`sprite`, `tile`, `ui`), configured per profile in [default-lowpoly.toml](../profiles/default-lowpoly.toml) or [raylib-retro.toml](../profiles/raylib-retro.toml). Outputs conform to [eval-metrics.schema.json](../schemas/eval-metrics.schema.json).

## Deterministic Rules (`_tools/validate_2d.py`)

| Rule ID | Pass Condition |
|---|---|
| `IMG_VALID_PNG` | File opens with Pillow (`Image.open` + `.verify()`), `format == "PNG"`, color mode in `{"RGB", "RGBA", "L", "LA", "P"}`. |
| `IMG_DIMENSIONS` | `1 <= width <= max_width` and `1 <= height <= max_height` for `budgets_2d.<category>`; if `require_power_of_two` is true, both `width` and `height` are powers of two. |
| `IMG_ALPHA_CLEAN` | If `require_alpha_channel` is true, image carries alpha (`RGBA`, `LA`, or `transparency` in `info`); semi-transparent edge fringe ratio (`(0 < alpha < 255)` pixels adjacent to `alpha == 0` divided by `non_zero_alpha` count, or `0.0` when `non_zero_alpha == 0`) `<= max_alpha_fringe_ratio`. |
| `IMG_CONTENT_COVERAGE` | Subject pixels (`alpha > 0` when alpha exists, else pixels with `abs(rgb - corner_bg) > 8`) cover `>= min_content_coverage` (default `0.05`) of total pixels, with `>= 1px` framing margin when `category != "tile"`. |

## Processing Notes (`_tools/process_2d.py`)

- Use `NEAREST` resampling for pixel art (`--pixel-art`) and `LANCZOS` for painted sprites/UI.
- Trim + pad sprites cleanly (`--trim`, `--pad`) so subjects never clip canvas edges (`IMG_CONTENT_COVERAGE`).
- Tiles must omit `require_alpha_channel` requirements unless explicitly authored with transparency, and remain power-of-two when `require_power_of_two = true`.
