# 2D Export Checklist

Verify before writing `pass` in `05_export/check.md` and running `_tools/export_asset.py`:

1. `04_eval/check.md` first line is `pass` and `04_eval/metrics.json` has `"passed": true`.
2. `04_eval/preview.png` accurately previews `processed.png`.
3. `assets/<id>/CONTEXT.md` metadata (`id`, `kind`, `category`, `profile`) matches the exported PNG.
4. `export_asset.py` computes the exact `sha256` of `<id>.png`, populates `stats` and `eval` (with `coordinate_system: null` and `bounds: null`), and validates `manifest.json` against `_shared/schemas/asset-manifest.schema.json`.
5. No temporary files or external absolute paths remain inside `exports/<profile>/<id>/`.
