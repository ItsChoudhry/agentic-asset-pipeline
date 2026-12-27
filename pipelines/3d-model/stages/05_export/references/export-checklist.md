# 3D Export Checklist

Verify before writing `pass` in `05_export/check.md` and running `_tools/export_asset.py`:

1. `04_eval/check.md` first line is `pass` and `04_eval/metrics.json` has `"passed": true`.
2. `04_eval/preview.png` clearly shows the normalized asset at `3/4 hero` angle.
3. `assets/<id>/CONTEXT.md` metadata (`id`, `kind`, `category`, `profile`, `pivot`) matches the exported model.
4. `export_asset.py` computes the exact `sha256` of `<id>.glb`, populates `coordinate_system`, `bounds`, `stats`, and `eval`, and validates `manifest.json` against `_shared/schemas/asset-manifest.schema.json`.
5. No temporary files or external absolute paths remain inside `exports/<profile>/<id>/`.
