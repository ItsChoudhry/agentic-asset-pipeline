# Exports

Verified Raylib-ready deliverables published by `python3 -I _tools/export_asset.py <asset-id>`.

## Layout

Each exported asset resides at `exports/<profile>/<id>/` and contains:
- `<id>.glb` (3D) or `<id>.png` (2D)
- `preview.png`
- `manifest.json` conforming to [asset-manifest.schema.json](../_shared/schemas/asset-manifest.schema.json) and [manifest-contract.md](../_shared/specs/manifest-contract.md)

## Raylib Consumption

Load `<id>.glb` with `LoadModel(...)` or `<id>.png` with `LoadTexture(...)`. Game projects should copy or symlink `exports/<profile>/<id>/` rather than referencing `assets/`.
