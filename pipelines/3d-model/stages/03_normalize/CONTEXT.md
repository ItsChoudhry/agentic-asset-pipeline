# 03_normalize - normalize 3D asset for Raylib

One job: convert `raw.glb` into a Raylib-compliant `normalized.glb` matching scale, pivot, transforms, normals, UVs, and POT textures.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/02_generate/raw.glb`
- Working (this run): `../../../../assets/{id}/02_generate/check.md`
- Reference (every run): `references/normalization-rules.md`
- Reference (every run): `../../../../_shared/specs/3d-raylib-rules.md`
- Reference (every run): `../../../../_shared/specs/3d-rig-socket-rules.md`

Do NOT load: `01_brief/inspos/`, `04_eval/`, `_shared/evals/`, or files outside this repository.

## Process
1. Confirm `assets/<id>/02_generate/check.md` starts with `pass`; if not, stop.
2. Read `profile`, `pivot`, `target_dimensions_m` (or `target_height_m`), and profile `max_texture_size` from `assets/<id>/CONTEXT.md` and its profile TOML.
3. Run `_tools/run_blender.sh --python _tools/blender/normalize_3d.py -- --input assets/<id>/02_generate/raw.glb --output assets/<id>/03_normalize/normalized.glb --asset-dir assets/<id> --profile <profile> --pivot <pivot> [--target-height <m> | --target-size <x,y,z>] --max-tex <px> --out-check assets/<id>/03_normalize/check.md`.

## Outputs
- `assets/<id>/03_normalize/normalized.glb`
- `assets/<id>/03_normalize/check.md`

## Check
`_tools/blender/normalize_3d.py` writes `pass` (or `fail: <why>`) to `assets/<id>/03_normalize/check.md`.
