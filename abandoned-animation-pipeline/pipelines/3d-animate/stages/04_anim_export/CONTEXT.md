# 04_anim_export - merge clips and export animated deliverable

One job: merge all passing clips into `06_animate/merged/animated.glb`, verify `--merged` gate + human sign-off, and export Raylib-ready manifests and previews.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/03_normalize/normalized.glb`
- Working (this run): `../../../../assets/{id}/06_animate/clips/`
- Working (this run): `../../../../scenes/{scene-id}/02_choreo/scene_manifest.json`
- Working (this run): `../../../../scenes/{scene-id}/03_eval/check.md`
- Reference (every run): `references/anim-export-checklist.md`
- Reference (every run): `../../../../_shared/specs/manifest-contract.md`

Do NOT load: `01_brief/inspos/`, `02_author/` scratch files, or files outside this repository.

## Process
1. **Per-asset animated export**:
   - Merge all passing clips under `06_animate/clips/*/` via `python3 -I _tools/blender/merge_anim_clips.py --base assets/<id>/03_normalize/normalized.glb --asset-dir assets/<id> --out assets/<id>/06_animate/merged/animated.glb --meta-out assets/<id>/06_animate/merged/clips_meta.json`.
   - Validate merged GLB via `_tools/run_blender.sh --python _tools/blender/validate_3d.py -- --input assets/<id>/06_animate/merged/animated.glb --asset-dir assets/<id> --profile <profile> --category <cat> --check-animations --expect-animations --clip-meta assets/<id>/06_animate/merged/clips_meta.json --out assets/<id>/06_animate/merged/metrics.json`.
   - Run `python3 -I _tools/eval_gate.py <id> --merged` (verifies every clip in `clips_meta.json` passed and writes `06_animate/check.md`) and record human sign-off.
   - Export via `python3 -I _tools/export_asset.py <id> --with-animations` (publishes `<id>.glb`, `anim_<clip>.gif`, `manifest.json` with `extensions.animations[]`, and runs `ANIM_MANIFEST_SYNC`).
2. **Multi-asset scene export**:
   - Confirm `scenes/<scene-id>/03_eval/check.md` starts with `pass`, copy `scene_manifest.json`, `scene_preview.gif`, and `scene_preview.mp4` into `exports/<profile>/scenes/<scene-id>/`, validate against `_shared/schemas/scene-manifest.schema.json`, and record `pass` in `scenes/<scene-id>/04_export/check.md`.

## Outputs
- Asset: `assets/<id>/06_animate/merged/{animated.glb,clips_meta.json,metrics.json}`, `06_animate/check.md`, `exports/<profile>/<id>/`
- Scene: `scenes/<scene-id>/04_export/check.md`, `exports/<profile>/scenes/<scene-id>/`

## Check
`06_animate/check.md` starts with `pass` and `export_asset.py --with-animations` exits `0` (or scene `04_export/check.md` = `pass` with schema-valid `scene_manifest.json`).
