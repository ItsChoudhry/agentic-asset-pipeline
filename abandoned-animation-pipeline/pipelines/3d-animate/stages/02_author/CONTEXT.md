# 02_author - author pose DSL or choreograph scene

One job: compile a validated `motion_plan.json` into `clip.glb` + `clip_meta.json`, or assemble a multi-asset Blender 5.3 scene into `scene.blend` + `scene_manifest.json`.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/03_normalize/normalized.glb`
- Working (this run): `../../../../assets/{id}/06_animate/clips/{clip}/brief.md`
- Working (this run): `../../../../scenes/{scene-id}/CONTEXT.md`
- Working (this run): `../../../../scenes/{scene-id}/01_brief/prompt.md`
- Reference (every run): `references/pose-dsl-guide.md`
- Reference (every run): `references/scene-choreo-guide.md`
- Reference (every run): `../../../../_shared/specs/3d-anim-rules.md`

Do NOT load: `01_brief/inspos/`, `04_eval/` logs, `_shared/evals/`, or files outside this repository.

## Process
1. **Per-asset clip**:
   - Optionally seed `motion_plan.json` with `python3 -I _tools/motion_presets.py --preset <name> --clip <clip> --duration <sec> --fps <fps> --out assets/<id>/06_animate/clips/<clip>/motion_plan.json`.
   - Refine `keyframes[]`, `mirror_second_half`, FK/IK limb targets, `joints`, `secondary_dynamics`, and `events[]` in `+Y` up, `+Z` forward, meters/degrees following `references/pose-dsl-guide.md`.
   - Compile `clip.glb` + `clip_meta.json` via `_tools/run_blender.sh --python _tools/blender/anim_dsl.py -- --input assets/<id>/03_normalize/normalized.glb --plan assets/<id>/06_animate/clips/<clip>/motion_plan.json --out assets/<id>/06_animate/clips/<clip>/clip.glb --meta-out assets/<id>/06_animate/clips/<clip>/clip_meta.json`.
2. **Multi-asset scene**:
   - Author `scenes/<scene-id>/02_choreo/scene_plan.json` following `references/scene-choreo-guide.md`.
   - Assemble via `_tools/run_blender.sh --python _tools/blender/scene_choreo.py -- --scene-dir scenes/<scene-id> --plan scenes/<scene-id>/02_choreo/scene_plan.json`.

## Outputs
- Clip: `assets/<id>/06_animate/clips/<clip>/motion_plan.json`, `clip.glb`, `clip_meta.json`
- Scene: `scenes/<scene-id>/02_choreo/scene_plan.json`, `scene.blend`, `scene_manifest.json`

## Check
`clip.glb` + `clip_meta.json` (or `scene.blend` + `scene_manifest.json`) exit `0` with non-empty animation tracks.
