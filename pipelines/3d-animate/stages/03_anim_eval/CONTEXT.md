# 03_anim_eval - validate animation & judge visuals

One job: run deterministic `ANIM_*` rules, render the animation eval sheet + looping GIF/MP4, run a fresh-context Vision Judge, and gate advancement.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/06_animate/clips/{clip}/brief.md`
- Working (this run): `../../../../assets/{id}/06_animate/clips/{clip}/clip.glb`
- Working (this run): `../../../../assets/{id}/06_animate/clips/{clip}/clip_meta.json`
- Working (this run): `../../../../scenes/{scene-id}/02_choreo/scene.blend`
- Working (this run): `../../../../scenes/{scene-id}/02_choreo/scene_manifest.json`
- Reference (every run): `references/anim-eval-loop.md`
- Reference (every run): `../../../../_shared/evals/3d-anim-rubric.md`
- Reference (every run): `../../../../_shared/evals/iteration-policy.md`

Do NOT load: `02_author/` debug scripts, `02_generate/` logs, or files outside this repository.

## Process
1. **Per-asset clip deterministic validation**:
   - Run `_tools/run_blender.sh --python _tools/blender/validate_3d.py -- --input assets/<id>/06_animate/clips/<clip>/clip.glb --asset-dir assets/<id> --profile <profile> --category <cat> --check-animations --expect-animations --clip-meta assets/<id>/06_animate/clips/<clip>/clip_meta.json --out assets/<id>/06_animate/clips/<clip>/metrics.json`.
2. **Render evaluation sheet & GIF**:
   - Clip: `_tools/run_blender.sh --python _tools/blender/render_anim_eval.py -- --input assets/<id>/06_animate/clips/<clip>/clip.glb --clip <clip> --clip-meta assets/<id>/06_animate/clips/<clip>/clip_meta.json [--ref-strip assets/<id>/06_animate/clips/<clip>/ref/ref_strip.png] [--attach <prop.glb> --parent-socket <sock> --child-socket <sock>] --sheet-out assets/<id>/06_animate/clips/<clip>/anim_<clip>_sheet.png --gif-out assets/<id>/06_animate/clips/<clip>/anim_<clip>.gif`.
   - Scene: `_tools/run_blender.sh --python _tools/blender/render_anim_eval.py -- --scene-blend scenes/<scene-id>/02_choreo/scene.blend --scene-manifest scenes/<scene-id>/02_choreo/scene_manifest.json --sheet-out scenes/<scene-id>/03_eval/scene_eval_sheet.png --gif-out scenes/<scene-id>/03_eval/scene_preview.gif --mp4-out scenes/<scene-id>/03_eval/scene_preview.mp4`.
3. **Fresh Vision Judge**:
   - Inspect the rendered sheet + GIF (and `ref_strip.png` if present) against `brief.md` and `_shared/evals/3d-anim-rubric.md` in a fresh context, writing `visual_eval.md` (`verdict`, `route_on_fail`, `criteria`).
4. **Gate**:
   - Clip: `python3 -I _tools/eval_gate.py <id> --clip <clip>`.
   - Scene: `python3 -I _tools/eval_gate.py --scene <scene-id>`.

## Outputs
- Clip: `metrics.json`, `anim_<clip>_sheet.png`, `anim_<clip>.gif`, `visual_eval.md`, `history.jsonl`, `check.md`
- Scene: `03_eval/scene_eval_sheet.png`, `scene_preview.gif`, `scene_preview.mp4`, `visual_eval.md`, `history.jsonl`, `check.md`

## Check
`eval_gate.py` writes `pass` (exit `0`) or `fail: <route> - <summary>` (exit `1`) to `check.md`.
