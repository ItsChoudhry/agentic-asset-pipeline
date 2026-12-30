# 04_eval - validate static 3D asset, geometric precision & emit JSON feedback

One job: run all deterministic GLTF/3D/Geometric-Precision/Rig/Skin/Socket checks, render the turntable (and rig/socket eval sheet when applicable), run a fresh-context Vision Judge, emit `04_eval/feedback_loop.json`, and gate advancement.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/01_brief/prompt.md`
- Working (this run): `../../../../assets/{id}/01_brief/inspos/`
- Working (this run): `../../../../assets/{id}/03_normalize/normalized.glb`
- Working (this run): `../../../../assets/{id}/03_normalize/check.md`
- Reference (every run): `references/eval-loop.md`
- Reference (every run): `../../../../_shared/evals/3d-rubric.md`
- Reference (every run): `../../../../_shared/evals/iteration-policy.md`

Do NOT load: Builder `02_generate` logs or files outside this repository.

## Process
1. Confirm `03_normalize/check.md` starts with `pass`; if not, stop.
2. Run `_tools/run_blender.sh --python _tools/blender/validate_3d.py -- --input assets/<id>/03_normalize/normalized.glb --asset-dir assets/<id> --profile <profile> --category <cat> --out assets/<id>/04_eval/metrics.json` (checks Raylib GLB rules, rigging/skinning, plus `MESH_CLIPPING_INTERPENETRATION`, `MESH_GEOMETRIC_DISTORTION_MANIFOLD`, `MESH_ORIENTATION_ALIGNMENT`, and `MESH_FEATURE_PROMINENCE`).
3. Run `_tools/run_blender.sh --python _tools/blender/render_turntable.py -- --input assets/<id>/03_normalize/normalized.glb --out assets/<id>/04_eval/contact_sheet.png --preview-out assets/<id>/04_eval/preview.png --tile-size 256`.
4. Whenever the asset has a rig (`rig_archetype != "none"`, including `foliage_vertex_wind`) or sockets (`>= 1`), run `_tools/run_blender.sh --python _tools/blender/render_rig_eval.py -- --input assets/<id>/03_normalize/normalized.glb --out assets/<id>/04_eval/rig_eval_sheet.png --asset-dir assets/<id> --metrics assets/<id>/04_eval/metrics.json`.
5. In a fresh Vision Judge context (reading only `01_brief/`, `04_eval/contact_sheet.png`, `04_eval/rig_eval_sheet.png` when present, `04_eval/metrics.json`, and `3d-rubric.md`), write `assets/<id>/04_eval/visual_eval.md`.
6. Run `python3 -I _tools/eval_gate.py assets/<id>` — this writes `04_eval/check.md`, `04_eval/history.jsonl`, AND mandatory `04_eval/feedback_loop.json` (consumed programmatically as prompt modifiers on retries). Follow `references/eval-loop.md` if it exits `1`.

## Outputs
- `assets/<id>/04_eval/metrics.json`, `feedback_loop.json`, `feedback_history.jsonl`, `preview.png`, `contact_sheet.png`, optional `rig_eval_sheet.png`, `visual_eval.md`, `history.jsonl`, `check.md`

## Check
`python3 -I _tools/eval_gate.py assets/<id>` writes `pass` (exit `0`) or `fail: <route> - <summary>` (exit `1`) to `assets/<id>/04_eval/check.md` and emits `assets/<id>/04_eval/feedback_loop.json`.
