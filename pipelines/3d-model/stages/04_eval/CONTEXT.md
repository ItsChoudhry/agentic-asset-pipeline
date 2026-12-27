# 04_eval - validate 3D asset & judge visuals

One job: run all 15 deterministic GLTF/3D checks, render the turntable contact sheet, run a fresh-context Vision Judge, and gate advancement.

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
2. Run `_tools/run_blender.sh --python _tools/blender/validate_3d.py -- --input assets/<id>/03_normalize/normalized.glb --asset-dir assets/<id> --profile <profile> --category <cat> --out assets/<id>/04_eval/metrics.json`.
3. Run `_tools/run_blender.sh --python _tools/blender/render_turntable.py -- --input assets/<id>/03_normalize/normalized.glb --out assets/<id>/04_eval/contact_sheet.png --preview-out assets/<id>/04_eval/preview.png --tile-size 256`.
4. In a fresh Vision Judge context (reading only `01_brief/`, `04_eval/contact_sheet.png`, `04_eval/metrics.json`, and `3d-rubric.md`), write `assets/<id>/04_eval/visual_eval.md`.
5. Run `python3 -I _tools/eval_gate.py assets/<id>` and follow `references/eval-loop.md` if it exits `1`.

## Outputs
- `assets/<id>/04_eval/metrics.json`, `preview.png`, `contact_sheet.png`, `visual_eval.md`, `history.jsonl`, `check.md`

## Check
`python3 -I _tools/eval_gate.py assets/<id>` writes `pass` (exit `0`) or `fail: <route> - <summary>` (exit `1`) to `assets/<id>/04_eval/check.md`.
