# 04_eval - validate 2D asset & judge swatches

One job: run all 4 deterministic 2D checks, build the multi-background contact sheet, run a fresh Vision Judge, and gate advancement.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/01_brief/prompt.md`
- Working (this run): `../../../../assets/{id}/01_brief/inspos/`
- Working (this run): `../../../../assets/{id}/03_process/processed.png`
- Working (this run): `../../../../assets/{id}/03_process/check.md`
- Reference (every run): `references/eval-loop.md`
- Reference (every run): `../../../../_shared/evals/2d-rubric.md`
- Reference (every run): `../../../../_shared/evals/iteration-policy.md`

Do NOT load: Builder `02_generate` logs or files outside this repository.

## Process
1. Confirm `03_process/check.md` starts with `pass`; if not, stop.
2. Run `uv run python _tools/validate_2d.py --input assets/<id>/03_process/processed.png --asset-dir assets/<id> --profile <profile> --category <cat> --out assets/<id>/04_eval/metrics.json --contact-sheet assets/<id>/04_eval/contact_sheet.png --preview-out assets/<id>/04_eval/preview.png`.
3. In a fresh Vision Judge context (reading only `01_brief/`, `04_eval/contact_sheet.png`, `04_eval/metrics.json`, and `2d-rubric.md`), write `assets/<id>/04_eval/visual_eval.md`.
4. Run `python3 -I _tools/eval_gate.py assets/<id>` and follow `references/eval-loop.md` if it exits `1`.

## Outputs
- `assets/<id>/04_eval/metrics.json`, `preview.png`, `contact_sheet.png`, `visual_eval.md`, `history.jsonl`, `check.md`

## Check
`python3 -I _tools/eval_gate.py assets/<id>` writes `pass` (exit `0`) or `fail: <route> - <summary>` (exit `1`) to `assets/<id>/04_eval/check.md`.
