# 03_process - process 2D PNG for Raylib

One job: trim, pad, resize, and format `raw.png` into a Raylib-compliant `processed.png`.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/02_generate/raw.png`
- Working (this run): `../../../../assets/{id}/02_generate/check.md`
- Reference (every run): `references/processing-rules.md`
- Reference (every run): `../../../../_shared/specs/2d-raylib-rules.md`

Do NOT load: `01_brief/inspos/`, `04_eval/`, `_shared/evals/`, or files outside this repository.

## Process
1. Confirm `assets/<id>/02_generate/check.md` starts with `pass`; if not, stop.
2. Read `category`, `profile`, and `target_size_px` from `assets/<id>/CONTEXT.md` and profile budgets (`max_width`, `max_height`, `require_power_of_two`).
3. Run `uv run python _tools/process_2d.py --input assets/<id>/02_generate/raw.png --output assets/<id>/03_process/processed.png --max-width <w> --max-height <h> [--pot] [--trim] [--pad 2] [--pixel-art] --out-check assets/<id>/03_process/check.md`.

## Outputs
- `assets/<id>/03_process/processed.png`
- `assets/<id>/03_process/check.md`

## Check
`_tools/process_2d.py` writes `pass` (or `fail: <why>`) to `assets/<id>/03_process/check.md`.
