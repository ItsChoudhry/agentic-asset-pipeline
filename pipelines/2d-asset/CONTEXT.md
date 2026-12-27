# 2D Asset Pipeline

Produces Raylib-ready `.png` assets (`sprite`, `tile`, `ui`) from an approved brief using local generation, Pillow/NumPy processing, and multi-background evaluation.

## Stages

| Order | Stage | Purpose | Gate |
|---|---|---|---|
| 1 | [01_brief](stages/01_brief/CONTEXT.md) | Lock prompt, target pixel size, alpha/POT rules, inspos | Human `01_brief/check.md` |
| 2 | [02_generate](stages/02_generate/CONTEXT.md) | Produce raw `.png` locally | `02_generate/check.md` |
| 3 | [03_process](stages/03_process/CONTEXT.md) | Trim, pad, resize, POT canvas, save `processed.png` | `process_2d.py` |
| 4 | [04_eval](stages/04_eval/CONTEXT.md) | Deterministic PNG/alpha rules + swatch Vision Judge | `eval_gate.py` |
| 5 | [05_export](stages/05_export/CONTEXT.md) | Human sign-off and Raylib `manifest.json` export | `export_asset.py` |

## Rules

- Run each stage inside its own `CONTEXT.md`; load only the inputs that stage declares.
- Use `uv run python _tools/process_2d.py` and `uv run python _tools/validate_2d.py` from workspace root.
- Never advance past a stage whose `check.md` does not start with `pass`.
