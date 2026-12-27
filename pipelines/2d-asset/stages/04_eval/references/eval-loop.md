# 2D Evaluation Loop

Two-tier verification guarantees Raylib texture compatibility and clean visual presentation across backgrounds.

## Tier 1 & Tier 2 Sequence

1. **Deterministic (`validate_2d.py`)**: Evaluates `IMG_VALID_PNG`, `IMG_DIMENSIONS`, `IMG_ALPHA_CLEAN`, and `IMG_CONTENT_COVERAGE` into `04_eval/metrics.json` and renders `04_eval/contact_sheet.png` (checkerboard, `#1e1e1e` dark, `#f5f5f5` light, `#808080` mid-gray swatches) + `04_eval/preview.png`.
2. **Fresh Vision Judge**: Inspects `contact_sheet.png` against `01_brief/prompt.md` and `inspos/` using `_shared/evals/2d-rubric.md` (critique-first, binary criteria) and writes `04_eval/visual_eval.md`.
3. **Gate (`eval_gate.py`)**: Appends attempt to `04_eval/history.jsonl` and writes `04_eval/check.md`.

## Routing & Escalation

- `fail: 02_generate - ...`: regenerate `raw.png` (silhouette, proportions, style, missing alpha, tile seams) and re-run `03_process` → `04_eval`.
- `fail: 03_process - ...`: re-run `process_2d.py` (dimensions, POT canvas, trim/pad margin, resampling, fringe cleanup) and re-run `04_eval`.
- `fail: escalate - max iterations (<N>) reached`: stop automated retries and request human review (or `--override-pass` if Tier 1 passed).
