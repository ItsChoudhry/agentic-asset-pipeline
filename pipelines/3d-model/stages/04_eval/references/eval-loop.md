# 3D Evaluation Loop

Two-tier verification guarantees Raylib binary compatibility and visual fidelity before export.

## Tier 1 & Tier 2 Sequence

1. **Deterministic (`validate_3d.py`)**: Runs all 5 `GLTF_*` container rules and all 10 `MESH_*` / `TEX_*` / `MAT_*` rules into `04_eval/metrics.json`.
2. **Turntable (`render_turntable.py`)**: Renders 6 angle views (`front`, `back`, `left`, `right`, `top`, `3/4 hero`) + clay normal + wireframe over a 1m floor grid into `04_eval/contact_sheet.png` and `04_eval/preview.png`.
3. **Fresh Vision Judge**: Inspects `contact_sheet.png` against `01_brief/prompt.md` and `inspos/` using `_shared/evals/3d-rubric.md` (critique-first, binary criteria) and writes `04_eval/visual_eval.md`.
4. **Gate (`eval_gate.py`)**: Records attempt in `04_eval/history.jsonl` and writes `04_eval/check.md`.

## Routing & Escalation

- `fail: 02_generate - ...`: fix geometry/silhouette/materials in `02_generate/raw.glb` and re-run `03_normalize` → `04_eval`.
- `fail: 03_normalize - ...`: fix scale/pivot/transforms/UVs/POT textures in `03_normalize/normalized.glb` and re-run `04_eval`.
- `fail: escalate - max iterations (<N>) reached`: stop automated retries and request human review (or `--override-pass` if Tier 1 passed).
