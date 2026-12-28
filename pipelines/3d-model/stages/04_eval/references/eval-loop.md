# 3D Evaluation Loop

Two-tier verification guarantees Raylib binary compatibility and visual fidelity before export.

## Tier 1 & Tier 2 Sequence

1. **Deterministic (`validate_3d.py`)**: Runs the 5 `GLTF_*` container rules, 10 `MESH_*`/`TEX_*`/`MAT_*` rules, and applicable `RIG_*` (9) + `SOCKET_*` (4) rules into `04_eval/metrics.json` (plus `extensions_preview` for `rig` and `sockets`).
2. **Turntable (`render_turntable.py`)**: Renders 6 angle views (`front`, `back`, `left`, `right`, `top`, `3/4 hero`) + clay normal + wireframe over a 1m floor grid into `04_eval/contact_sheet.png` and `04_eval/preview.png`.
3. **Rig & Socket Sheet (`render_rig_eval.py`)** *(required when rigged, `foliage_vertex_wind`, or socketed)*: Renders X-ray rest skeleton, RGB socket axis gizmos + semantic proxies, archetype ROM stress poses (or `COLOR_0` R/G/B/A wind heatmaps), and telemetry card into `04_eval/rig_eval_sheet.png`.
4. **Fresh Vision Judge**: Inspects `contact_sheet.png` (and `rig_eval_sheet.png` when present) against `01_brief/prompt.md` and `inspos/` using `_shared/evals/3d-rubric.md` (including `RIG_ALIGNMENT`, `DEFORMATION_CLEANLINESS`, and `SOCKET_PLACEMENT_AND_ORIENTATION` when applicable) and writes `04_eval/visual_eval.md`.
5. **Gate (`eval_gate.py`)**: Records attempt in `04_eval/history.jsonl` and writes `04_eval/check.md`.

## Routing & Escalation

- `fail: 02_generate - ...`: fix geometry/silhouette/materials, skeleton hierarchy/bone budgets/naming, or socket specs/placement in `02_generate/raw.glb` and re-run `03_normalize` → `04_eval` (takes precedence over `03_normalize` when both fail).
- `fail: 03_normalize - ...`: fix scale/pivot/transforms/UVs/POT textures, weight normalization, IBMs, bone scale, or socket basis transforms in `03_normalize/normalized.glb` and re-run `04_eval`.
- `fail: escalate - max iterations (<N>) reached`: stop automated retries and request human review (or `--override-pass` if Tier 1 passed).
