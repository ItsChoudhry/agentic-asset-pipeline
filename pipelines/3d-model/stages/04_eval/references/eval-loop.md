# Static 3D Evaluation & JSON Feedback Loop

Two-tier verification guarantees Raylib binary compatibility, geometric precision, clean rigging/skinning, and visual fidelity before export — with every failure logged as structured JSON prompt modifiers for the next generation pass.

## Tier 1 & Tier 2 Sequence

1. **Deterministic + Geometric Precision (`validate_3d.py`)**: Runs GLTF container rules, Raylib mesh/texture/material rules, `RIG_*` + `SOCKET_*` rules, and static geometric precision evals (`MESH_CLIPPING_INTERPENETRATION`, `MESH_GEOMETRIC_DISTORTION_MANIFOLD`, `MESH_ORIENTATION_ALIGNMENT`, `MESH_FEATURE_PROMINENCE`) into `04_eval/metrics.json`.
2. **Turntable (`render_turntable.py`)**: Renders 6 angle views (`front`, `back`, `left`, `right`, `top`, `3/4 hero`) + clay normal + wireframe (+ 1:1 Face/Hair close-ups on `high-poly` characters) into `04_eval/contact_sheet.png` and `04_eval/preview.png`.
3. **Rig & Socket Sheet (`render_rig_eval.py`)** *(required when rigged, `foliage_vertex_wind`, or socketed)*: Renders X-ray rest skeleton, RGB socket axis gizmos, and ROM stress poses into `04_eval/rig_eval_sheet.png`.
4. **Fresh Vision Judge**: Inspects `contact_sheet.png` (and `rig_eval_sheet.png`) against `01_brief/prompt.md` and `inspos/` using `_shared/evals/3d-rubric.md` and writes `04_eval/visual_eval.md`.
5. **Gate & Mandatory JSON Feedback (`eval_gate.py` + `eval_feedback.py`)**: Records attempt in `04_eval/history.jsonl`, emits `04_eval/feedback_loop.json` (and `feedback_history.jsonl`), and writes `04_eval/check.md`.

## Routing, Feedback Consumption & Escalation

- `fail: 02_generate - ...`: MUST programmatically consume `04_eval/feedback_loop.json` via `_tools/eval_feedback.py apply` (or `_tools/gen3d_client.py --feedback-json`) to inject failure-driven prompt modifiers and repair overrides before regenerating `02_generate/raw.glb`, then re-run `03_normalize` → `04_eval`.
- `fail: 03_normalize - ...`: fix scale/pivot/transforms/UVs/POT textures, weight normalization, IBMs, bone scale, or socket basis transforms in `03_normalize/normalized.glb` and re-run `04_eval`.
- `fail: escalate - max iterations (<N>) reached`: stop automated retries and request human review (or `--override-pass` if Tier 1 passed).
