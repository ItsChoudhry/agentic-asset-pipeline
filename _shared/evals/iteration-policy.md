# Evaluation Gate & Mandatory JSON Feedback Loop Policy

Enforced by `_tools/eval_gate.py` and `_tools/eval_feedback.py` using thresholds from the asset's profile (`[eval_thresholds]` and `[rlvr_gates]`). *(Animation and scene evaluation are deprecated and archived in `abandoned-animation-pipeline/`.)*

## Gate Conditions

1. **Tier 1 (Deterministic + Geometric Precision)**: `04_eval/metrics.json` MUST have `passed == true` (`100%` of Raylib, rigging/skinning, and geometric precision rules passing — including `MESH_CLIPPING_INTERPENETRATION`, `MESH_GEOMETRIC_DISTORTION_MANIFOLD`, `MESH_ORIENTATION_ALIGNMENT`, and `MESH_FEATURE_PROMINENCE` when enforced by profile).
2. **Tier 2 (Visual Judge)**: `04_eval/visual_eval.md` MUST be authored in a fresh judge context (`require_fresh_judge_context = true`) with `verdict == "pass"`, `route_on_fail == "none"`, and every criterion in `criteria` set to `"pass"`.
3. **Human Override (`--override-pass`)**: Allowed only when Tier 1 passes and a human explicitly overrides a Tier 2 visual failure; appends `"override": true` to `04_eval/history.jsonl` and logs a calibration record to `evals/calibration_log.jsonl`.

## Mandatory JSON Feedback Loop (`04_eval/feedback_loop.json`)

Every evaluation pass MUST emit `assets/<id>/04_eval/feedback_loop.json` (conforming to [eval-feedback.schema.json](../schemas/eval-feedback.schema.json)) and append an entry to `04_eval/feedback_history.jsonl`:

1. **On Failure (`eval_gate.py` exits `1`)**: `_tools/eval_gate.py` automatically invokes `_tools/eval_feedback.py` to serialize all failed deterministic rules and failed visual criteria into structured `prompt_modifiers` (`positive_additions`, `negative_additions`, `geometry_repair_actions`, `compiled_prompt`) and `generation_overrides` (`octree_resolution`, `face_count`, `remesh_watertight`, `carve_clipping_clearance`, `boost_face_detail_pass`, `rerun_skin_weights`).
2. **Before Next Generation Pass**: The `02_generate` agent or training/generation script MUST programmatically consume `04_eval/feedback_loop.json` via `python3 -I _tools/eval_feedback.py apply --feedback assets/<id>/04_eval/feedback_loop.json --prompt assets/<id>/01_brief/prompt.md --out assets/<id>/02_generate/applied_feedback.json` (or automatically via `_tools/gen3d_client.py --feedback-json ...`) and apply every positive/negative modifier and geometry override before regenerating `raw.glb`.

## Failure Routing (`attempt < max_iterations`, default `max_iterations = 3`)

| Failure Source | `route_on_fail` | Fix Scope |
|---|---|---|
| Silhouette, proportions, style, clipping (`MESH_CLIPPING_INTERPENETRATION`), non-manifold/distortion (`MESH_GEOMETRIC_DISTORTION_MANIFOLD`), orientation (`MESH_ORIENTATION_ALIGNMENT`), feature prominence (`MESH_FEATURE_PROMINENCE`), `MESH_NON_EMPTY`, `MESH_LIMB_SEPARATION`, or `MESH_OPEN_BOUNDARY_SEAMS` | `02_generate` | Consume `04_eval/feedback_loop.json` and regenerate `raw.glb` / `raw.png` |
| Rig/socket structure (`RIG_SINGLE_SKIN`, `RIG_BONE_BUDGET`, `RIG_BONE_NAMES_RAYLIB`, `RIG_ALL_PRIMITIVES_SKINNED`, `RIG_HIERARCHY_VALID`, `RIG_BONE_CONTAINMENT`, `RIG_VOLUMETRIC_COVERAGE`, `RIG_BILATERAL_BLEED`, `RIG_STRESS_DEFORMATION`, `SOCKET_SPEC_COMPLETE`, `SOCKET_PARENT_EXISTS`, `SOCKET_BOUNDS_SANITY`) or visual `RIG_ALIGNMENT`, `DEFORMATION_CLEANLINESS`, `SOCKET_PLACEMENT_AND_ORIENTATION` | `02_generate` | Consume `04_eval/feedback_loop.json` and fix rig/topology/skinning/sockets in `raw.glb` |
| 3D scale, pivot, transforms, normals, UVs, poly budget, POT texture resize, GLB flags, or `TEX_FACE_TEXEL_RATIO`, `TEX_ALBEDO_DELIGHT`, `MAT_ROUGHNESS_SPREAD`, `RIG_WEIGHT_LIMIT_4`, `RIG_WEIGHT_NORMALIZED`, `RIG_IBM_FINITE_AND_MATCH`, `RIG_BONE_SCALE_CLEAN`, `SOCKET_TRANSFORM_VALID` | `03_normalize` | Re-normalize `raw.glb` → `normalized.glb` |
| 2D dimensions, POT padding, trim/margin, pixel-art resample, alpha fringe cleanup | `03_process` | Re-process `raw.png` → `processed.png` |

- When both `02_generate`-routed and `03_normalize`-routed deterministic failures occur, `02_generate` takes strict precedence.

## Gate Verdict Output

- If **both** Tier 1 and Tier 2 pass, `check.md` starts with `pass` (exit `0`).
- If any check fails and `attempt < max_iterations`, `check.md` starts with `fail: <route_on_fail> - <summary>` (exit `1`) and writes `feedback_json: 04_eval/feedback_loop.json`.
- If `attempt >= max_iterations` (default `3`), `check.md` starts with `fail: escalate - max iterations (<N>) reached` (exit `1`) and halts for human intervention.
