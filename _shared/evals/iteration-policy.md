# Evaluation Gate & Mandatory JSON Feedback Loop Policy

Enforced by `_tools/eval_gate.py` and `_tools/eval_feedback.py` using thresholds from the asset's profile (`[eval_thresholds]` and `[rlvr_gates]`). *(Animation and scene evaluation are deprecated and archived in `abandoned-animation-pipeline/`.)*

## Gate Conditions

1. **Tier 1 (Deterministic + Geometric Precision)**: `04_eval/metrics.json` MUST have `passed == true` (`100%` of Raylib, rigging/skinning, and geometric precision rules passing — including `MESH_CLIPPING_INTERPENETRATION`, `MESH_GEOMETRIC_DISTORTION_MANIFOLD`, `MESH_ORIENTATION_ALIGNMENT`, and `MESH_FEATURE_PROMINENCE` when enforced by profile).
2. **Tier 2 (Visual Judge)**: `04_eval/visual_eval.md` MUST be authored in a fresh judge context (`require_fresh_judge_context = true`) with `verdict == "pass"`, `route_on_fail == "none"`, and every criterion in `criteria` set to `"pass"`.
3. **Human Override (`--override-pass`)**: Allowed only when Tier 1 passes and a human explicitly overrides a Tier 2 visual failure; appends `"override": true` to `04_eval/history.jsonl` and logs a calibration record to `evals/calibration_log.jsonl`.

## Mandatory JSON Feedback & Upstream Root-Cause Send-Back Loop (`04_eval/feedback_loop.json` → `<stage>/kitchen_ticket.json`)

Every evaluation pass (and any mid-pipeline `03_normalize` rejection) MUST emit `assets/<id>/04_eval/feedback_loop.json` (conforming to [eval-feedback.schema.json](../schemas/eval-feedback.schema.json)) with an explicit `routing_decision` and append an entry to `04_eval/feedback_history.jsonl`:

1. **Root-Cause Stage Decision (`_tools/eval_feedback.py:decide_root_cause_stage`)**:
   - **Upstream-First Precedence**: When failures span multiple stages, always send back to the earliest owning stage (`01_brief` before `02_generate` before `03_normalize`).
   - **Cross-Stage Root-Cause Inference**: Late-discovered defects trace back to their upstream source (e.g., limb-separation/bleed + silhouette/likeness mismatch routes to `01_brief`; empty/multi-armature raw mesh discovered in `03_normalize` sends a ticket back to `02_generate`).
   - **Repeat-Failure Upstream Escalation**: Consecutive failures on the same rule family escalate one stage upstream (`03_normalize` repeat → `02_generate`; `02_generate` repeat on clipping/feature/silhouette/likeness → `01_brief`).
2. **Direct Stage Redo (No Rogue Stage)**: `_tools/eval_gate.py` dispatches `<root_cause_stage>/kitchen_ticket.json` directly into `01_brief/`, `02_generate/`, or `03_normalize/`. That stage natively consumes its ticket + existing asset (`normalize_3d.py` auto-reads `03_normalize/kitchen_ticket.json`; `02_generate` consumes `02_generate/kitchen_ticket.json` via `eval_feedback.py apply` / `gen3d_client.py`), redoes its work, and flows back forward through the normal 5-stage line.
3. **Auto-Cleanup on Pass**: When `eval_gate.py` passes (`exit 0`), all stale `kitchen_ticket.json` files across stages are cleared automatically.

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
