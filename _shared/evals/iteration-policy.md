# Evaluation Gate & Iteration Policy

Enforced by `_tools/eval_gate.py` using thresholds from the asset's profile (`[eval_thresholds]`).

## Gate Conditions

1. **Tier 1 (Deterministic)**: `04_eval/metrics.json` MUST have `passed == true` (`100%` of rules passing).
2. **Tier 2 (Visual Judge)**: `04_eval/visual_eval.md` MUST be authored in a fresh judge context (`require_fresh_judge_context = true`) with `verdict == "pass"`, `route_on_fail == "none"`, and every criterion in `criteria` set to `"pass"`.
3. **Human Override (`--override-pass`)**: Allowed only when Tier 1 passes and a human explicitly overrides a Tier 2 visual failure; appends `"override": true` to `04_eval/history.jsonl` and logs a calibration record to `evals/calibration_log.jsonl`.

## Failure Routing (`attempt < max_iterations`, default `max_iterations = 3`)

| Failure Source | `route_on_fail` | Fix Scope |
|---|---|---|
| Silhouette, proportions, style, base material/texture generation, or `MESH_NON_EMPTY` / `MESH_LIMB_SEPARATION` / missing topology | `02_generate` | Regenerate `raw.glb` / `raw.png` |
| Rig/socket structure (`RIG_SINGLE_SKIN`, `RIG_BONE_BUDGET`, `RIG_BONE_NAMES_RAYLIB`, `RIG_ALL_PRIMITIVES_SKINNED`, `RIG_HIERARCHY_VALID`, `RIG_BONE_CONTAINMENT`, `RIG_VOLUMETRIC_COVERAGE`, `RIG_BILATERAL_BLEED`, `RIG_STRESS_DEFORMATION`, `SOCKET_SPEC_COMPLETE`, `SOCKET_PARENT_EXISTS`, `SOCKET_BOUNDS_SANITY`) or visual `RIG_ALIGNMENT`, `DEFORMATION_CLEANLINESS`, `SOCKET_PLACEMENT_AND_ORIENTATION` | `02_generate` | Fix rig/topology/skinning/sockets in `raw.glb` |
| 3D scale, pivot, transforms, normals, UVs, poly budget, POT texture resize, GLB flags, or `TEX_FACE_TEXEL_RATIO`, `TEX_ALBEDO_DELIGHT`, `MAT_ROUGHNESS_SPREAD`, `RIG_WEIGHT_LIMIT_4`, `RIG_WEIGHT_NORMALIZED`, `RIG_IBM_FINITE_AND_MATCH`, `RIG_BONE_SCALE_CLEAN`, `SOCKET_TRANSFORM_VALID` | `03_normalize` | Re-normalize `raw.glb` → `normalized.glb` |
| 2D dimensions, POT padding, trim/margin, pixel-art resample, alpha fringe cleanup | `03_process` | Re-process `raw.png` → `processed.png` |

- When both `02_generate`-routed and `03_normalize`-routed deterministic failures occur, `02_generate` takes strict precedence.

## Animation & Scene Gate Routing (`--clip`, `--merged`, `--scene`)

Evaluated by `_tools/eval_gate.py` against [3d-anim-rubric.md](3d-anim-rubric.md) and [3d-anim-rules.md](../specs/3d-anim-rules.md) under the same `max_iterations` (default `3`) escalation and `--override-pass` rules:

| Mode | Failure Source | `route_on_fail` | Fix Scope |
|---|---|---|---|
| `--clip <name>` | `ANIM_MANIFEST_SYNC` | `04_anim_export` | Re-sync clip/merged manifest & metadata |
| `--clip <name>` | Other `ANIM_*`, `RIG_*`, `SOCKET_*`, or visual animation failure (`ANIM_SILHOUETTE_AND_ARCS`, `ANIM_WEIGHT_AND_CONTACT`, `ANIM_DEFORMATION_AND_SOCKETS`, `ANIM_LOOP_AND_TIMING`) | `02_author` | Fix `motion_plan.json` poses, IK, secondary chains, or loop seam in `clip.glb` |
| `--clip <name>` | Visual `ANIM_INTENT_AND_REF_MATCH` brief/ref mismatch | `01_anim_brief` | Revise clip `brief.md` or reference beats |
| `--clip <name>` | Visual defect rooted in base mesh, weight painting, or socket placement | `02_generate` | Fix base rig/skinning/sockets upstream |
| `--scene <scene-id>` | Staging, camera, timing, mating, or `SCENE_CHOREOGRAPHY_COHESION` failure | `02_choreo` | Re-choreograph `scene.blend` / timeline / camera |
| `--scene <scene-id>` | Scene brief/cast intent mismatch | `01_anim_brief` | Revise scene `01_brief/prompt.md` or cast list |
| `--scene <scene-id>` | Scene manifest or export packaging error | `04_anim_export` | Re-export `scene_manifest.json` / previews |

- **`--clip <name>`**: Reads/writes `assets/<id>/06_animate/clips/<clip>/` (`metrics.json`, `visual_eval.md`, `history.jsonl`, `check.md`); `valid_routes` for visual evaluation are `01_anim_brief`, `02_author`, `02_generate` (default `02_author`).
- **`--merged`** *(run during `04_anim_export`)*: Verifies `06_animate/merged/metrics.json` `passed == true`, every clip in `06_animate/merged/clips_meta.json` has `06_animate/clips/<clip>/check.md` starting with `pass` (plus human sign-off or `--force`), and writes `06_animate/check.md`.
- **`--scene <scene-id>`**: Reads/writes `scenes/<scene-id>/03_eval/`; `valid_routes` for visual evaluation are `01_anim_brief`, `02_choreo`, `04_anim_export` (default `02_choreo`).

## Gate Verdict Output

- If **both** Tier 1 and Tier 2 pass, `check.md` starts with `pass` (exit `0`).
- If any check fails and `attempt < max_iterations`, `check.md` starts with `fail: <route_on_fail> - <summary>` (exit `1`).
- If `attempt >= max_iterations` (default `3`), `check.md` starts with `fail: escalate - max iterations (<N>) reached` (exit `1`) and halts for human intervention.
