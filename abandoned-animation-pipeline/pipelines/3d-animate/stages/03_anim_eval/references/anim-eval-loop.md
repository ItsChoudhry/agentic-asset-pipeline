# Animation Evaluation Loop

Two-tier verification guarantees Raylib animation compatibility, zero floor clipping, loop closure, and visual craft before merging or export.

## Tier 1 & Tier 2 Sequence

1. **Deterministic (`validate_3d.py` / `validate_gltf.py`)**: Checks `ANIM_CLIPS_VALID`, `ANIM_TARGETS_VALID`, `ANIM_SAMPLERS_CLEAN`, `ANIM_BONE_SCALE_CLEAN`, `ANIM_LOOP_CONTINUITY`, and `ANIM_FLOOR_CONTACT_SANITY` into `metrics.json`.
2. **Visual QA Render (`render_anim_eval.py`)**: Produces `anim_<clip>_sheet.png` (3/4 Hero 8-frame filmstrip with motion arcs + Side profile with `y=0` floor datum + optional `ref_strip` beat comparison + Start/End loop ghost overlay) and `anim_<clip>.gif` (plus optional `.mp4`).
3. **Fresh Vision Judge**: Reviews sheet + GIF in a fresh context against `brief.md` and `3d-anim-rubric.md`, writing `visual_eval.md` (`ANIM_INTENT_AND_REF_MATCH`, `ANIM_SILHOUETTE_AND_ARCS`, `ANIM_WEIGHT_AND_CONTACT`, `ANIM_DEFORMATION_AND_SOCKETS`, `ANIM_LOOP_AND_TIMING`, plus `SCENE_CHOREOGRAPHY_COHESION` for scenes).
4. **Gate (`eval_gate.py`)**: Logs attempt to `history.jsonl` and writes `check.md`.

## Routing & Escalation

- `fail: 01_anim_brief - ...`: adjust clip timing, loop flag, or reference beats in `brief.md`.
- `fail: 02_author - ...` (or `02_choreo` for scenes): fix `motion_plan.json` poses/IK/secondary dynamics/events or `scene_plan.json` staging/timing, re-compile, and re-run `03_anim_eval`.
- `fail: escalate - max iterations (<N>) reached`: stop automated retries and request human review (or `--override-pass` if Tier 1 passed).
