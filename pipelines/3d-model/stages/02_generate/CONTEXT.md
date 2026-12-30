# 02_generate - produce raw static 3D geometry, sculpt, rig & skin

One job: generate `assets/{id}/02_generate/raw.glb` from the approved brief (consuming `04_eval/feedback_loop.json` on retries) and verify non-empty geometry.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/01_brief/prompt.md`
- Working (this run): `../../../../assets/{id}/01_brief/check.md`
- Working (retry only): `../../../../assets/{id}/04_eval/feedback_loop.json`
- Reference (every run): `references/lane-bpy.md`
- Reference (every run): `references/lane-colab-gen3d.md`
- Reference (every run): `../../../../_shared/specs/3d-raylib-rules.md`
- Reference (every run): `../../../../_shared/specs/3d-rig-socket-rules.md`

Do NOT load: `03_normalize/`, `04_eval/visual_eval.md`, `_shared/evals/`, or files outside this repository.

## Process
1. Confirm `assets/<id>/01_brief/check.md` starts with `pass`; if not, stop.
2. **Mandatory JSON Feedback Consumption (on retries)**: Whenever `assets/<id>/04_eval/feedback_loop.json` exists with `"passed": false`, run `python3 -I _tools/eval_feedback.py apply --feedback assets/<id>/04_eval/feedback_loop.json --prompt assets/<id>/01_brief/prompt.md --out assets/<id>/02_generate/applied_feedback.json` and apply its `compiled_prompt`, `negative_prompt`, and `generation_overrides` before generating.
3. Choose the profile-driven generation lane from `[generation_profiles.<category>]`:
   - **`colab-gen3d` (DEFAULT for `high-poly` hero characters & sculpted objects)** (`references/lane-colab-gen3d.md`): offload static 3D sculpting + 2K PBR texture painting to Google Colab (`Hunyuan3D-2.1` / `TRELLIS.2` via `_tools/gen3d_client.py`, which consumes `--feedback-json` automatically), then rig and skin via `_tools/rig_client.py` (`Make-It-Animatable`) or `_tools/blender/autorig_3d.py`.
   - **`local-bpy` (DEFAULT for `modular-prop`, `default-lowpoly`, `raylib-retro`, and exact architectural environments)** (`references/lane-bpy.md`): deterministic procedural modeling, exact grid-snapped bevels, and sockets.
4. Apply all constructive non-Armature mesh modifiers (`Mirror`, `Bevel`, `Solidify`, etc.) before rigging/export, then export raw geometry to `assets/<id>/02_generate/raw.glb` via `kit.export_glb(..., rigged=...)`.
5. Run `_tools/run_blender.sh --python _tools/blender/inspect_raw.py -- --input assets/<id>/02_generate/raw.glb --out-check assets/<id>/02_generate/check.md`.

## Outputs
- `assets/<id>/02_generate/raw.glb`
- `assets/<id>/02_generate/applied_feedback.json` *(mandatory on retry passes)*
- `assets/<id>/02_generate/check.md`

## Check
`_tools/blender/inspect_raw.py` verifies `>= 1` mesh object and `> 0` faces (plus reports armature/bone and socket counts), writing `pass` or `fail: <why>` to `assets/<id>/02_generate/check.md`.
