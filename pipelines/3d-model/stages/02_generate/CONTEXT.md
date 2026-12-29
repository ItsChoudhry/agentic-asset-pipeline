# 02_generate - produce raw 3D geometry

One job: generate `assets/{id}/02_generate/raw.glb` locally from the approved brief and verify non-empty geometry.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/01_brief/prompt.md`
- Working (this run): `../../../../assets/{id}/01_brief/check.md`
- Reference (every run): `references/lane-bpy.md`
- Reference (every run): `references/lane-colab-gen3d.md`
- Reference (every run): `../../../../_shared/specs/3d-raylib-rules.md`
- Reference (every run): `../../../../_shared/specs/3d-rig-socket-rules.md`

Do NOT load: `03_normalize/`, `04_eval/`, `_shared/evals/`, or files outside this repository.

## Process
1. Confirm `assets/<id>/01_brief/check.md` starts with `pass`; if not, stop.
2. Choose the generation lane:
   - **`colab-gen3d` (DEFAULT for `high-poly` & organic sculpted assets)** (`references/lane-colab-gen3d.md`): offload 3D sculpting + 2K PBR texture painting to your Google AI Ultra Colab GPU (`Hunyuan3D-2.1` via `_tools/gen3d_client.py`) and run `_tools/blender/autorig_3d.py` locally for UV-preserving decimation, landmark-fitted humanoid rigging, and sockets.
   - **`local-bpy`** (`references/lane-bpy.md`): only for low-poly assets or exact-dimension geometric/mechanical pieces (e.g., flat ground tiles, simple modular walls) where procedural math is cleaner than neural sculpting.
3. Apply all constructive non-Armature mesh modifiers (`Mirror`, `Bevel`, `Solidify`, etc.) before rigging/export, then export raw geometry to `assets/<id>/02_generate/raw.glb` via `kit.export_glb(..., rigged=...)`.
4. Run `_tools/run_blender.sh --python _tools/blender/inspect_raw.py -- --input assets/<id>/02_generate/raw.glb --out-check assets/<id>/02_generate/check.md`.

## Outputs
- `assets/<id>/02_generate/raw.glb`
- `assets/<id>/02_generate/check.md`

## Check
`_tools/blender/inspect_raw.py` verifies `>= 1` mesh object and `> 0` faces (plus reports armature/bone and socket counts), writing `pass` or `fail: <why>` to `assets/<id>/02_generate/check.md`.
