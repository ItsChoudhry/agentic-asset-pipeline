# 02_generate - produce raw 3D geometry

One job: generate `assets/{id}/02_generate/raw.glb` locally from the approved brief and verify non-empty geometry.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/01_brief/prompt.md`
- Working (this run): `../../../../assets/{id}/01_brief/check.md`
- Reference (every run): `references/lane-bpy.md`
- Reference (every run): `../../../../_shared/specs/3d-raylib-rules.md`

Do NOT load: `03_normalize/`, `04_eval/`, `_shared/evals/`, or files outside this repository.

## Process
1. Confirm `assets/<id>/01_brief/check.md` starts with `pass`; if not, stop.
2. Build or import the asset locally in Blender 5.3 following `references/lane-bpy.md` (using `_tools/blender/kit.py` helpers and Blender 5.3 `Principled BSDF` sockets).
3. Export raw geometry to `assets/<id>/02_generate/raw.glb`.
4. Run `_tools/run_blender.sh --python _tools/blender/inspect_raw.py -- --input assets/<id>/02_generate/raw.glb --out-check assets/<id>/02_generate/check.md`.

## Outputs
- `assets/<id>/02_generate/raw.glb`
- `assets/<id>/02_generate/check.md`

## Check
`_tools/blender/inspect_raw.py` verifies `>= 1` mesh object and `> 0` faces, writing `pass` or `fail: <why>` to `assets/<id>/02_generate/check.md`.
