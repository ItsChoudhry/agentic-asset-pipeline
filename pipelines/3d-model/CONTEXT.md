# 3D Model Pipeline

Produces Raylib-ready `.glb` assets (`prop`, `character`, `environment`) from an approved brief using local Blender 5.3 (`+Y` up, `+Z` forward, meters).

## Stages

| Order | Stage | Purpose | Gate |
|---|---|---|---|
| 1 | [01_brief](stages/01_brief/CONTEXT.md) | Lock prompt, scale, pivot, and inspos | Human `01_brief/check.md` |
| 2 | [02_generate](stages/02_generate/CONTEXT.md) | Generate raw `.glb` via local `bpy` lane | `inspect_raw.py` |
| 3 | [03_normalize](stages/03_normalize/CONTEXT.md) | Pivot, scale, transforms, normals, UVs, POT textures | `normalize_3d.py` |
| 4 | [04_eval](stages/04_eval/CONTEXT.md) | Deterministic GLTF/3D rules + turntable Vision Judge | `eval_gate.py` |
| 5 | [05_export](stages/05_export/CONTEXT.md) | Human sign-off and Raylib `manifest.json` export | `export_asset.py` |

## Rules

- Run each stage inside its own `CONTEXT.md`; load only the inputs that stage declares.
- Invoke Blender solely via `_tools/run_blender.sh` (with `BypassSandbox: true`).
- Never advance past a stage whose `check.md` does not start with `pass`.
