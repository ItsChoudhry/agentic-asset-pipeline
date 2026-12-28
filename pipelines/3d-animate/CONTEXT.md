# 3D Animation & Scene Choreography Pipeline

Optional post-normalization sub-pipeline that authors Raylib-ready skeletal/articulated animation clips on verified 3D assets (`assets/<id>/06_animate/`) or choreographs multi-asset scenes (`scenes/<scene-id>/`).

## Modes & Entry Points

| Mode | Record Path | Scaffold Tool |
|---|---|---|
| Single-asset clip | `assets/<id>/06_animate/clips/<clip>/` | `python3 -I _tools/new_animation.py <id> --clip <name>` |
| Multi-asset scene | `scenes/<scene-id>/` | `python3 -I _tools/new_scene.py <scene-id>` |

## Stages

| Order | Stage | Purpose | Gate |
|---|---|---|---|
| 1 | [01_anim_brief](stages/01_anim_brief/CONTEXT.md) | Lock clip/scene brief, timing, loop, and optional video/GIF reference | `brief.md` + optional `ref_meta.json` |
| 2 | [02_author](stages/02_author/CONTEXT.md) | Compile `motion_plan.json` -> `clip.glb`, or assemble `scene.blend` + `scene_manifest.json` | `anim_dsl.py` / `scene_choreo.py` |
| 3 | [03_anim_eval](stages/03_anim_eval/CONTEXT.md) | Deterministic `ANIM_*` checks + sheet/GIF render + fresh Vision Judge | `eval_gate.py --clip` / `--scene` |
| 4 | [04_anim_export](stages/04_anim_export/CONTEXT.md) | Merge passing clips (`animated.glb`), verify `--merged`, export manifest/scene | `export_asset.py --with-animations` / scene export |

## Rules

- Never overwrite `assets/<id>/01_brief/`..`05_export/`; write per-asset animation outputs solely under `assets/<id>/06_animate/`.
- Canonical `+Y` up, `+Z` forward, `+X` character-left, meters, and degrees in all plans and manifests.
- Invoke Blender 5.3 solely via `_tools/run_blender.sh` (with `BypassSandbox: true`).
- Never advance past a stage whose `check.md` does not start with `pass`.
