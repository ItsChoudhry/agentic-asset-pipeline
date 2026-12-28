# Asset Factory — Umbrella Map

Three production pipelines ([3d-model](pipelines/3d-model/CONTEXT.md), optional [3d-animate](pipelines/3d-animate/CONTEXT.md), and [2d-asset](pipelines/2d-asset/CONTEXT.md)) and the [studio](studio/CONTEXT.md) intake layer share a single [_shared](_shared/CONTEXT.md) factory and write records into `assets/`, `packs/`, and `scenes/`.

## Pipelines

| Kind | Entry | Stages |
|---|---|---|
| `3d` | [pipelines/3d-model/CONTEXT.md](pipelines/3d-model/CONTEXT.md) | `01_brief` → `02_generate` → `03_normalize` → `04_eval` → `05_export` |
| `3d-anim` | [pipelines/3d-animate/CONTEXT.md](pipelines/3d-animate/CONTEXT.md) | `01_anim_brief` → `02_author` → `03_anim_eval` → `04_anim_export` |
| `2d` | [pipelines/2d-asset/CONTEXT.md](pipelines/2d-asset/CONTEXT.md) | `01_brief` → `02_generate` → `03_process` → `04_eval` → `05_export` |

## Record Structure & Stage Artifacts

Instantiate new assets via `python3 -I _tools/new_asset.py <id> --kind {3d,2d} --category <cat>` (never from scratch), animation clips via `_tools/new_animation.py <id> --clip <name>`, and scenes via `_tools/new_scene.py <scene-id>`.

- `assets/<id>/CONTEXT.md` YAML frontmatter: `id`, `kind` (`3d|2d`), `category`, `profile`, `target_game`, `pack`, `status`, `pivot` (`3d`), `target_dimensions_m` (`3d`) or `target_size_px` (`2d`).
- `01_brief/`: `prompt.md`, `inspos/`, optional `concept.png`, `check.md` (human kickoff gate).
- `02_generate/`: `raw.glb` (3D) or `raw.png` (2D), `check.md`.
- `03_normalize/` (3D): `normalized.glb`, `check.md`. `03_process/` (2D): `processed.png`, `check.md`.
- `04_eval/`: `metrics.json`, `preview.png`, `contact_sheet.png`, `visual_eval.md`, `history.jsonl`, `check.md`.
- `05_export/`: `check.md` (human sign-off) → writes `exports/<profile>/<id>/` (`<id>.glb` or `<id>.png`, `preview.png`, `manifest.json`).
- `06_animate/` *(optional 3D)*: `clips/<clip>/` (`brief.md`, `ref/`, `motion_plan.json`, `clip.glb`, `clip_meta.json`, `metrics.json`, `anim_<clip>_sheet.png`, `anim_<clip>.gif`, `visual_eval.md`, `history.jsonl`, `check.md`), `merged/` (`animated.glb`, `clips_meta.json`, `metrics.json`), `check.md`.
- `packs/<pack-id>/CONTEXT.md`: `id`, `profile`, `status` (`active|completed`), `style_anchor`, `assets`.
- `scenes/<scene-id>/`: `CONTEXT.md`, `01_brief/`, `02_choreo/`, `03_eval/`, `04_export/` → writes `exports/<profile>/scenes/<scene-id>/`.

## Status Rules

Disk state is canonical (`python3 -I _tools/status.py`):
- `status` values: `briefed` | `generating` | `normalizing` | `evaluating` | `passed` | `exported` | `escalated`.
- Automated checks write `check.md` whose first line is `pass` or `fail: <why>`.
- Rebuild `assets/_index.md` and `packs/_index.md` only via `python3 -I _tools/index.py`; never hand-edit `_index.md`.

## Invariant Notes

- **Multi-agent fan-out**: [studio/CONTEXT.md](studio/CONTEXT.md) dispatches parallel per-asset workers strictly scoped to disjoint `assets/<id>/` folders after `01_brief/check.md` passes.
- **Blender 5.3 runtime**: Always invoke Blender through `_tools/run_blender.sh` (pins `PATH="/usr/bin:/bin"` to avoid `uv` Python shadowing).
- **Local-only v1**: All generation and validation runs locally; never modify files outside this repository.
