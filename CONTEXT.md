# agentic-asset-pipeline — Umbrella Map

Two active production pipelines ([3d-model](pipelines/3d-model/CONTEXT.md) for static 3D meshes, sculpting, rigging, and skinning, and [2d-asset](pipelines/2d-asset/CONTEXT.md)) and the [studio](studio/CONTEXT.md) intake layer share a single [_shared](_shared/CONTEXT.md) factory and write records into `assets/` and `packs/`.

> **Deprecated:** The 3D animation and multi-asset scene choreography pipeline is abandoned and out of scope — archived in `abandoned-animation-pipeline/`.

## Pipelines

| Kind | Entry | Stages |
|---|---|---|
| `3d` | [pipelines/3d-model/CONTEXT.md](pipelines/3d-model/CONTEXT.md) | `01_brief` → `02_generate` → `03_normalize` → `04_eval` → `05_export` |
| `2d` | [pipelines/2d-asset/CONTEXT.md](pipelines/2d-asset/CONTEXT.md) | `01_brief` → `02_generate` → `03_process` → `04_eval` → `05_export` |

## Record Structure & Stage Artifacts

Instantiate new assets via `python3 -I _tools/new_asset.py <id> --kind {3d,2d} --category <cat> --profile <profile>` (never from scratch). Supported 3D categories are `character`, `environment`, `object` (and `prop` alias); distinct profiles separate high-poly hero assets (`high-poly`) from modular prop generation (`modular-prop`, `default-lowpoly`, `raylib-retro`).

- `assets/<id>/CONTEXT.md` YAML frontmatter: `id`, `kind` (`3d|2d`), `category`, `profile`, `target_game`, `pack`, `status`, `pivot` (`3d`), `target_dimensions_m` (`3d`) or `target_size_px` (`2d`).
- `01_brief/`: `prompt.md`, `inspos/`, optional `concept.png`, `check.md` (human kickoff gate).
- `02_generate/`: `raw.glb` (3D) or `raw.png` (2D), optional `applied_feedback.json` (on retries), `check.md`.
- `03_normalize/` (3D): `normalized.glb`, `check.md`. `03_process/` (2D): `processed.png`, `check.md`.
- `04_eval/`: `metrics.json`, `feedback_loop.json`, `feedback_history.jsonl`, `preview.png`, `contact_sheet.png`, optional `rig_eval_sheet.png`, `visual_eval.md`, `history.jsonl`, `check.md`.
- `05_export/`: `check.md` (human sign-off) → writes `exports/<profile>/<id>/` (`<id>.glb` or `<id>.png`, `preview.png`, `manifest.json`).
- `packs/<pack-id>/CONTEXT.md`: `id`, `profile`, `status` (`active|completed`), `style_anchor`, `assets`.

## Status Rules

Disk state is canonical (`python3 -I _tools/status.py`):
- `status` values: `briefed` | `generating` | `normalizing` | `evaluating` | `passed` | `exported` | `escalated`.
- Automated checks write `check.md` whose first line is `pass` or `fail: <why>`.
- Every eval pass writes `04_eval/feedback_loop.json`; failures MUST be consumed programmatically via `_tools/eval_feedback.py` as prompt modifiers on the next generation pass.
- Rebuild `assets/_index.md` and `packs/_index.md` only via `python3 -I _tools/index.py`; never hand-edit `_index.md`.

## Invariant Notes

- **Multi-agent fan-out**: [studio/CONTEXT.md](studio/CONTEXT.md) dispatches parallel per-asset workers strictly scoped to disjoint `assets/<id>/` folders after `01_brief/check.md` passes.
- **Blender 5.3 runtime**: Always invoke Blender through `_tools/run_blender.sh` (pins `PATH="/usr/bin:/bin"` to avoid `uv` Python shadowing).
- **Workspace boundary**: Never modify files outside this repository.
