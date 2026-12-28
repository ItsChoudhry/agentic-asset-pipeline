# Studio - Intake, Direction & Production Orchestration

One job: turn a user's prompt, inspiration files, or multi-asset pack request into approved `01_brief/` records and dispatch per-asset pipeline execution.

## Inputs
- Working (this run): `../assets/{id}/CONTEXT.md`
- Working (this run): `../packs/{pack-id}/CONTEXT.md`
- Working (this run): `../scenes/{scene-id}/CONTEXT.md`
- Reference (every run): `references/intake-playbook.md`
- Reference (every run): `references/production-orchestration.md`
- Reference (every run): `../_shared/profiles/default-lowpoly.toml`
- Reference (every run): `../_shared/profiles/raylib-retro.toml`

Do NOT load: `_shared/schemas/`, `_shared/evals/`, stage `03_*`/`04_*`/`05_*` contracts, or files outside this repository.

## Process
1. Read `references/intake-playbook.md`. Clarify only missing essentials (kind `3d`/`2d`, category, profile, target dimensions/scale, pack membership, optional animation clips or multi-asset scene choreography).
2. Stamp assets via `python3 -I _tools/new_asset.py <id> --kind <kind> --category <cat> --profile <profile>` (plus `--pack <pack-id>` if part of a pack), optional clips via `_tools/new_animation.py <id> --clip <name>`, or scenes via `_tools/new_scene.py <scene-id>`.
3. Author `assets/<id>/01_brief/prompt.md` (or `scenes/<scene-id>/01_brief/prompt.md`), store references in `01_brief/inspos/` (or `06_animate/clips/<clip>/ref/`), and optionally create `01_brief/concept.png`.
4. Pause at the human kickoff gate until `01_brief/check.md` starts with `pass`.
5. Follow `references/production-orchestration.md` to run each approved asset through [3d-model](../pipelines/3d-model/CONTEXT.md) or [2d-asset](../pipelines/2d-asset/CONTEXT.md), and optional clips/scenes through [3d-animate](../pipelines/3d-animate/CONTEXT.md).

## Outputs
- `assets/<id>/CONTEXT.md` and `assets/<id>/01_brief/*` (plus optional `06_animate/clips/<clip>/`)
- `packs/<pack-id>/CONTEXT.md` (when producing a multi-asset pack)
- `scenes/<scene-id>/CONTEXT.md` and `scenes/<scene-id>/01_brief/*` (when choreographing a scene)

## Check
Human kickoff approval recorded in `assets/<id>/01_brief/check.md` (`pass`) before any `02_generate` work begins.
