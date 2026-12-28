# 01_anim_brief - lock clip or scene animation brief

One job: lock clip or scene timing, loop semantics, archetype/rig compatibility, and optional multimodal reference beats before authoring motion.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/06_animate/clips/{clip}/brief.md`
- Working (this run): `../../../../scenes/{scene-id}/CONTEXT.md`
- Working (this run): `../../../../scenes/{scene-id}/01_brief/prompt.md`
- Reference (every run): `references/brief-guide.md`
- Reference (every run): `../../../../_shared/profiles/default-lowpoly.toml`
- Reference (every run): `../../../../_shared/profiles/raylib-retro.toml`

Do NOT load: `02_generate/` logs, `02_author/`, `03_anim_eval/`, `_shared/schemas/`, or files outside this repository.

## Process
1. For a per-asset clip, confirm `assets/<id>/03_normalize/normalized.glb` exists (`rig_archetype != "none"`), then scaffold via `python3 -I _tools/new_animation.py <id> --clip <name> [--ref <path>] [--loop] [--fps 30] [--duration 1.0] [--preset <preset>]`.
2. If a reference GIF, video, or pose sheet was provided in `ref/`, run `python3 -I _tools/ingest_anim_ref.py --input <ref-file> --out-dir assets/<id>/06_animate/clips/<clip>/ref` to emit `ref_strip.png` and `ref_meta.json`.
3. Lock clip name (`snake_case`, `1..31` bytes), `duration_sec`, `fps` (in profile `allowed_fps`), `loop`, `root_motion`, key beats, and `events[]` in `brief.md`.
4. For a multi-asset scene, scaffold via `python3 -I _tools/new_scene.py <scene-id> --profile <profile> --assets a,b,c`, author `01_brief/prompt.md`, and record `pass` in `01_brief/check.md`.

## Outputs
- Clip: `assets/<id>/06_animate/clips/<clip>/brief.md` (+ optional `ref/ref_strip.png`, `ref/ref_meta.json`)
- Scene: `scenes/<scene-id>/CONTEXT.md`, `01_brief/prompt.md`, `01_brief/check.md`

## Check
Clip `brief.md` specifies valid clip metadata and beats (and `ref_meta.json` if `--ref` was given); scene `01_brief/check.md` starts with `pass`.
