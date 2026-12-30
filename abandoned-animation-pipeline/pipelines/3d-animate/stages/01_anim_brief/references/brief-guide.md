# 3D Animation Brief Guide

Keep clip and scene briefs concise, Raylib-compatible, and unambiguous before authoring keyframes.

## Clip Naming & Timing Rules

- `clip_name`: ASCII `snake_case` matching `^[a-z0-9][a-z0-9_]*$`, length `1..31` bytes (`ModelAnimation.name[32]`).
- `fps`: Must belong to the asset profile's `animations_3d.allowed_fps` (`[12, 15, 24, 30, 60]` for `default-lowpoly`, `[12, 15, 24, 30]` for `raylib-retro`).
- `duration_sec`: Within `[min_duration_sec, max_duration_sec]` (`0.05..30.0s` / `0.05..15.0s`).
- `loop`: `true` for periodic cycles (`idle`, `walk`, `run`, `spin_loop`); `false` for one-shots (`attack_heavy`, `open`, `close`, `hit_react`, `death_fall`).
- `root_motion`: `false` for in-place cycles (default); set `true` and `root_motion_bone` (`"root"` or `"hips"`) only when gameplay consumes root travel.

## Reference Ingestion (`ingest_anim_ref.py`)

When the user supplies a GIF, WebP, MP4/WebM, or multi-panel PNG/JPG:
- Run `_tools/ingest_anim_ref.py` to extract `ref_strip.png` (`6..12` hybrid motion-energy + sharpness beats) and `ref_meta.json` (`duration_sec`, `effective_fps`, `loop_detected`, `beats[]`).
- Use detected `beats[]` (`t_norm`, `tag`) as timing anchors in `brief.md` and `motion_plan.json`.

## Scene Brief Checklist (`scenes/<scene-id>/`)

- List every cast asset (`assets/<id>`) and confirm its static or animated export exists under `exports/<profile>/<id>/`.
- Specify spatial layout (`+Y` up, `+Z` forward, meters), socket attachments (e.g., `hand_r <-> grip_primary`), timeline clip cues, and camera framing (`static` | `orbit` | `keyframes`).
