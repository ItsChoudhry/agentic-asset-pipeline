# Scene Choreography (`scene_plan.json`) Guide

Assemble verified exported assets (`exports/<profile>/<id>/`) into a choreographed multi-asset Blender 5.3 scene.

## Plan Sections

- `scene_id`, `profile`, `duration_sec`, `fps`, `loop`.
- `cast[]`: Each actor declares `actor_id`, `asset_id`, `glb` (path to exported `.glb`), `manifest` (optional `manifest.json` for socket lookup), `spawn_pos` `[x,y,z]`, `spawn_rot_deg` `[rx,ry,rz]`, `spawn_scale` `[sx,sy,sz]`.
- **Socket Mating (`attach_to`)**: `{parent_actor, parent_socket, child_socket, roll_deg?}`. `scene_choreo.py` resolves `parent_socket` and `child_socket` from `manifest.json` (with `socket_*` GLB fallback) and bone-parents the child `actor_root_*` to `parent_bone` so held props track skeletal motion frame-for-frame.
- `timeline[]`: `{actor_id, clip, start_sec, duration_sec, loop?, speed?, world_path?}` stashes actor actions onto NLA tracks (with mandatory `strip.action_slot`) and optional `world_path` keyframes (`{t_sec, pos, rot_y_deg}`).
- `camera`: `{mode: "static"|"orbit"|"keyframes", keyframes: [{t_sec, pos, target, lens_mm?, interpolation?}]}` in `+Y` up meters (`interpolation`: `"LINEAR"`, `"BEZIER"`, or `"CONSTANT"` for crisp multi-angle anime cuts).
- `atmosphere` *(optional)*: `"nordic"` (default) or `"dojo_sunset"` (golden-crimson twilight sky, warm key/rim lights, lantern point light, dark earth horizon skirt).
- `vfx` *(optional)*: `[{"type": "dark_aura"|"slash_arc", ...}]` — under AgX tonemapping, use deep ink-dark core colors (`[0.004, 0.001, 0.01, 1.0]`), restrained edge `emission_strength` (`2.2–3.6`) to prevent pastel washout, and `keep_front_clear: true` on `dark_aura` so faces stay unobstructed.
- **Action framing & backdrop enclosure**: Favor dynamic 3rd-person over-the-shoulder action angles + front cut-in close-ups (avoiding flat distant side profiles), and enclose every camera line-of-sight with background assets so zero empty horizon void appears.
