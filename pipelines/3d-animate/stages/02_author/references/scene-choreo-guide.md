# Scene Choreography (`scene_plan.json`) Guide

Assemble verified exported assets (`exports/<profile>/<id>/`) into a choreographed multi-asset Blender 5.3 scene.

## Plan Sections

- `scene_id`, `profile`, `duration_sec`, `fps`, `loop`.
- `cast[]`: Each actor declares `actor_id`, `asset_id`, `glb` (path to exported `.glb`), `manifest` (optional `manifest.json` for socket lookup), `spawn_pos` `[x,y,z]`, `spawn_rot_deg` `[rx,ry,rz]`, `spawn_scale` `[sx,sy,sz]`.
- **Socket Mating (`attach_to`)**: `{parent_actor, parent_socket, child_socket, roll_deg?}`. `scene_choreo.py` resolves `parent_socket` and `child_socket` from `manifest.json` (with `socket_*` GLB fallback) and bone-parents the child `actor_root_*` to `parent_bone` so held props track skeletal motion frame-for-frame.
- `timeline[]`: `{actor_id, clip, start_sec, duration_sec, loop?, speed?, world_path?}` stashes actor actions onto NLA tracks (with mandatory `strip.action_slot`) and optional `world_path` keyframes (`{t_sec, pos, rot_y_deg}`).
- `camera`: `{mode: "static"|"orbit"|"keyframes", keyframes: [{t_sec, pos, target, lens_mm?}]}` in `+Y` up meters.
